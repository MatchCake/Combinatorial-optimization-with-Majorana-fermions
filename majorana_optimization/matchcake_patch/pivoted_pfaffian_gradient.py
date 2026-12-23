import os
import warnings
from typing import Optional, Tuple

import torch
import torch_pfaffian

from .cuda_graph_batch_replay import CudaGraphBatchReplay


class PivotedPfaffianGradient(torch.autograd.Function):
    """The signed complex Pfaffian with an exact backward that needs no SVD, at any corank."""

    DEVICE_TYPES: Tuple[str, ...] = ("cuda",)
    INVERSE_PIVOT_RATIO_SCALE: float = 10.0
    FORWARD_ELIMINATION: bool = False
    GRAPH_ELIMINATION: bool = True
    CACHE_ADJUGATE: bool = True
    ADJUGATE_CHUNK: int = 0
    _ELIMINATION_REPLAY: Optional[CudaGraphBatchReplay] = None

    @staticmethod
    def forward(ctx: object, matrix: torch.Tensor) -> torch.Tensor:
        """The signed Pfaffian, from the pivoted elimination (:attr:`FORWARD_ELIMINATION`) or by TorchPfaffian.

        :param ctx: the autograd context.
        :param matrix: complex antisymmetric matrices ``(..., n, n)``, ``n`` even.
        :return: the Pfaffians ``(...,)``.
        :rtype: torch.Tensor
        """
        n = int(matrix.shape[-1])
        ctx.eliminated = bool(PivotedPfaffianGradient.FORWARD_ELIMINATION) and n > 0 and n % 2 == 0
        if not ctx.eliminated:
            value = torch_pfaffian.pfaffian(matrix, sign=True)
            ctx.save_for_backward(matrix, value)
            return value
        ctx.batch_shape = tuple(matrix.shape[:-2])
        pivots, pairing, rows = PivotedPfaffianGradient.eliminate(matrix.reshape(-1, n, n))
        sign = PivotedPfaffianGradient._pairing_sign(pairing).to(pivots.dtype)
        ctx.save_for_backward(rows, pivots, pairing)
        return (sign * pivots.prod(dim=-1)).reshape(ctx.batch_shape)

    @staticmethod
    def backward(ctx: object, grad_output: torch.Tensor) -> Optional[torch.Tensor]:
        """``(1/2) conj(adj(A))^T`` times the upstream gradient.

        :param ctx: the autograd context.
        :param grad_output: the upstream gradient ``(...,)``.
        :return: the gradient of the input ``(..., n, n)``.
        :rtype: Optional[torch.Tensor]
        """
        if torch.is_grad_enabled():
            raise RuntimeError("PivotedPfaffianGradient does not support double backward (create_graph=True)")
        if ctx.eliminated:
            rows, pivots, pairing = ctx.saved_tensors
            n = int(rows.shape[-1])
            if not bool(grad_output.any()):
                return rows.new_zeros((*ctx.batch_shape, n, n))
            adjugate = getattr(ctx, "adjugate", None)
            if adjugate is None:
                adjugate = PivotedPfaffianGradient._eliminated_adjugate(pivots, pairing, rows).reshape(
                    *ctx.batch_shape, n, n
                )
                if not PivotedPfaffianGradient.cache_adjugate():
                    return PivotedPfaffianGradient._scaled_gradient(adjugate, grad_output)
                ctx.adjugate = adjugate
            return torch.einsum("...,...ij->...ji", 0.5 * grad_output, adjugate.conj())
        matrix, value = ctx.saved_tensors
        if matrix.shape[-1] == 0 or matrix.shape[-1] % 2:
            return torch.zeros_like(matrix)
        if not bool(grad_output.any()):
            return torch.zeros_like(matrix)
        adjugate = getattr(ctx, "adjugate", None)
        if adjugate is None:
            adjugate = PivotedPfaffianGradient.hybrid_adjugate(matrix, value)
            if not PivotedPfaffianGradient.cache_adjugate():
                return PivotedPfaffianGradient._scaled_gradient(adjugate, grad_output)
            ctx.adjugate = adjugate
        return torch.einsum("...,...ij->...ji", 0.5 * grad_output, adjugate.conj())

    @staticmethod
    def cache_adjugate() -> bool:
        """Whether a backward keeps its adjugate for a retained graph (see :attr:`CACHE_ADJUGATE`).

        :return: ``MAJORANA_PFAFFIAN_CACHE_ADJUGATE`` when it is set to a boolean word, else :attr:`CACHE_ADJUGATE`.
        :rtype: bool
        """
        setting = os.environ.get("MAJORANA_PFAFFIAN_CACHE_ADJUGATE", "").strip().lower()
        if setting in ("1", "true", "yes", "on"):
            return True
        if setting in ("0", "false", "no", "off"):
            return False
        if setting:
            fallback = PivotedPfaffianGradient.CACHE_ADJUGATE
            warnings.warn(f"MAJORANA_PFAFFIAN_CACHE_ADJUGATE={setting!r} unusable; using {fallback}")
        return bool(PivotedPfaffianGradient.CACHE_ADJUGATE)

    @staticmethod
    def adjugate_chunk() -> int:
        """The chunk size of :meth:`hybrid_adjugate` (see :attr:`ADJUGATE_CHUNK`).

        :return: ``MAJORANA_PFAFFIAN_ADJUGATE_CHUNK`` when it is set to a non-negative integer, else :attr:`ADJUGATE_CHUNK`; 0
            means the whole batch.
        :rtype: int
        """
        setting = os.environ.get("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK", "").strip()
        if setting:
            try:
                chunk = int(setting)
            except ValueError:
                chunk = -1
            if chunk >= 0:
                return chunk
            fallback = PivotedPfaffianGradient.ADJUGATE_CHUNK
            warnings.warn(f"MAJORANA_PFAFFIAN_ADJUGATE_CHUNK={setting!r} unusable; using {fallback}")
        return max(int(PivotedPfaffianGradient.ADJUGATE_CHUNK), 0)

    @staticmethod
    def hybrid_adjugate(matrix: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """``Pf(A) A^{-1}`` from one LU where ``A`` is well-conditioned, :meth:`adjugate` elsewhere.

        :param matrix: antisymmetric matrices ``(..., n, n)``, ``n`` even and positive.
        :param value: their Pfaffians ``(...,)``.
        :return: the adjugates ``(..., n, n)``.
        :rtype: torch.Tensor
        """
        n = int(matrix.shape[-1])
        batch_shape = matrix.shape[:-2]
        with torch.no_grad():
            flat = matrix.reshape(-1, n, n)
            values = value.reshape(-1)
            n_batch, chunk = int(flat.shape[0]), PivotedPfaffianGradient.adjugate_chunk()
            if chunk == 0 or n_batch <= chunk:
                adjugate = PivotedPfaffianGradient._hybrid_adjugate_flat(flat, values)
            else:
                adjugate = torch.empty((n_batch, n, n), dtype=torch.result_type(values, flat), device=flat.device)
                for start in range(0, n_batch, chunk):
                    stop = min(start + chunk, n_batch)
                    adjugate[start:stop] = PivotedPfaffianGradient._hybrid_adjugate_flat(
                        flat[start:stop], values[start:stop]
                    )
        return adjugate.reshape(*batch_shape, n, n)

    @staticmethod
    def inverse_pivot_ratio(dtype: torch.dtype) -> float:
        """The LU pivot ratio above which the inverse route is taken (see :attr:`INVERSE_PIVOT_RATIO_SCALE`).

        :param dtype: the (complex or real) dtype of the matrices.
        :return: the threshold.
        :rtype: float
        """
        real = torch.empty((), dtype=dtype).real.dtype
        return PivotedPfaffianGradient.INVERSE_PIVOT_RATIO_SCALE * float(torch.finfo(real).eps) ** 0.5

    @staticmethod
    def adjugate(matrix: torch.Tensor) -> torch.Tensor:
        """The Pfaffian adjugate ``Pf(A) A^{-1}``, exact at any corank.

        :param matrix: antisymmetric matrices ``(..., n, n)``, ``n`` even and positive.
        :return: the adjugates ``(..., n, n)``.
        :rtype: torch.Tensor
        """
        n = int(matrix.shape[-1])
        batch_shape = matrix.shape[:-2]
        with torch.no_grad():
            pivots, pairing, rows = PivotedPfaffianGradient.eliminate(matrix.reshape(-1, n, n))
            adjugate = PivotedPfaffianGradient._eliminated_adjugate(pivots, pairing, rows)
        return adjugate.reshape(*batch_shape, n, n)

    @staticmethod
    def eliminate(matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The elimination of :meth:`_eliminate`, leaving ``matrix`` unchanged, from CUDA graphs on a CUDA device.

        :param matrix: ``(B, n, n)`` antisymmetric matrices, ``n`` even and positive.
        :return: the pivots ``(B, n/2)``, the pairing ``(B, n)`` and the row operations ``E`` ``(B, n, n)``.
        :rtype: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        """
        if PivotedPfaffianGradient.GRAPH_ELIMINATION and matrix.is_cuda:  # pragma: no cover
            pivots, pairing, rows = PivotedPfaffianGradient._elimination_replay()(matrix)
            return pivots, pairing, rows
        return PivotedPfaffianGradient._eliminate(matrix.clone())

    @staticmethod
    def _eliminate(work: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """2x2 complete-pivoting elimination of a batch of antisymmetric matrices, in place.

        :param work: ``(B, n, n)`` antisymmetric matrices, overwritten.
        :return: the pivots ``a_k`` ``(B, n/2)`` in elimination order, the pairing ``(p_1, q_1, p_2, q_2, ...)`` ``(B,
            n)``, and the row-operation matrix ``E`` ``(B, n, n)`` with ``E A E^T`` block diagonal.
        :rtype: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        """
        n_batch, n = int(work.shape[0]), int(work.shape[-1])
        device = work.device
        rows = torch.eye(n, dtype=work.dtype, device=device).expand(n_batch, n, n).clone()
        alive = torch.ones((n_batch, n), dtype=torch.bool, device=device)
        arange_batch = torch.arange(n_batch, device=device)
        arange_n = torch.arange(n, device=device)
        first_scores = n - arange_n
        zero_entry = torch.zeros((), dtype=work.dtype, device=device)
        pivots, pairing = [], []
        for _ in range(n // 2):
            value, flat = work.abs().triu_(diagonal=1).reshape(n_batch, n * n).max(dim=-1)
            p, q = flat // n, flat % n
            zero = value == 0
            fallback = torch.topk(alive * first_scores, 2, dim=-1).indices
            p = torch.where(zero, fallback[:, 0], p)
            q = torch.where(zero, fallback[:, 1], q)
            pivot = work[arange_batch, p, q]
            alive = alive & (arange_n[None, :] != p[:, None]) & (arange_n[None, :] != q[:, None])
            inverse = torch.where(zero, torch.zeros_like(pivot), 1.0 / torch.where(zero, torch.ones_like(pivot), pivot))
            factor = inverse[:, None] * alive
            coefficients = torch.stack([work[arange_batch, :, q] * factor, -work[arange_batch, :, p] * factor], dim=-1)
            pivot_rows = torch.stack([work[arange_batch, p, :], work[arange_batch, q, :]], dim=-2)
            work.baddbmm_(coefficients, pivot_rows, alpha=-1)
            for index in (p, q):
                work[arange_batch, index, :] = zero_entry
                work[arange_batch, :, index] = zero_entry
            rows.baddbmm_(
                coefficients, torch.stack([rows[arange_batch, p, :], rows[arange_batch, q, :]], dim=-2), alpha=-1
            )
            pivots.append(pivot)
            pairing.append(torch.stack([p, q], dim=-1))
        return torch.stack(pivots, dim=1), torch.cat(pairing, dim=1), rows

    @staticmethod
    def _hybrid_adjugate_flat(flat: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """:meth:`hybrid_adjugate` of one flat batch, all at once, under the caller's no-grad mode.

        :param flat: ``(B, n, n)`` antisymmetric matrices, ``n`` even and positive.
        :param values: their ``(B,)`` Pfaffians.
        :return: the ``(B, n, n)`` adjugates.
        :rtype: torch.Tensor
        """
        n = int(flat.shape[-1])
        factors, pivots, info = torch.linalg.lu_factor_ex(flat)
        diagonal = factors.diagonal(dim1=-2, dim2=-1).abs()
        ratio = diagonal.amin(dim=-1) / diagonal.amax(dim=-1).clamp_min(torch.finfo(diagonal.dtype).tiny)
        weak = (info != 0) | ~(ratio > PivotedPfaffianGradient.inverse_pivot_ratio(flat.dtype))
        identity = torch.eye(n, dtype=flat.dtype, device=flat.device).expand_as(flat)
        inverse = torch.linalg.lu_solve(factors, pivots, identity)
        del factors
        adjugate = values[:, None, None] * inverse
        del inverse
        if bool(weak.any()):
            index = weak.nonzero(as_tuple=True)[0]
            adjugate = adjugate.index_copy(0, index, PivotedPfaffianGradient.adjugate(flat.index_select(0, index)))
        return adjugate

    @staticmethod
    def _scaled_gradient(adjugate: torch.Tensor, grad_output: torch.Tensor) -> torch.Tensor:
        """``(1/2) conj(adj(A))^T`` times the upstream gradient, in the adjugate's own memory where the dtypes allow.

        :param adjugate: the ``(..., n, n)`` adjugates, overwritten.
        :param grad_output: the upstream gradient ``(...,)``.
        :return: the gradient of the input ``(..., n, n)``, a transposed view.
        :rtype: torch.Tensor
        """
        if torch.result_type(grad_output, adjugate) != adjugate.dtype:
            return torch.einsum("...,...ij->...ji", 0.5 * grad_output, adjugate.conj())
        adjugate = adjugate.conj_physical_() if adjugate.is_complex() else adjugate
        adjugate.mul_((0.5 * grad_output)[..., None, None])
        return adjugate.transpose(-1, -2)

    @staticmethod
    def _elimination_replay() -> CudaGraphBatchReplay:
        """The graph replay of :meth:`_eliminate` on a copy of its input, created at the first call.

        :return: the replay.
        :rtype: CudaGraphBatchReplay
        """
        replay = PivotedPfaffianGradient._ELIMINATION_REPLAY
        if replay is None:
            replay = CudaGraphBatchReplay(lambda batch: PivotedPfaffianGradient._eliminate(batch.clone()))
            PivotedPfaffianGradient._ELIMINATION_REPLAY = replay
        return replay

    @staticmethod
    def _eliminated_adjugate(pivots: torch.Tensor, pairing: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """``adj(A) = s E^T C E`` from an elimination, as one batched product.

        :param pivots: the ``(B, n/2)`` pivots, in elimination order.
        :param pairing: the ``(B, n)`` pairing ``(p_1, q_1, p_2, q_2, ...)``.
        :param rows: the ``(B, n, n)`` row operations ``E``.
        :return: the ``(B, n, n)`` adjugates.
        :rtype: torch.Tensor
        """
        n_batch, n = int(rows.shape[0]), int(rows.shape[-1])
        ones = torch.ones((n_batch, 1), dtype=pivots.dtype, device=pivots.device)
        prefix = torch.cumprod(torch.cat([ones, pivots[:, :-1]], dim=1), dim=1)
        suffix = torch.flip(
            torch.cumprod(torch.flip(torch.cat([pivots[:, 1:], ones], dim=1), dims=[1]), dim=1), dims=[1]
        )
        others = prefix * suffix
        sign = PivotedPfaffianGradient._pairing_sign(pairing).to(pivots.dtype)
        first = torch.gather(rows, 1, pairing[:, 0::2, None].expand(n_batch, n // 2, n))
        second = torch.gather(rows, 1, pairing[:, 1::2, None].expand(n_batch, n // 2, n))
        half = second.transpose(-1, -2) @ (others[:, :, None] * first)
        return sign[:, None, None] * (half - half.transpose(-1, -2))

    @staticmethod
    def _pairing_sign(pairing: torch.Tensor) -> torch.Tensor:
        """The sign of the permutation ``(p_1, q_1, p_2, q_2, ...)`` of ``0 .. n-1``.

        :param pairing: ``(B, n)`` permutations.
        :return: ``(B,)`` signs, +1 or -1.
        :rtype: torch.Tensor
        """
        inversions = (pairing[:, :, None] > pairing[:, None, :]).triu(diagonal=1).sum(dim=(-1, -2))
        return 1.0 - 2.0 * (inversions % 2).to(torch.float64)
