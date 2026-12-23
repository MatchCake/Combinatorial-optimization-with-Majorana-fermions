import logging
from contextlib import contextmanager
from typing import Iterator, Optional

import numpy as np
import pennylane as qml
import scipy.linalg
import torch
from matchcake.typing import TensorLike
from matchcake.utils.math import convert_and_cast_like
from matchcake.utils.torch_utils import infer_complex_dtype


class RobustTransitionCovariance:
    """Drop-in replacement for matchcake's ``transition_cov`` whose pseudo-inverse survives LAPACK failures."""

    RIDGE_RELATIVE_EPSILON = 1.0

    LINALG_ERRORS = (torch.linalg.LinAlgError, np.linalg.LinAlgError)

    GESVD_PROBE_CHUNK = 256

    fallback_count = 0

    @staticmethod
    def gesvd_max_failed_chunks(n_elements: int) -> int:
        """How many probe chunks may fail before the element-wise ``gesvd`` rescue is abandoned.

        :param n_elements: number of matrices in the flattened batch.
        :return: the maximum tolerated number of failing probe chunks.
        :rtype: int
        """
        n_chunks = max(1, -(-n_elements // RobustTransitionCovariance.GESVD_PROBE_CHUNK))
        return 1 + n_chunks // 10

    @staticmethod
    def pinv(matrix: torch.Tensor) -> torch.Tensor:
        """Pseudo-inverse of a (batch of) Hermitian positive-semidefinite matrix, via the escalating ladder.

        :param matrix: complex tensor of shape ``(..., D, D)``, Hermitian PSD up to round-off.
        :return: the pseudo-inverse, of the same shape and dtype.
        :rtype: torch.Tensor
        """
        logger = logging.getLogger(__name__)
        try:
            return torch.linalg.pinv(matrix)
        except RobustTransitionCovariance.LINALG_ERRORS as error:
            RobustTransitionCovariance.fallback_count += 1
            logger.warning(
                "transition_cov rung 1 (gesdd) failed on a %s batch (%s); escalating to rung 2",
                tuple(matrix.shape),
                error,
            )
            first_error = error

        if matrix.requires_grad:
            logger.warning(
                "transition_cov rung 2 (gesvd) skipped: input carries a gradient and gesvd "
                "goes through a non-differentiable NumPy round-trip; escalating to rung 3"
            )
        else:
            try:
                result = RobustTransitionCovariance._gesvd_pinv(matrix)
                RobustTransitionCovariance.fallback_count += 1
                logger.warning("transition_cov rung 2 (gesvd) succeeded")
                return result
            except RobustTransitionCovariance.LINALG_ERRORS as error:
                RobustTransitionCovariance.fallback_count += 1
                logger.warning("transition_cov rung 2 (gesvd) failed (%s); escalating to rung 3", error)

        try:
            result = RobustTransitionCovariance._tikhonov_pinv(matrix)
        except RobustTransitionCovariance.LINALG_ERRORS:
            logger.error("transition_cov ladder exhausted; re-raising the original gesdd failure")
            raise first_error from None
        RobustTransitionCovariance.fallback_count += 1
        logger.warning("transition_cov rung 3 (Tikhonov-damped Hermitian inverse) succeeded")
        return result

    @staticmethod
    def transition_cov(cov_a: TensorLike, cov_b: TensorLike, marker: Optional[int] = None) -> TensorLike:
        """matchcake's ``transition_cov`` with :meth:`pinv` in place of :func:`torch.linalg.pinv`.

        :param cov_a: real orthogonal covariance(s) of shape ``(..., D, D)``.
        :param cov_b: real orthogonal covariance(s) of shape ``(..., D, D)``.
        :param marker: index of the parity-marker row/col to rescale by ``-i`` (lifted path), or ``None``.
        :return: complex antisymmetric transition covariance of the broadcast shape ``(..., D, D)``.
        :rtype: TensorLike
        """
        complex_dtype = infer_complex_dtype(cov_a)
        matrix_a = torch.as_tensor(
            qml.math.toarray(cov_a) if not isinstance(cov_a, torch.Tensor) else cov_a, dtype=complex_dtype
        )
        matrix_b = torch.as_tensor(
            qml.math.toarray(cov_b) if not isinstance(cov_b, torch.Tensor) else cov_b, dtype=complex_dtype
        )
        dim = matrix_a.shape[-1]
        eye = torch.eye(dim, dtype=complex_dtype, device=matrix_a.device)

        proj_b = (eye + 1j * matrix_b) / 2
        proj_bar_a = (eye - 1j * matrix_a) / 2
        proj_bar_b = (eye - 1j * matrix_b) / 2
        gamma = 1j * (2 * proj_bar_a @ RobustTransitionCovariance.pinv(proj_bar_a + proj_b) @ proj_bar_b)

        if marker is not None:
            gamma[..., marker, :] = gamma[..., marker, :] * (-1j)
            gamma[..., :, marker] = gamma[..., :, marker] * (-1j)

        gamma = 0.5 * (gamma - gamma.transpose(-1, -2))
        return convert_and_cast_like(gamma, matrix_a)

    @staticmethod
    def transition_cov_block(
        cov_a: torch.Tensor, cov_b: torch.Tensor, support: torch.Tensor, marker: Optional[int] = None
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """The ``support x support`` block of :meth:`transition_cov`, from one real solve and no SVD.

        :param cov_a: real orthogonal covariances of shape ``(..., D, D)``.
        :param cov_b: real orthogonal covariances of shape ``(..., D, D)``.
        :param support: ascending Majorana indices ``S`` of shape ``(s,)``.
        :param marker: index of the parity-marker row/col to rescale by ``-i`` (lifted path), or ``None``.
        :return: the complex antisymmetric block ``(..., s, s)`` and a boolean ``(...)`` tensor flagging the elements
            whose solve failed or returned a non-finite value.
        :rtype: tuple[torch.Tensor, torch.Tensor]
        """
        real_dtype = cov_a.dtype if cov_a.dtype.is_floating_point else torch.float64
        matrix_a, matrix_b = cov_a.to(real_dtype), cov_b.to(real_dtype)
        dim, size = matrix_a.shape[-1], int(support.shape[0])
        selector = torch.zeros(dim, size, dtype=real_dtype, device=matrix_a.device)
        selector[support, torch.arange(size, device=matrix_a.device)] = 1.0
        summed = matrix_a + matrix_b
        right_hand_side = selector.expand(*summed.shape[:-2], dim, size)
        columns, info = torch.linalg.solve_ex(summed, right_hand_side)
        failed = (info != 0) | ~torch.isfinite(columns).all(dim=-1).all(dim=-1)
        if bool(failed.any()):
            stand_in = 2.0 * torch.eye(dim, dtype=real_dtype, device=summed.device)
            summed = torch.where(failed[..., None, None], stand_in, summed)
            columns = torch.linalg.solve(summed, right_hand_side)
        difference_rows = (matrix_a - matrix_b).index_select(-2, support)
        block = torch.complex(-2.0 * columns.index_select(-2, support), difference_rows @ columns)
        if marker is not None:
            positions = (support == int(marker)).nonzero().flatten()
            if positions.numel():
                scale = torch.ones(size, dtype=block.dtype, device=block.device)
                scale[positions] = -1j
                block = block * scale[:, None] * scale[None, :]
        block = 0.5 * (block - block.transpose(-1, -2))
        failed = failed | ~torch.isfinite(block).all(dim=-1).all(dim=-1)
        return block, failed

    @classmethod
    @contextmanager
    def installed(cls) -> Iterator[None]:
        """Route every matchcake module that uses ``transition_cov`` through :meth:`transition_cov`.

        :return: a context manager yielding ``None``.
        :rtype: Iterator[None]
        """
        from matchcake.devices.swap_injection import (
            branch_observables,
            branch_state,
            string_engine,
        )

        modules = (branch_observables, branch_state, string_engine)
        previous = [getattr(module, "transition_cov", None) for module in modules]
        for module in modules:
            if hasattr(module, "transition_cov"):
                module.transition_cov = cls.transition_cov
        try:
            yield
        finally:
            for module, binding in zip(modules, previous):
                if binding is not None:
                    module.transition_cov = binding

    @staticmethod
    def _gesvd_pinv(matrix: torch.Tensor) -> torch.Tensor:
        """Pseudo-inverse through LAPACK ``gesvd``, applied only to the elements ``gesdd`` cannot do.

        :param matrix: complex tensor of shape ``(..., D, D)``.
        :return: the pseudo-inverse, of the same shape and dtype.
        :rtype: torch.Tensor
        """
        logger = logging.getLogger(__name__)
        dim = matrix.shape[-1]
        flat = matrix.reshape(-1, dim, dim)
        result = torch.empty_like(flat)
        n_rescued, n_failed_chunks = 0, 0
        max_failed_chunks = RobustTransitionCovariance.gesvd_max_failed_chunks(flat.shape[0])
        for start in range(0, flat.shape[0], RobustTransitionCovariance.GESVD_PROBE_CHUNK):
            block = flat[start : start + RobustTransitionCovariance.GESVD_PROBE_CHUNK]
            try:
                result[start : start + block.shape[0]] = torch.linalg.pinv(block)
                continue
            except RobustTransitionCovariance.LINALG_ERRORS:
                n_failed_chunks += 1
            if n_failed_chunks > max_failed_chunks:
                raise torch.linalg.LinAlgError(
                    f"gesvd rescue abandoned: more than {max_failed_chunks} probe chunks of "
                    f"{flat.shape[0]} elements failed, which is too widespread to repair element-wise"
                )
            for offset in range(block.shape[0]):
                try:
                    result[start + offset] = torch.linalg.pinv(block[offset])
                except RobustTransitionCovariance.LINALG_ERRORS:
                    result[start + offset] = RobustTransitionCovariance._single_gesvd_pinv(block[offset])
                    n_rescued += 1
        logger.warning("transition_cov rung 2 (gesvd) rescued %d of %d batch elements", n_rescued, flat.shape[0])
        return result.reshape(matrix.shape)

    @staticmethod
    def _single_gesvd_pinv(matrix: torch.Tensor) -> torch.Tensor:
        """Pseudo-inverse of a single ``(D, D)`` matrix through the ``gesvd`` LAPACK driver.

        :param matrix: complex tensor of shape ``(D, D)``.
        :return: the pseudo-inverse, of the same shape and dtype.
        :rtype: torch.Tensor
        """
        if matrix.is_cuda:
            left, singular_values, right_h = torch.linalg.svd(matrix, full_matrices=False, driver="gesvd")
            cutoff = singular_values.max() * matrix.shape[-1] * torch.finfo(singular_values.dtype).eps
            inverted = torch.where(singular_values > cutoff, 1.0 / singular_values, torch.zeros_like(singular_values))
            return right_h.conj().transpose(-1, -2) @ (inverted.to(left.dtype).unsqueeze(-1) * left.conj().T)
        array = matrix.detach().cpu().numpy()
        left, singular_values, right_h = scipy.linalg.svd(array, full_matrices=False, lapack_driver="gesvd")
        cutoff = singular_values.max() * matrix.shape[-1] * np.finfo(singular_values.dtype).eps
        inverted = np.where(
            singular_values > cutoff, 1.0 / np.where(singular_values > cutoff, singular_values, 1.0), 0.0
        )
        pseudo_inverse = right_h.conj().T @ (inverted[:, None] * left.conj().T)
        return torch.as_tensor(pseudo_inverse, dtype=matrix.dtype, device=matrix.device)

    @staticmethod
    def _tikhonov_pinv(matrix: torch.Tensor) -> torch.Tensor:
        """Damped pseudo-inverse ``A (A^2 + eps^2 I)^{-1}`` of the Hermitized input, using only an LU solve.

        :param matrix: complex tensor of shape ``(..., D, D)``, Hermitian PSD up to round-off.
        :return: the damped pseudo-inverse.
        :rtype: torch.Tensor
        """
        hermitized = 0.5 * (matrix + matrix.transpose(-1, -2).conj())
        epsilon = RobustTransitionCovariance.RIDGE_RELATIVE_EPSILON * torch.finfo(hermitized.real.dtype).eps ** 0.5
        eye = torch.eye(hermitized.shape[-1], dtype=hermitized.dtype, device=hermitized.device)
        damped = hermitized @ hermitized + (epsilon**2) * eye
        return torch.linalg.solve(damped, hermitized)
