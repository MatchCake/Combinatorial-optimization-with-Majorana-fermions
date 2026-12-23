from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .one_opt_refinement import OneOptRefinement
from .rounding_trace import RoundingTrace


class CorrelationRounding:
    """Goemans-Williamson hyperplane rounding of a two-point correlation matrix into a MaxCut partition."""

    DEFAULT_N_HYPERPLANES = 256

    DEFAULT_BATCH_SIZE = 2000
    SEQUENTIAL_MAX_BUDGET = 256
    SYMMETRIZE_BLOCK = 2048

    @staticmethod
    def signs(values: torch.Tensor) -> torch.Tensor:
        """Map a real vector to a ``+-1`` partition, breaking the exact zero toward ``+1``.

        :param values: the projection to threshold.
        :return: the sign vector, in float64.
        :rtype: torch.Tensor
        """
        return torch.where(values >= 0.0, 1.0, -1.0).to(dtype=torch.float64)

    @staticmethod
    def _eigh(matrix: torch.Tensor) -> "tuple":
        """``torch.linalg.eigh``, falling back to the host when cuSOLVER refuses the size.

        :param matrix: the symmetric matrix to decompose.
        :return: ``(eigenvalues, eigenvectors)`` on the input's device, ascending.
        :rtype: tuple
        """
        n = int(matrix.shape[0])
        if CorrelationRounding._syevd_workspace_overflows(n):
            return CorrelationRounding._host_eigh(matrix, reason=f"syevd workspace overflows int32 at n={n}")
        try:
            return torch.linalg.eigh(matrix)
        except Exception as error:  # noqa: BLE001 -- any backend refusal is worth retrying on the host
            return CorrelationRounding._host_eigh(matrix, reason=f"{type(error).__name__}: {str(error)[:120]}")

    @staticmethod
    def _host_eigh(matrix: torch.Tensor, reason: str) -> "tuple":
        """The decomposition on the host with LAPACK's O(n) workspace driver, then back to the caller.

        :param matrix: the symmetric matrix to decompose.
        :param reason: the reason, for the log line.
        :return: ``(eigenvalues, eigenvectors)`` on the input's device, ascending.
        :rtype: tuple
        """
        import numpy as np

        host = np.asarray(matrix.detach().cpu().numpy())
        values_host, vectors_host = CorrelationRounding._lapack_eigh(host, reason, overwrite=False, restore=None)
        values = torch.as_tensor(values_host, dtype=matrix.dtype)
        vectors = torch.as_tensor(vectors_host, dtype=matrix.dtype)
        return values.to(matrix.device), vectors.to(matrix.device)

    @staticmethod
    def _host_eigh_in_place(matrix: torch.Tensor, reason: str) -> "tuple":
        """:meth:`_host_eigh` of an exactly symmetric matrix with one host copy instead of two, left on the host.

        :param matrix: the exactly symmetric matrix to decompose; it is not modified.
        :param reason: the reason, for the log line.
        :return: ``(eigenvalues, eigenvectors)`` on the host, ascending.
        :rtype: tuple
        """
        host = matrix.detach().to("cpu", copy=True)
        array = host.numpy()
        work = array if array.flags.f_contiguous else array.T

        def restore() -> None:
            host.copy_(matrix.detach())

        values_host, vectors_host = CorrelationRounding._lapack_eigh(work, reason, overwrite=True, restore=restore)
        return torch.as_tensor(values_host, dtype=matrix.dtype), torch.as_tensor(vectors_host, dtype=matrix.dtype)

    @staticmethod
    def _lapack_eigh(array: object, reason: str, overwrite: bool, restore: Optional[object]) -> "tuple":
        """Host LAPACK eigendecomposition: the fast MRRR driver, then the classic QR driver if it fails.

        :param array: the symmetric host matrix, as a NumPy array.
        :param reason: the reason, for the log line.
        :param overwrite: let LAPACK work in ``array`` itself (it must be column-major for that to hold).
        :param restore: a callable that refills ``array`` after a failed attempt, needed when ``overwrite``.
        :return: ``(eigenvalues, eigenvectors)`` as NumPy arrays, ascending.
        :rtype: tuple
        """
        from scipy.linalg import eigh as host_eigh

        size = int(array.shape[0])
        for driver in ("evr", "ev"):
            try:
                print(
                    f"[correlation_rounding] host eigh at n={size} via LAPACK driver " f"{driver!r} ({reason})",
                    flush=True,
                )
                return host_eigh(array, driver=driver, overwrite_a=overwrite)
            except Exception as error:  # noqa: BLE001 -- fall through to the slower, sturdier driver
                if driver == "ev":
                    raise
                print(
                    f"[correlation_rounding] driver 'evr' failed at n={size} "
                    f"({type(error).__name__}: {str(error)[:120]}); falling back to 'ev'",
                    flush=True,
                )
                if overwrite and restore is not None:
                    restore()
        raise RuntimeError("unreachable: the 'ev' driver either returns or raises")

    @staticmethod
    def _syevd_workspace_overflows(n: int) -> bool:
        """Whether LAPACK's divide-and-conquer ``?syevd`` workspace, ``2n^2 + 6n + 1`` elements, overflows int32.

        :param n: the matrix dimension.
        :return: ``True`` when the workspace exceeds ``INT32_MAX``, i.e. from ``n = 32768`` up.
        :rtype: bool
        """
        return 2 * n * n + 6 * n + 1 >= 2**31

    @staticmethod
    def _symmetrize_(matrix: torch.Tensor) -> torch.Tensor:
        """Replace a square matrix by ``0.5 * (M + M^T)`` in place, one pair of tiles at a time.

        :param matrix: the square matrix to symmetrise; it is overwritten.
        :return: ``matrix``, symmetrised.
        :rtype: torch.Tensor
        """
        n = int(matrix.shape[0])
        block = CorrelationRounding.SYMMETRIZE_BLOCK
        for start in range(0, n, block):
            stop = min(start + block, n)
            for other in range(start, n, block):
                other_stop = min(other + block, n)
                upper = matrix[start:stop, other:other_stop]
                lower = matrix[other:other_stop, start:stop]
                average = (upper + lower.T).mul_(0.5)
                upper.copy_(average)
                lower.copy_(average.T)
        return matrix

    @staticmethod
    def embedding_vectors(correlations: torch.Tensor) -> torch.Tensor:
        """The unit-norm vector-program embedding of a correlation matrix.

        :param correlations: the correlation matrix ``M`` (symmetrized here).
        :return: the ``(n, n)`` matrix whose rows are the unit vectors ``v_i``, with eigenvalues in ascending order so
            the last column carries the leading eigenvector.
        :rtype: torch.Tensor
        """
        return CorrelationRounding.embedding_vectors_consuming([correlations.to(dtype=torch.float64, copy=True)])

    @staticmethod
    def embedding_vectors_consuming(holder: List[torch.Tensor]) -> torch.Tensor:
        """:meth:`embedding_vectors` of a matrix the caller hands over, reusing its storage and freeing it early.

        :param holder: a one-element list holding the float64 correlation matrix ``M``; it is emptied, and the matrix is
            overwritten.
        :return: the ``(n, n)`` matrix whose rows are the unit vectors ``v_i``, with eigenvalues in ascending order so
            the last column carries the leading eigenvector.
        :rtype: torch.Tensor
        """
        matrix = holder.pop()
        device = matrix.device
        CorrelationRounding._symmetrize_(matrix)
        n = int(matrix.shape[0])
        if CorrelationRounding._syevd_workspace_overflows(n):
            reason = f"syevd workspace overflows int32 at n={n}"
            if device.type == "cpu":
                eigenvalues, eigenvectors = CorrelationRounding._host_eigh(matrix, reason=reason)
                del matrix
            else:
                eigenvalues, eigenvectors = CorrelationRounding._host_eigh_in_place(matrix, reason=reason)
                del matrix
                eigenvalues, eigenvectors = eigenvalues.to(device), eigenvectors.to(device)
        else:
            eigenvalues, eigenvectors = CorrelationRounding._eigh(matrix)
            del matrix
        vectors = eigenvectors.mul_(torch.clamp(eigenvalues, min=0.0).sqrt())
        norms = torch.linalg.norm(vectors, dim=1, keepdim=True)
        return vectors.div_(torch.clamp(norms, min=1e-12))

    def __init__(
        self,
        n_hyperplanes: int = DEFAULT_N_HYPERPLANES,
        random_state: int = 0,
        one_opt: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
        rounding_checkpoints: Optional[Sequence[int]] = None,
    ) -> None:
        """:param n_hyperplanes: random hyperplanes drawn on top of the deterministic leading-eigenvector candidate.
        :param random_state: seed of the hyperplane generator; equal seeds give bit-identical candidates, which is what
            makes two models' cuts comparable at fixed ``M``.
        :param batch_size: how many hyperplanes are drawn, projected and scored per matrix product.
        :param one_opt: refine the winning candidate by :class:`~majorana_optimization.maxcut.OneOptRefinement` before
            reporting it.
        """
        self.n_hyperplanes = int(n_hyperplanes)
        self.random_state = int(random_state)
        self.rounding_checkpoints = list(rounding_checkpoints or ())
        self.cut_at_budget_: Dict[int, float] = {}
        self.cut_1opt_at_budget_: Dict[int, float] = {}
        self.cut_raw_: Optional[float] = None
        self.n_1opt_flips_: Optional[int] = None
        self.one_opt = bool(one_opt)
        self.batch_size = max(1, int(batch_size))

    def cut_size(self, correlations: torch.Tensor, adjacency: torch.Tensor) -> float:
        """The best rounded cut weight of a correlation matrix on a weighted graph.

        :param correlations: the two-point correlation matrix ``M`` of the state.
        :param adjacency: the symmetric non-negative weighted adjacency ``W`` (zero diagonal).
        :return: the best cut weight over all rounding candidates.
        :rtype: float
        :raises ValueError: if any edge weight is negative.
        """
        sides, cut = self.best_partition(correlations, adjacency)
        self.partition_ = sides
        return cut

    def best_partition(self, correlations: torch.Tensor, adjacency: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """The best rounding candidate and its cut weight.

        :param correlations: the two-point correlation matrix ``M`` of the state.
        :param adjacency: the symmetric non-negative weighted adjacency ``W`` (zero diagonal).
        :return: ``(signs, cut_weight)`` of the best candidate.
        :rtype: Tuple[torch.Tensor, float]
        :raises ValueError: if any edge weight is negative, where the Goemans-Williamson guarantee ``E[cut] = sum_ij
            w_ij arccos(M_ij) / pi >= 0.87856 <cut>`` fails.
        """
        weights = adjacency.to(dtype=torch.float64)
        if bool((weights < -1e-12).any()):
            raise ValueError(
                "hyperplane rounding requires non-negative edge weights: the Goemans-Williamson bound "
                "E[cut] = sum_ij w_ij arccos(M_ij) / pi >= 0.87856 <cut> does not hold for signed weights"
            )
        total_weight = 0.5 * float(weights.sum())
        vectors = self.embedding_vectors(correlations)
        best_sides = self.signs(vectors[:, -1])
        best_cut = self._cut(best_sides, weights, total_weight)
        trace = RoundingTrace(
            self.rounding_checkpoints,
            initial_energy=total_weight - 2.0 * best_cut,
            initial_sides=best_sides,
        )
        generator = torch.Generator().manual_seed(self.random_state)
        drawn = 0
        while drawn < self.n_hyperplanes:
            effective = 1 if self.n_hyperplanes <= self.SEQUENTIAL_MAX_BUDGET else self.batch_size
            batch = min(effective, self.n_hyperplanes - drawn)
            sides, cut = self._best_of_batch(vectors, weights, total_weight, generator, batch, trace=trace)
            if cut > best_cut:
                best_sides, best_cut = sides, cut
            drawn += batch
        self.cut_at_budget_ = trace.cuts(total_weight)
        weights_host = weights.detach().cpu().numpy()
        self.cut_1opt_at_budget_ = trace.refined_cuts(weights_host, total_weight)
        self.cut_raw_ = float(best_cut)
        self.n_1opt_flips_ = 0
        if self.one_opt:
            refined, refined_energy, n_flips = OneOptRefinement().refine(
                weights_host, best_sides.detach().cpu().numpy()
            )
            self.n_1opt_flips_ = int(n_flips)
            best_sides = torch.as_tensor(refined, dtype=torch.float64, device=best_sides.device)
            best_cut = 0.5 * (total_weight - refined_energy)
        return best_sides, best_cut

    def _cut(self, sides: torch.Tensor, weights: torch.Tensor, total_weight: float) -> float:
        """The cut weight of one sign vector.

        :param sides: the ``+-1`` assignment.
        :param weights: the symmetric non-negative weighted adjacency.
        :param total_weight: ``0.5 * W.sum()``, precomputed by the caller.
        :return: the cut weight.
        :rtype: float
        """
        return 0.5 * (total_weight - 0.5 * float(sides @ weights @ sides))

    def _best_of_batch(
        self,
        vectors: torch.Tensor,
        weights: torch.Tensor,
        total_weight: float,
        generator: torch.Generator,
        batch: int,
        trace: Optional["RoundingTrace"] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Draw ``batch`` hyperplanes at once and return the best rounding among them.

        :param vectors: the unit-row embedding ``V`` of the correlation matrix.
        :param weights: the symmetric non-negative weighted adjacency.
        :param total_weight: ``0.5 * W.sum()``, precomputed by the caller.
        :param generator: the hyperplane generator, carried across batches so no draw is repeated.
        :param batch: how many hyperplanes to draw.
        :return: ``(signs, cut_weight)`` of the best candidate in this batch.
        :rtype: Tuple[torch.Tensor, float]
        """
        n_nodes = vectors.shape[0]
        hyperplanes = torch.randn(batch, n_nodes, generator=generator, dtype=torch.float64)
        if isinstance(vectors, torch.Tensor) and hyperplanes.device != vectors.device:
            hyperplanes = hyperplanes.to(vectors.device)
        if isinstance(weights, torch.Tensor) and isinstance(vectors, torch.Tensor) and weights.device != vectors.device:
            weights = weights.to(vectors.device)
        sides = self.signs(vectors @ hyperplanes.T)
        quadratic = (sides * (weights @ sides)).sum(dim=0)
        if trace is not None:
            trace.observe((0.5 * quadratic).detach().cpu().numpy(), sides=sides)
        index = int(torch.argmin(quadratic))
        return sides[:, index].contiguous(), 0.5 * (total_weight - 0.5 * float(quadratic[index]))
