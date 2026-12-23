import resource
from itertools import product
from unittest import mock

import numpy as np
import pytest
import torch

from majorana_optimization.maxcut import CorrelationRounding
from tests.configs import ABSOLUTE_TOLERANCE, UNIT_NORM_TOLERANCE


def _cycle_adjacency(n_nodes: int, seed: int) -> torch.Tensor:
    """Weighted cycle adjacency with reproducible positive edge weights.

    :param n_nodes: number of nodes.
    :param seed: seed of the ``np.random.RandomState`` drawing the weights.
    :return: the symmetric ``(n_nodes, n_nodes)`` adjacency.
    :rtype: torch.Tensor
    """
    rng = np.random.RandomState(seed)
    adjacency = np.zeros((n_nodes, n_nodes))
    for node in range(n_nodes):
        weight = rng.uniform(0.5, 1.5)
        adjacency[node, (node + 1) % n_nodes] = weight
        adjacency[(node + 1) % n_nodes, node] = weight
    return torch.as_tensor(adjacency, dtype=torch.float64)


def _explicit_cut(sides: torch.Tensor, adjacency: torch.Tensor) -> float:
    """The cut weight of a partition, summed edge by edge from the definition.

    :param sides: the ``+-1`` partition.
    :param adjacency: the symmetric weighted adjacency.
    :return: ``sum_{i<j} w_ij (1 - s_i s_j) / 2``.
    :rtype: float
    """
    n_nodes = adjacency.shape[0]
    return float(
        sum(
            adjacency[first, second] * (1.0 - sides[first] * sides[second]) / 2.0
            for first in range(n_nodes)
            for second in range(first + 1, n_nodes)
        )
    )


def _brute_force_max_cut(adjacency: torch.Tensor) -> float:
    """Exact maximum cut over the ``2^{n-1}`` sign assignments.

    :param adjacency: the symmetric weighted adjacency.
    :return: the maximum cut weight.
    :rtype: float
    """
    n_nodes = adjacency.shape[0]
    return max(
        _explicit_cut(torch.as_tensor((1.0,) + signs, dtype=torch.float64), adjacency)
        for signs in product((1.0, -1.0), repeat=n_nodes - 1)
    )


def _correlation_matrix(n_nodes: int, seed: int) -> torch.Tensor:
    """A random PSD correlation matrix with unit diagonal, the shape a model's read-out hands the rounding.

    :param n_nodes: the matrix dimension.
    :param seed: seed of the ``np.random.RandomState`` drawing the root.
    :return: the symmetric ``(n_nodes, n_nodes)`` matrix.
    :rtype: torch.Tensor
    """
    root = np.random.RandomState(seed).normal(size=(n_nodes, n_nodes))
    matrix = torch.as_tensor(root @ root.T, dtype=torch.float64)
    scale = torch.sqrt(torch.diagonal(matrix))
    return matrix / torch.outer(scale, scale)


def _unbatched_cut(correlations: torch.Tensor, adjacency: torch.Tensor, n_hyperplanes: int, random_state: int) -> float:
    """The pre-batching rounding, transcribed, as the oracle the batched implementation is pinned against.

    :param correlations: the two-point correlation matrix.
    :param adjacency: the symmetric non-negative weighted adjacency.
    :param n_hyperplanes: the rounding budget.
    :param random_state: the hyperplane seed.
    :return: the best cut weight, 1-opt refined.
    :rtype: float
    """
    from majorana_optimization.maxcut.one_opt_refinement import OneOptRefinement

    n_nodes = adjacency.shape[0]
    vectors = CorrelationRounding.embedding_vectors(correlations)
    generator = torch.Generator().manual_seed(random_state)
    candidates = [CorrelationRounding.signs(vectors[:, -1])]
    candidates += [
        CorrelationRounding.signs(vectors @ torch.randn(n_nodes, generator=generator, dtype=torch.float64))
        for _ in range(n_hyperplanes)
    ]
    total_weight = 0.5 * float(adjacency.sum())
    best_sides, best_cut = None, -float("inf")
    for sides in candidates:
        cut = 0.5 * (total_weight - 0.5 * float(sides @ adjacency @ sides))
        if cut > best_cut:
            best_sides, best_cut = sides, cut
    _, refined_energy, _ = OneOptRefinement().refine(adjacency.numpy(), best_sides.numpy())
    return 0.5 * (total_weight - refined_energy)


class TestCorrelationRounding:
    """Tests of the single hyperplane read-out shared by every variational model of the package
    (:class:`~majorana_optimization.maxcut.CorrelationRounding`, Goemans & Williamson 1995, JACM 42, 1115).
    """

    def test_the_eigh_falls_back_to_the_host_when_the_gpu_backend_refuses(self) -> None:
        """At n = 32768 the `syevd` workspace overflows int32; the rounding falls back to the host."""
        import majorana_optimization.maxcut.correlation_rounding as module

        host = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)

        class FakeCudaTensor:
            """Reports as CUDA and yields the host tensor, which is all the fallback path touches."""

            shape = host.shape
            is_cuda = True
            device = host.device
            dtype = host.dtype

            @staticmethod
            def detach():
                return host

            @staticmethod
            def cpu():
                return host

        def refuse(_):
            raise RuntimeError(
                "cusolver error: CUSOLVER_STATUS_INVALID_VALUE, when calling "
                "`cusolverDnXsyevd_bufferSize(handle, params, jobz, uplo, n, CUDA_R_64F, ...)`"
            )

        with mock.patch.object(module.torch.linalg, "eigh", side_effect=refuse):
            values, vectors = module.CorrelationRounding._eigh(FakeCudaTensor())

        np.testing.assert_allclose(values.numpy(), np.array([1.0, 3.0]), atol=1e-12)
        np.testing.assert_allclose((vectors @ torch.diag(values) @ vectors.T).numpy(), host.numpy(), atol=1e-12)

    def test_a_size_whose_divide_and_conquer_workspace_OVERFLOWS_INT32_never_reaches_torch(self) -> None:
        """The host path is chosen by arithmetic, because at these sizes the failure is a segfault."""
        import majorana_optimization.maxcut.correlation_rounding as module

        assert 2 * 16384**2 + 6 * 16384 + 1 < 2**31, "n = 16384 must not be diverted"
        assert 2 * 32768**2 + 6 * 32768 + 1 >= 2**31, "n = 32768 must be diverted"

        host = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)

        class BigTensor:
            """Claims an overflowing n while holding a 2x2, so the routing is testable in milliseconds."""

            shape = (32768, 32768)
            is_cuda = False
            device = host.device
            dtype = host.dtype

            @staticmethod
            def detach():
                return host

            @staticmethod
            def cpu():
                return host

        def must_not_be_called(_):
            raise AssertionError("torch.linalg.eigh was called at a size whose workspace overflows int32")

        with mock.patch.object(module.torch.linalg, "eigh", side_effect=must_not_be_called):
            values, vectors = module.CorrelationRounding._eigh(BigTensor())

        np.testing.assert_allclose(values.numpy(), np.array([1.0, 3.0]), atol=1e-12)

    def test_the_host_driver_is_evr_first_and_never_the_overflowing_default(self) -> None:
        """scipy's default is `evd` -- the same routine that overflows."""
        import majorana_optimization.maxcut.correlation_rounding as module

        host = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        drivers = []
        import scipy.linalg

        real = scipy.linalg.eigh

        def spy(matrix, *args, **kwargs):
            drivers.append(kwargs.get("driver"))
            return real(matrix, *args, **kwargs)

        with mock.patch.object(scipy.linalg, "eigh", side_effect=spy):
            module.CorrelationRounding._host_eigh(host, reason="test")
        assert drivers[0] == "evr", f"the host path must try 'evr' first, got {drivers[0]!r}"
        assert "evd" not in drivers, "'evd' is the routine that overflows int32; it must never be used"

    def test_a_driver_that_fails_to_converge_falls_back_to_the_sturdier_one(self) -> None:
        """MRRR can fail on a pathologically clustered spectrum where QR still succeeds."""
        import majorana_optimization.maxcut.correlation_rounding as module

        host = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        drivers = []
        import scipy.linalg

        real = scipy.linalg.eigh

        def flaky(matrix, *args, **kwargs):
            drivers.append(kwargs.get("driver"))
            if kwargs.get("driver") == "evr":
                raise numpy_linalg_error("evr did not converge")
            return real(matrix, *args, **kwargs)

        from numpy.linalg import LinAlgError as numpy_linalg_error

        with mock.patch.object(scipy.linalg, "eigh", side_effect=flaky):
            values, _ = module.CorrelationRounding._host_eigh(host, reason="test")
        assert drivers == ["evr", "ev"], drivers
        np.testing.assert_allclose(values.numpy(), np.array([1.0, 3.0]), atol=1e-12)

    def test_both_safe_drivers_agree_so_the_fallback_does_not_change_the_answer(self) -> None:
        """`evr` and `ev` are two algorithms for one decomposition; the numbers must not depend on which."""
        import scipy.linalg

        rng = np.random.default_rng(3)
        base = rng.standard_normal((64, 64))
        matrix = (base + base.T) / 2.0
        by_evr = scipy.linalg.eigh(matrix, driver="evr")[0]
        by_ev = scipy.linalg.eigh(matrix, driver="ev")[0]
        np.testing.assert_allclose(by_evr, by_ev, atol=1e-10)

    def test_the_host_result_agrees_with_divide_and_conquer(self) -> None:
        """`ev` and `evd` are two algorithms for one decomposition; the answer must not depend on which."""
        import majorana_optimization.maxcut.correlation_rounding as module

        generator = np.random.default_rng(11)
        raw = generator.standard_normal((48, 48))
        matrix = torch.as_tensor((raw + raw.T) / 2)

        reference_values, reference_vectors = torch.linalg.eigh(matrix)
        values, vectors = module.CorrelationRounding._host_eigh(matrix, reason="test")

        np.testing.assert_allclose(values.numpy(), reference_values.numpy(), atol=1e-11)
        np.testing.assert_allclose(
            (vectors * values) @ vectors.T,
            (reference_vectors * reference_values) @ reference_vectors.T,
            atol=1e-11,
        )

    def test_a_host_failure_is_not_swallowed(self) -> None:
        """When the host path fails too the error propagates."""
        import scipy.linalg

        import majorana_optimization.maxcut.correlation_rounding as module

        matrix = torch.eye(2, dtype=torch.float64)
        with mock.patch.object(module.torch.linalg, "eigh", side_effect=RuntimeError("gpu said no")):
            with mock.patch.object(scipy.linalg, "eigh", side_effect=RuntimeError("host lapack died")):
                with pytest.raises(RuntimeError, match="host lapack died"):
                    module.CorrelationRounding._eigh(matrix)

    def test_a_perfectly_correlated_matrix_recovers_its_own_partition(self) -> None:
        adjacency = _cycle_adjacency(6, seed=0)
        sides = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
        correlations = torch.outer(sides, sides)
        recovered, cut = CorrelationRounding(n_hyperplanes=0, random_state=0).best_partition(correlations, adjacency)
        assert bool((recovered == sides).all()) or bool((recovered == -sides).all())
        np.testing.assert_allclose(cut, _explicit_cut(sides, adjacency), atol=ABSOLUTE_TOLERANCE)

    def test_the_cut_uses_the_full_correlation_weight(self) -> None:
        adjacency = _cycle_adjacency(6, seed=1)
        for signs in product((1.0, -1.0), repeat=5):
            sides = torch.as_tensor((1.0,) + signs, dtype=torch.float64)
            correlations = torch.outer(sides, sides)
            cut = CorrelationRounding(n_hyperplanes=0, random_state=0, one_opt=False).cut_size(correlations, adjacency)
            np.testing.assert_allclose(cut, _explicit_cut(sides, adjacency), atol=ABSOLUTE_TOLERANCE)

    def test_one_opt_never_lowers_the_reported_cut(self) -> None:
        adjacency = _cycle_adjacency(8, seed=4)
        for signs in product((1.0, -1.0), repeat=4):
            sides = torch.as_tensor((1.0,) + signs + (1.0, -1.0, 1.0), dtype=torch.float64)
            correlations = torch.outer(sides, sides)
            raw = CorrelationRounding(n_hyperplanes=4, random_state=0, one_opt=False).cut_size(correlations, adjacency)
            refined = CorrelationRounding(n_hyperplanes=4, random_state=0, one_opt=True).cut_size(
                correlations, adjacency
            )
            assert refined >= raw - ABSOLUTE_TOLERANCE

    def test_one_opt_output_is_still_a_partition(self) -> None:
        adjacency = _cycle_adjacency(9, seed=5)
        sides = torch.as_tensor([1.0, -1.0] * 4 + [1.0], dtype=torch.float64)
        partition, _ = CorrelationRounding(n_hyperplanes=8, random_state=0).best_partition(
            torch.outer(sides, sides), adjacency
        )
        assert set(partition.unique().tolist()) <= {-1.0, 1.0}
        assert partition.shape == sides.shape

    def test_the_rounded_cut_never_exceeds_the_brute_force_optimum(self) -> None:
        rng = np.random.RandomState(3)
        adjacency = _cycle_adjacency(7, seed=2)
        optimum = _brute_force_max_cut(adjacency)
        rounding = CorrelationRounding(n_hyperplanes=32, random_state=0)
        for _ in range(5):
            root = rng.normal(size=(7, 7))
            correlations = torch.as_tensor(root @ root.T, dtype=torch.float64)
            scale = torch.sqrt(torch.diagonal(correlations))
            correlations = correlations / torch.outer(scale, scale)
            assert rounding.cut_size(correlations, adjacency) <= optimum + ABSOLUTE_TOLERANCE

    def test_negative_edge_weights_are_rejected(self) -> None:
        adjacency = _cycle_adjacency(4, seed=0)
        adjacency[0, 1] = adjacency[1, 0] = -1.0
        with pytest.raises(ValueError, match="non-negative edge weights"):
            CorrelationRounding(n_hyperplanes=4, random_state=0).cut_size(torch.eye(4, dtype=torch.float64), adjacency)

    def test_the_embedding_rows_are_unit_norm(self) -> None:
        rng = np.random.RandomState(7)
        root = rng.normal(size=(5, 5))
        correlations = torch.as_tensor(root @ root.T, dtype=torch.float64)
        vectors = CorrelationRounding.embedding_vectors(correlations)
        np.testing.assert_allclose(torch.linalg.norm(vectors, dim=1).numpy(), np.ones(5), atol=UNIT_NORM_TOLERANCE)

    def test_an_indefinite_matrix_is_clipped_rather_than_rejected(self) -> None:
        correlations = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64) - 1e-15 * torch.eye(2)
        vectors = CorrelationRounding.embedding_vectors(correlations)
        assert bool(torch.isfinite(vectors).all())

    def test_the_two_frames_round_an_identical_correlation_matrix_identically(self) -> None:
        from majorana_optimization.models import GammaQaoa
        from majorana_optimization.qaoa_models import QAOA

        adjacency = _cycle_adjacency(6, seed=4)
        rng = np.random.RandomState(11)
        root = rng.normal(size=(6, 6))
        correlations = torch.as_tensor(root @ root.T, dtype=torch.float64)
        scale = torch.sqrt(torch.diagonal(correlations))
        correlations = correlations / torch.outer(scale, scale)

        qaoa = QAOA(n_layers=1, random_state=17, readout="rounding", n_round_hyperplanes=64)
        qaoa._set_parameters(adjacency)
        qaoa.correlation_matrix = lambda **kwargs: correlations
        gamma_qaoa = GammaQaoa(n_layers=1, n_iterations=1, chi_threshold=16, random_state=17, n_round_hyperplanes=64)
        gamma_qaoa._set_parameters(adjacency)
        gamma_qaoa.correlation_matrix = lambda **kwargs: correlations

        assert qaoa.cut_size() == gamma_qaoa.cut_size()

    def test_the_batched_draw_reproduces_the_unbatched_loop_at_batch_one(self) -> None:
        for n_nodes, n_hyperplanes in ((6, 1), (6, 17), (10, 64)):
            adjacency = _cycle_adjacency(n_nodes, seed=n_nodes)
            correlations = _correlation_matrix(n_nodes, seed=n_hyperplanes)
            reference = _unbatched_cut(correlations, adjacency, n_hyperplanes, random_state=3)
            batched = CorrelationRounding(n_hyperplanes=n_hyperplanes, random_state=3, batch_size=1).cut_size(
                correlations, adjacency
            )
            assert batched == reference, f"n={n_nodes} K={n_hyperplanes}"

    def test_the_batch_size_cannot_move_a_result_at_the_default_budget(self) -> None:
        correlations, adjacency = _correlation_matrix(20, seed=1), _cycle_adjacency(20, seed=1)
        at_budget = {
            batch: CorrelationRounding(n_hyperplanes=256, random_state=3, batch_size=batch).cut_size(
                correlations, adjacency
            )
            for batch in (1, 7, 256, 2000)
        }
        assert len(set(at_budget.values())) == 1, f"batch size moved a result at the default budget: {at_budget}"

    def test_the_batch_size_selects_the_sample_above_the_sequential_budget(self) -> None:
        correlations, adjacency = _correlation_matrix(20, seed=1), _cycle_adjacency(20, seed=1)
        budget = CorrelationRounding.SEQUENTIAL_MAX_BUDGET * 4
        cuts = {
            batch: CorrelationRounding(n_hyperplanes=budget, random_state=3, batch_size=batch).cut_size(
                correlations, adjacency
            )
            for batch in (1, 7, 2000)
        }
        assert len(set(cuts.values())) > 1, "the batch size is expected to select the sample; it did not"
        assert (max(cuts.values()) - min(cuts.values())) / max(cuts.values()) < 0.1
        raw_deterministic = CorrelationRounding(n_hyperplanes=0, random_state=3, one_opt=False).cut_size(
            correlations, adjacency
        )
        raw_cuts = [
            CorrelationRounding(n_hyperplanes=budget, random_state=3, batch_size=batch, one_opt=False).cut_size(
                correlations, adjacency
            )
            for batch in (1, 7, 2000)
        ]
        assert min(raw_cuts) >= raw_deterministic - ABSOLUTE_TOLERANCE

    def test_the_same_seed_and_batch_size_are_reproducible(self) -> None:
        correlations, adjacency = _correlation_matrix(12, seed=5), _cycle_adjacency(12, seed=5)
        first, second = (
            CorrelationRounding(n_hyperplanes=1000, random_state=8).cut_size(correlations, adjacency) for _ in range(2)
        )
        assert first == second

    def test_a_large_budget_runs_in_constant_memory(self) -> None:
        correlations, adjacency = _correlation_matrix(12, seed=2), _cycle_adjacency(12, seed=2)
        rounding = CorrelationRounding(n_hyperplanes=100_000, random_state=0)
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        cut = rounding.cut_size(correlations, adjacency)
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        assert cut > 0.0
        assert after - before < 200 * 1024, f"peak grew by {(after - before) / 1024:.0f} MB"

    def test_the_deterministic_candidate_survives_a_zero_budget(self) -> None:
        correlations, adjacency = _correlation_matrix(8, seed=9), _cycle_adjacency(8, seed=9)
        assert CorrelationRounding(n_hyperplanes=0, random_state=0).cut_size(correlations, adjacency) > 0.0

    @staticmethod
    def _cut_of(bits, adjacency) -> float:
        """The cut weight a 0/1 assignment achieves on a weighted graph.

        :param bits: the 0/1 assignment.
        :param adjacency: the weighted adjacency.
        :return: the cut weight.
        :rtype: float
        """
        import numpy as np

        values = np.asarray(bits, dtype=float)
        weights = np.asarray(adjacency, dtype=float)
        n_nodes = len(values)
        return 0.5 * float(
            sum(weights[i, j] * (values[i] != values[j]) for i in range(n_nodes) for j in range(n_nodes))
        )

    def test_cut_size_keeps_the_assignment_it_chose(self) -> None:
        """``cut_size`` records the assignment of its best cut, so a caller does not re-run the rounding."""
        import numpy as np
        import torch

        from majorana_optimization.maxcut import CorrelationRounding

        rng = np.random.RandomState(0)
        n_nodes = 8
        adjacency = np.zeros((n_nodes, n_nodes))
        for first in range(n_nodes):
            for second in range(first + 1, n_nodes):
                adjacency[first, second] = adjacency[second, first] = rng.uniform(0.5, 1.5)
        correlations = np.eye(n_nodes)
        for first in range(n_nodes):
            for second in range(first + 1, n_nodes):
                correlations[first, second] = correlations[second, first] = rng.uniform(-0.9, 0.9)

        rounding = CorrelationRounding(n_hyperplanes=32, random_state=0)
        cut = rounding.cut_size(
            torch.as_tensor(correlations, dtype=torch.float64),
            torch.as_tensor(adjacency, dtype=torch.float64),
        )
        assert rounding.partition_ is not None
        bits = [int((1.0 - float(spin)) / 2.0) for spin in rounding.partition_]
        assert set(bits) <= {0, 1}
        assert self._cut_of(bits, adjacency) == pytest.approx(cut)

    @staticmethod
    def _out_of_place_embedding(correlations: torch.Tensor, host: bool) -> torch.Tensor:
        """The embedding computed out of place, the bit-for-bit reference for the in-place one."""
        matrix = correlations.to(dtype=torch.float64)
        matrix = 0.5 * (matrix + matrix.T)
        if host:
            eigenvalues, eigenvectors = CorrelationRounding._host_eigh(matrix, reason="reference")
        else:
            eigenvalues, eigenvectors = CorrelationRounding._eigh(matrix)
        vectors = eigenvectors * torch.clamp(eigenvalues, min=0.0).sqrt()
        norms = torch.linalg.norm(vectors, dim=1, keepdim=True)
        return vectors / torch.clamp(norms, min=1e-12)

    @pytest.mark.parametrize("n_nodes", [1, 2, 7, 30])
    @pytest.mark.parametrize("layout", ["row-major", "column-major", "negative-zeros"])
    @pytest.mark.parametrize("host", [False, True])
    def test_the_in_place_embedding_is_bit_identical_to_the_out_of_place_one(
        self, n_nodes: int, layout: str, host: bool
    ) -> None:
        """Symmetrised in tiles, scaled in place, and still the same bits and layout as the half-sum form."""
        generator = torch.Generator().manual_seed(n_nodes)
        base = torch.randn(n_nodes, n_nodes, dtype=torch.float64, generator=generator)
        matrix = base @ base.T + 0.1 * base
        if layout == "column-major":
            matrix = matrix.t().contiguous().t()
        elif layout == "negative-zeros":
            matrix = torch.where(base.abs() < 0.3, torch.tensor(-0.0, dtype=torch.float64), matrix)
        with (
            mock.patch.object(CorrelationRounding, "SYMMETRIZE_BLOCK", 4),
            mock.patch.object(CorrelationRounding, "_syevd_workspace_overflows", staticmethod(lambda _n: host)),
        ):
            expected = self._out_of_place_embedding(matrix.clone(), host)
            vectors = CorrelationRounding.embedding_vectors(matrix)
        assert torch.equal(vectors.view(torch.int64), expected.view(torch.int64))
        assert vectors.stride() == expected.stride()

    def test_embedding_vectors_leaves_its_input_untouched(self) -> None:
        """The public embedding works on a private copy: callers such as the gammaQAOA models keep their matrix."""
        generator = torch.Generator().manual_seed(3)
        base = torch.randn(9, 9, dtype=torch.float64, generator=generator)
        matrix = base + 0.5 * base.T
        original = matrix.clone()
        CorrelationRounding.embedding_vectors(matrix)
        assert torch.equal(matrix.view(torch.int64), original.view(torch.int64))

    def test_the_consuming_embedding_takes_the_matrix_out_of_its_holder(self) -> None:
        """The holder is emptied, so the caller keeps no reference that would pin the N x N matrix."""
        generator = torch.Generator().manual_seed(4)
        base = torch.randn(6, 6, dtype=torch.float64, generator=generator)
        matrix = base @ base.T
        expected = self._out_of_place_embedding(matrix.clone(), host=False)
        holder = [matrix]
        vectors = CorrelationRounding.embedding_vectors_consuming(holder)
        assert holder == []
        assert torch.equal(vectors.view(torch.int64), expected.view(torch.int64))

    @pytest.mark.parametrize("n_nodes, block", [(1, 4), (5, 2), (9, 4), (12, 5), (8, 64)])
    def test_symmetrize_in_place_is_the_half_sum(self, n_nodes: int, block: int) -> None:
        """Both triangles hold exactly ``0.5 * (M + M^T)``, whatever the tile edge."""
        generator = torch.Generator().manual_seed(n_nodes + block)
        matrix = torch.randn(n_nodes, n_nodes, dtype=torch.float64, generator=generator)
        expected = 0.5 * (matrix + matrix.T)
        with mock.patch.object(CorrelationRounding, "SYMMETRIZE_BLOCK", block):
            CorrelationRounding._symmetrize_(matrix)
        assert torch.equal(matrix.view(torch.int64), expected.view(torch.int64))

    @pytest.mark.parametrize("n_nodes", [1, 5, 64, 301])
    @pytest.mark.parametrize("layout", ["row-major", "column-major", "rank-one"])
    def test_the_in_place_host_eigh_is_bit_identical_and_leaves_its_input_alone(
        self, n_nodes: int, layout: str
    ) -> None:
        """One host copy handed to LAPACK in place gives the same bits as the two-copy path, input untouched."""
        generator = torch.Generator().manual_seed(n_nodes)
        base = torch.randn(n_nodes, n_nodes, dtype=torch.float64, generator=generator)
        matrix = {
            "row-major": base @ base.T,
            "column-major": (base @ base.T).t().contiguous().t(),
            "rank-one": torch.outer(base[0], base[0]),
        }[layout]
        CorrelationRounding._symmetrize_(matrix)
        original = matrix.clone()
        expected_values, expected_vectors = CorrelationRounding._host_eigh(matrix, reason="reference")
        values, vectors = CorrelationRounding._host_eigh_in_place(matrix, reason="in place")
        assert torch.equal(values.view(torch.int64), expected_values.view(torch.int64))
        assert torch.equal(vectors.view(torch.int64), expected_vectors.view(torch.int64))
        assert vectors.stride() == expected_vectors.stride()
        assert torch.equal(matrix.view(torch.int64), original.view(torch.int64))

    def test_a_failed_driver_is_retried_on_a_restored_copy(self) -> None:
        """MRRR overwrote the only host copy before failing: the fallback must still see the original matrix."""
        import scipy.linalg

        real_eigh = scipy.linalg.eigh

        def failing_mrrr(array: np.ndarray, driver: str = None, overwrite_a: bool = False, **kwargs):
            if driver == "evr":
                array[...] = 12345.0
                raise np.linalg.LinAlgError("simulated MRRR failure")
            return real_eigh(array, driver=driver, overwrite_a=overwrite_a, **kwargs)

        generator = torch.Generator().manual_seed(40)
        base = torch.randn(40, 40, dtype=torch.float64, generator=generator)
        matrix = CorrelationRounding._symmetrize_(base @ base.T)
        with mock.patch.object(scipy.linalg, "eigh", failing_mrrr):
            values, vectors = CorrelationRounding._host_eigh_in_place(matrix, reason="failing MRRR")
        expected_values, expected_vectors = real_eigh(matrix.numpy(), driver="ev")
        np.testing.assert_array_equal(values.numpy(), expected_values)
        np.testing.assert_array_equal(vectors.numpy(), expected_vectors)

    def test_the_in_place_host_eigh_makes_one_host_copy_fewer(self) -> None:
        """scipy's private column-major copy is gone: one N x N of NumPy memory less during the solve."""
        import tracemalloc

        n_nodes = 600
        unit = 8.0 * n_nodes * n_nodes
        generator = torch.Generator().manual_seed(6)
        base = torch.randn(n_nodes, n_nodes, dtype=torch.float64, generator=generator)
        matrix = CorrelationRounding._symmetrize_(base @ base.T)
        peaks = []
        for solve in (CorrelationRounding._host_eigh, CorrelationRounding._host_eigh_in_place):
            tracemalloc.start()
            solve(matrix, reason="memory")
            peaks.append(tracemalloc.get_traced_memory()[1] / unit)
            tracemalloc.stop()
        assert peaks[0] - peaks[1] > 0.9, f"expected one N x N less, got {peaks}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="the in-place host path is taken for device matrices")
    def test_a_device_embedding_through_the_in_place_host_path_is_bit_identical(self) -> None:
        """On a card, the embedding's in-place host solve gives the same bits as the two-copy host solve."""
        generator = torch.Generator().manual_seed(8)
        base = torch.randn(200, 200, dtype=torch.float64, generator=generator)
        matrix = (base @ base.T).cuda()
        with mock.patch.object(CorrelationRounding, "_syevd_workspace_overflows", staticmethod(lambda _n: True)):
            in_place = CorrelationRounding.embedding_vectors(matrix)
            with mock.patch.object(
                CorrelationRounding,
                "_host_eigh_in_place",
                staticmethod(lambda m, reason: tuple(t.cpu() for t in CorrelationRounding._host_eigh(m, reason))),
            ):
                two_copies = CorrelationRounding.embedding_vectors(matrix)
        assert torch.equal(in_place.view(torch.int64), two_copies.view(torch.int64))
