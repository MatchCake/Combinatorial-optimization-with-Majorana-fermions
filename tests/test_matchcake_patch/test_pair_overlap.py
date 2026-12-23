import numpy as np
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402
from matchcake.devices.swap_injection.branch_state import (  # noqa: E402
    DEGENERATE_OVERLAP_TOL,
    SwapBranchState,
)
from matchcake.utils._pfaffian import signed_pfaffian_complex  # noqa: E402

from majorana_optimization.matchcake_patch import gram_pair_overlap_matrix  # noqa: E402
from majorana_optimization.matchcake_patch.pair_ratio import (  # noqa: E402
    LIVE_PAIR_TENSORS,
    pair_chunk_size,
)
from tests.configs import ABSOLUTE_TOLERANCE  # noqa: E402
from tests.test_matchcake_patch.pair_overlap_oracle import (  # noqa: E402
    LIVE_OVERLAP_TENSORS,
    pair_overlap_matrix,
)


def _orthogonal_covariance(dim, seed):
    """A valid pure-Gaussian Majorana covariance: real, antisymmetric, orthogonal."""
    generator = torch.Generator().manual_seed(seed)
    rotation, _ = torch.linalg.qr(torch.randn(dim, dim, generator=generator, dtype=torch.float64))
    blocks = torch.zeros(dim, dim, dtype=torch.float64)
    for index in range(0, dim, 2):
        blocks[index, index + 1], blocks[index + 1, index] = 1.0, -1.0
    return rotation @ blocks @ rotation.T


def _stock(cov):
    """matchcake's own expression, verbatim from SwapBranchState._refresh_pair_overlaps."""
    chi, dim = cov.shape[0], cov.shape[-1]
    pair_pfaffians = signed_pfaffian_complex(cov[:, None] + cov[None, :])
    overlap_sq = torch.abs(torch.as_tensor(pair_pfaffians)) * 2.0 ** (-dim / 2)
    return overlap_sq.reshape(chi, chi, -1).amin(dim=-1).numpy()


class TestPairOverlapMatrix:
    """The chunked, Hermitian-halved replacement for the branch state's overlap refresh."""

    @staticmethod
    def _covariances(chi, dim=10, batch=None):
        base = torch.stack([_orthogonal_covariance(dim, seed) for seed in range(chi)])
        if batch is None:
            return base
        return torch.stack(
            [torch.stack([_orthogonal_covariance(dim, 100 * b + a) for b in range(batch)]) for a in range(chi)]
        )

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 1000])
    def test_every_chunk_size_reproduces_the_stock_grid(self, chunk_size):
        cov = self._covariances(6)
        expected = _stock(cov)
        obtained = pair_overlap_matrix(cov, chunk_size=chunk_size)
        assert np.array_equal(obtained, expected)

    def test_the_default_chunk_size_reproduces_the_stock_grid(self):
        cov = self._covariances(9, dim=14)
        assert np.array_equal(pair_overlap_matrix(cov), _stock(cov))

    @pytest.mark.parametrize("batch", [1, 2, 3])
    def test_covariance_batch_axes_are_reduced_like_the_stock_grid(self, batch):
        cov = self._covariances(5, dim=10, batch=batch)
        assert np.array_equal(pair_overlap_matrix(cov, chunk_size=2), _stock(cov))

    def test_the_grid_is_exactly_symmetric(self):
        obtained = pair_overlap_matrix(self._covariances(7, dim=14))
        assert np.array_equal(obtained, obtained.T)

    @pytest.mark.parametrize("chi", [1, 2])
    def test_degenerate_branch_counts(self, chi):
        cov = self._covariances(chi)
        obtained = pair_overlap_matrix(cov, chunk_size=1)
        assert obtained.shape == (chi, chi)
        assert np.array_equal(obtained, _stock(cov))

    def test_a_branch_paired_with_itself_is_maximally_overlapping(self):
        obtained = pair_overlap_matrix(self._covariances(4))
        np.testing.assert_allclose(np.diag(obtained), np.ones(4), atol=ABSOLUTE_TOLERANCE)

    def test_an_explicit_dim_overrides_the_inferred_one(self):
        cov = self._covariances(3, dim=10)
        assert np.array_equal(pair_overlap_matrix(cov, dim=10), pair_overlap_matrix(cov))

    def test_a_non_positive_chunk_size_is_rejected(self):
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            pair_overlap_matrix(self._covariances(3), chunk_size=0)

    def test_the_result_matches_the_branch_state_that_will_consume_it(self):
        cov = self._covariances(6, dim=10)
        state = SwapBranchState(cov, torch.eye(6, dtype=torch.complex128))
        state._refresh_pair_overlaps()
        assert np.array_equal(pair_overlap_matrix(cov), np.asarray(state._pair_overlap_sq))


class TestOverlapChunkSizing:
    """The sizing constant depends on the pipeline."""

    def test_the_overlap_pipeline_is_cheaper_per_pair_than_transition_cov(self):
        assert LIVE_OVERLAP_TENSORS < LIVE_PAIR_TENSORS
        assert pair_chunk_size(30, live_tensors=LIVE_OVERLAP_TENSORS) > pair_chunk_size(30)

    def test_chunk_size_scales_inversely_with_the_live_tensor_count(self):
        target = 2 * 1024**3
        assert pair_chunk_size(22, target, live_tensors=2) == 2 * pair_chunk_size(22, target, live_tensors=4)

    def test_the_default_live_tensor_count_is_unchanged(self):
        assert pair_chunk_size(30) == pair_chunk_size(30, live_tensors=LIVE_PAIR_TENSORS)


def _ran_branch_state(model_class, graph_class, n_nodes, n_layers, chi_threshold):
    """The branch state a model's circuit leaves behind, built without autograd."""
    instance = graph_class(n_nodes=n_nodes, seed=0)
    model = model_class(
        chi_threshold=chi_threshold, n_layers=n_layers, n_iterations=1, random_state=0
    )
    model._set_parameters(torch.as_tensor(instance.adjacency, dtype=torch.float64))
    device = model.get_new_nif_device()
    with torch.no_grad():
        device.execute_generator(model._core_circuit_gen(), observable=None, output_type=None, reset=False, n_ops=1)
    return device.branch_state


class TestGramPairOverlapMatrix:
    """Overlaps read off the weight matrix: the Pfaffian grid's values on every untainted pair, for free."""

    @pytest.mark.parametrize(
        "model_name, graph_name, n_nodes, n_layers, chi_threshold",
        [
            ("GammaQaoa", "DenseGraphInstance", 6, 2, 16),
            ("GammaQaoa", "SparseGraphInstance", 8, 3, 16),
            ("GammaQaoa", "DenseGraphInstance", 7, 2, 8),
            ("GammaQaoaFswap", "DenseGraphInstance", 5, 2, 8),
            ("GammaQaoaFswap", "SparseGraphInstance", 6, 2, 8),
        ],
    )
    def test_gram_overlaps_match_the_pfaffian_grid_on_untainted_pairs(
        self, model_name, graph_name, n_nodes, n_layers, chi_threshold
    ):
        import majorana_optimization.graphs as graphs
        import majorana_optimization.models as models

        state = _ran_branch_state(
            getattr(models, model_name), getattr(graphs, graph_name), n_nodes, n_layers, chi_threshold
        )
        assert state.chi >= 2
        tainted = np.asarray(state._pair_needs_string, dtype=bool)
        gram = gram_pair_overlap_matrix(state.weights, tainted)
        pfaffian = pair_overlap_matrix(state.cov)
        untainted = ~tainted
        np.testing.assert_allclose(gram[untainted], pfaffian[untainted], atol=1e-9)
        np.testing.assert_array_equal(
            tainted | (gram < DEGENERATE_OVERLAP_TOL), tainted | (pfaffian < DEGENERATE_OVERLAP_TOL)
        )

    def test_tainted_pairs_are_reported_orthogonal(self):
        weights = torch.ones(3, 3, dtype=torch.complex128)
        tainted = np.zeros((3, 3), dtype=bool)
        tainted[0, 2] = tainted[2, 0] = True
        overlap = gram_pair_overlap_matrix(weights, tainted)
        assert overlap[0, 2] == 0.0 and overlap[2, 0] == 0.0
        assert overlap[0, 1] == pytest.approx(1.0)

    def test_a_dead_branch_is_orthogonal_to_everything(self):
        weights = torch.tensor([[1.0, 0.5], [0.5, 0.0]], dtype=torch.complex128)
        overlap = gram_pair_overlap_matrix(weights, np.zeros((2, 2), dtype=bool))
        assert overlap[0, 1] == 0.0 and overlap[1, 1] == 0.0 and overlap[0, 0] == pytest.approx(1.0)

    def test_batch_axes_are_reduced_by_their_minimum(self):
        weights = torch.ones(2, 2, 3, dtype=torch.complex128)
        weights[0, 1, 2] = weights[1, 0, 2] = 0.1
        overlap = gram_pair_overlap_matrix(weights, np.zeros((2, 2), dtype=bool))
        assert overlap[0, 1] == pytest.approx(0.01)

    def test_tiny_weights_do_not_underflow_into_orthogonality(self):
        weights = torch.tensor([[1.0, 0.8], [0.8, 1.0]], dtype=torch.complex128) * 1e-154
        overlap = gram_pair_overlap_matrix(weights, np.zeros((2, 2), dtype=bool))
        np.testing.assert_allclose(overlap, [[1.0, 0.64], [0.64, 1.0]], rtol=1e-12)
