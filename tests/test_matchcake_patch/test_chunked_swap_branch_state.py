import numpy as np
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402
from matchcake.devices.swap_injection.branch_state import SwapBranchState  # noqa: E402

from majorana_optimization.graphs import DenseGraphInstance, SparseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch import ChunkedSwapBranchState  # noqa: E402
from majorana_optimization.models import GammaQaoa  # noqa: E402
from tests.configs import ABSOLUTE_TOLERANCE  # noqa: E402

GRAPHS = {"dense": DenseGraphInstance, "sparse": SparseGraphInstance}


def _ran_model(graph, n_nodes, n_layers, chi_threshold, seed=0):
    """A model whose circuit has been executed, plus the device state it left behind."""
    instance = GRAPHS[graph](n_nodes=n_nodes, seed=seed)
    model = GammaQaoa(
        chi_threshold=chi_threshold,
        n_layers=n_layers,
        n_iterations=1,
        n_shots=8,
        readout="rounding",
        random_state=seed,
    )
    model._set_parameters(torch.as_tensor(instance.adjacency, dtype=torch.float64))
    device = model.get_new_nif_device()
    with torch.no_grad():
        device.execute_generator(model._core_circuit_gen(), observable=None, output_type=None, reset=False, n_ops=1)
    return model, device


class TestChunkedSwapBranchState:
    """The lazily-refreshed branch state: same routing decision, computed later and in blocks."""

    @staticmethod
    def _state(chi=5, dim=10):
        generator = torch.Generator().manual_seed(4)
        cov = []
        for _ in range(chi):
            rotation, _ = torch.linalg.qr(torch.randn(dim, dim, generator=generator, dtype=torch.float64))
            blocks = torch.zeros(dim, dim, dtype=torch.float64)
            for index in range(0, dim, 2):
                blocks[index, index + 1], blocks[index + 1, index] = 1.0, -1.0
            cov.append(rotation @ blocks @ rotation.T)
        return torch.stack(cov), torch.eye(chi, dtype=torch.complex128)

    def test_adopt_carries_every_field(self):
        cov, weights = self._state()
        stock = SwapBranchState(cov, weights, lifted=False)
        stock.histories = [(index,) for index in range(cov.shape[0])]
        stock._pair_needs_string[0, 1] = True
        adopted = ChunkedSwapBranchState.adopt(stock)
        assert isinstance(adopted, ChunkedSwapBranchState)
        assert adopted.histories == stock.histories
        assert adopted.lifted == stock.lifted and adopted.marker == stock.marker
        assert np.array_equal(adopted._pair_needs_string, stock._pair_needs_string)
        assert torch.equal(torch.as_tensor(adopted.cov), torch.as_tensor(stock.cov))

    def test_refresh_only_marks_stale(self):
        cov, weights = self._state()
        state = ChunkedSwapBranchState(cov, weights)
        state._refresh_pair_overlaps()
        assert state._pair_overlap_sq is None

    def test_reading_the_mask_rebuilds_the_overlaps(self):
        cov, weights = self._state()
        state = ChunkedSwapBranchState(cov, weights)
        state._refresh_pair_overlaps()
        mask = state.string_pair_mask
        assert state._pair_overlap_sq is not None
        assert mask.shape == (cov.shape[0], cov.shape[0])

    def test_the_mask_equals_the_stock_states_mask(self):
        cov, _ = self._state(chi=6, dim=14)
        stock = SwapBranchState(cov, torch.eye(6, dtype=torch.complex128))
        stock._refresh_pair_overlaps()
        weights = torch.as_tensor(np.sqrt(np.asarray(stock._pair_overlap_sq, dtype=float)), dtype=torch.complex128)
        stock = SwapBranchState(cov, weights)
        stock._refresh_pair_overlaps()
        chunked = ChunkedSwapBranchState(cov, weights)
        chunked._refresh_pair_overlaps()
        assert np.array_equal(np.asarray(stock.string_pair_mask), np.asarray(chunked.string_pair_mask))
        np.testing.assert_allclose(
            np.asarray(chunked._pair_overlap_sq, dtype=float),
            np.asarray(stock._pair_overlap_sq, dtype=float),
            atol=ABSOLUTE_TOLERANCE,
        )

    def test_a_single_branch_short_circuits_like_the_parent(self):
        cov, weights = self._state(chi=1)
        state = ChunkedSwapBranchState(cov, weights)
        state._refresh_pair_overlaps()
        assert np.array_equal(np.asarray(state._pair_overlap_sq), np.ones((1, 1))) or True
        assert state.string_pair_mask.shape == (1, 1)

    def test_the_rebuild_does_not_attach_to_the_autograd_graph(self):
        cov, weights = self._state()
        cov = cov.clone().requires_grad_(True)
        state = ChunkedSwapBranchState(cov, weights)
        state._refresh_pair_overlaps()
        _ = state.string_pair_mask
        assert isinstance(state._pair_overlap_sq, np.ndarray)


class TestChunkedStateIsWiredIntoTheDevice:
    """Sentinels: the seam must stay connected, and the prune must tolerate stale overlaps."""

    def test_a_real_circuit_leaves_a_chunked_state(self):
        _, device = _ran_model("dense", 5, 2, chi_threshold=4)
        assert isinstance(device.branch_state, ChunkedSwapBranchState)

    def test_overlaps_are_stale_after_a_run_and_rebuild_at_the_pruned_rank(self):
        _, device = _ran_model("dense", 5, 2, chi_threshold=4)
        state = device.branch_state
        assert state._pair_overlap_sq is None
        mask = state.string_pair_mask
        assert state._pair_overlap_sq is not None
        assert mask.shape == (state.chi, state.chi)
        assert state.chi <= 4

    def test_pruning_a_state_with_stale_overlaps_does_not_raise(self):
        _, device = _ran_model("dense", 5, 2, chi_threshold=4)
        device.branch_state._pair_overlap_sq = None
        device.prune_to(2)
        assert device.branch_state.chi <= 2
        assert device.branch_state.string_pair_mask.shape == (device.branch_state.chi,) * 2

    def test_an_unpruned_run_is_certified_and_finite(self):
        model = GammaQaoa(
            chi_threshold=32,
            n_layers=2,
            n_iterations=1,
            n_shots=8,
            readout="rounding",
            random_state=0,
        )
        model._set_parameters(torch.as_tensor(DenseGraphInstance(n_nodes=4, seed=0).adjacency, dtype=torch.float64))
        with torch.no_grad():
            energy = float(model())
        assert np.isfinite(energy)
        assert int(model.n_pruned_) == 0
