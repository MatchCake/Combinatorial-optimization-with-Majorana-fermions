import weakref

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from majorana_optimization.maxcut import (
    DenseMaxCutInstance,
    GoemansWilliamsonMixing,
)
from tests.configs import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE, UNIT_NORM_TOLERANCE
from tests.test_maxcut.goemans_williamson_golden import GOLDEN_CASES, golden_equal


class _LiveStorageTracker(TorchDispatchMode):
    """The bytes of every tensor storage alive at once, and the most there ever were.

    :param preloaded: tensors already alive when the tracking starts.
    """

    def __init__(self, preloaded: list) -> None:
        super().__init__()
        self.live: dict = {}
        self.peak = 0
        for tensor in preloaded:
            self._register(tensor)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for leaf in torch.utils._pytree.tree_leaves(result):
            self._register(leaf)
        return result

    def _register(self, tensor: object) -> None:
        if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
            return
        storage = tensor.untyped_storage()
        pointer = storage.data_ptr()
        if pointer == 0 or pointer in self.live:
            return
        self.live[pointer] = storage.nbytes()
        weakref.finalize(storage, self.live.pop, pointer, None)
        self.peak = max(self.peak, sum(self.live.values()))


def _host(array: object) -> np.ndarray:
    """A NumPy copy of an engine's array, whichever engine produced it.

    :param array: a NumPy array or a torch tensor on any device.
    :return: the values on the host.
    :rtype: numpy.ndarray
    """
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _row(solver: GoemansWilliamsonMixing, adjacency: np.ndarray) -> dict:
    """Solve and return everything a result.json row records, minus the wall time.

    :param solver: the configured solver.
    :param adjacency: the instance.
    :return: the solution fields, its diagnostics and both budget ladders.
    :rtype: dict
    """
    row = solver.solve(adjacency).as_dict()
    row.pop("wall_time")
    row["cut_at_budget"] = {str(key): value for key, value in solver.cut_at_budget_.items()}
    row["cut_1opt_at_budget"] = {str(key): value for key, value in solver.cut_1opt_at_budget_.items()}
    return row


class TestGoemansWilliamsonMixing:
    def test_sdp_has_unit_norm_rows(self):
        adjacency = DenseMaxCutInstance(12, 0).adjacency
        embedding, sweeps = GoemansWilliamsonMixing(random_state=0)._solve_sdp(adjacency)
        np.testing.assert_allclose(np.linalg.norm(embedding, axis=1), 1.0, atol=UNIT_NORM_TOLERANCE)
        assert sweeps >= 1

    def test_solve_beats_trivial_cut(self):
        instance = DenseMaxCutInstance(10, 1)
        solution = GoemansWilliamsonMixing(n_roundings=20_000, batch_size=1000, random_state=0).solve(
            instance.adjacency
        )
        assert solution.method == "GW"
        assert solution.energy_per_node == solution.eps_per_node
        assert 0.0 <= solution.cut_size <= instance.total_weight + ABSOLUTE_TOLERANCE
        assert solution.energy_per_node * instance.n_nodes < instance.total_weight

    @pytest.mark.parametrize("case", GOLDEN_CASES, ids=lambda case: f"N{case['n_nodes']}-s{case['seed']}")
    def test_the_numpy_engine_reproduces_the_golden_rows(self, case: dict) -> None:
        """The GW rows are pinned bit for bit by the golden values."""
        adjacency = DenseMaxCutInstance(case["n_nodes"], case["seed"]).adjacency
        row = _row(GoemansWilliamsonMixing(random_state=case["seed"], **case["kwargs"]), adjacency)
        for key, value in case["solution"].items():
            assert golden_equal(row[key], value), f"{key}: {row[key]!r} != {value!r}"
        assert golden_equal(row["diagnostics"], case["diagnostics"]), row["diagnostics"]
        assert golden_equal(row["cut_at_budget"], case["cut_at_budget"]), row["cut_at_budget"]
        assert golden_equal(row["cut_1opt_at_budget"], case["cut_1opt_at_budget"]), row["cut_1opt_at_budget"]

    @pytest.mark.parametrize("block_rows", [1, 7, 64])
    def test_the_torch_engine_sweeps_the_same_gauss_seidel_iterates(self, block_rows: int) -> None:
        """The blocked sweep is the row loop regrouped, not a different method."""
        adjacency = DenseMaxCutInstance(40, 3).adjacency
        reference, reference_sweeps = GoemansWilliamsonMixing(random_state=3, max_sweeps=60)._solve_sdp(adjacency)
        solver = GoemansWilliamsonMixing(random_state=3, max_sweeps=60, device=torch.device("cpu"))
        solver.SDP_BLOCK_ROWS = block_rows
        embedding, sweeps = solver._solve_sdp(adjacency)
        assert sweeps == reference_sweeps
        np.testing.assert_allclose(_host(embedding), reference, atol=ABSOLUTE_TOLERANCE)

    @pytest.mark.parametrize("case", GOLDEN_CASES, ids=lambda case: f"N{case['n_nodes']}-s{case['seed']}")
    def test_the_torch_engine_rounds_the_same_hyperplanes(self, case: dict) -> None:
        """Same seed, same draws, same cut: the hyperplanes come from the host stream on both engines."""
        adjacency = DenseMaxCutInstance(case["n_nodes"], case["seed"]).adjacency
        solver = GoemansWilliamsonMixing(random_state=case["seed"], device=torch.device("cpu"), **case["kwargs"])
        solver.SDP_BLOCK_ROWS = 7
        row = _row(solver, adjacency)
        for key, value in case["solution"].items():
            np.testing.assert_allclose(row[key], value, rtol=RELATIVE_TOLERANCE, err_msg=key)
        for key, value in case["diagnostics"].items():
            np.testing.assert_allclose(row["diagnostics"][key], value, rtol=RELATIVE_TOLERANCE, err_msg=key)
        assert row["cut_at_budget"].keys() == case["cut_at_budget"].keys()
        np.testing.assert_allclose(
            list(row["cut_at_budget"].values()), list(case["cut_at_budget"].values()), rtol=RELATIVE_TOLERANCE
        )
        np.testing.assert_allclose(
            list(row["cut_1opt_at_budget"].values()),
            list(case["cut_1opt_at_budget"].values()),
            rtol=RELATIVE_TOLERANCE,
        )

    def test_the_torch_engine_updates_rows_whose_field_is_small_but_not_zero(self) -> None:
        """The vanishing-field guard is ``1e-12`` on both engines, so a weak instance still moves."""
        adjacency = 1e-6 * DenseMaxCutInstance(40, 3).adjacency
        reference, reference_sweeps = GoemansWilliamsonMixing(random_state=3, max_sweeps=20)._solve_sdp(adjacency)
        solver = GoemansWilliamsonMixing(random_state=3, max_sweeps=20, device=torch.device("cpu"))
        solver.SDP_BLOCK_ROWS = 7
        embedding, sweeps = solver._solve_sdp(adjacency)
        assert sweeps == reference_sweeps
        np.testing.assert_allclose(_host(embedding), reference, atol=ABSOLUTE_TOLERANCE)
