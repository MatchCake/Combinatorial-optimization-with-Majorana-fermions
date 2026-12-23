from typing import Optional

import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
import torch  # noqa: E402
from matchcake.devices.sampling_strategies.k_qubits_by_k_qubits_sampling import (  # noqa: E402
    KQubitsByKQubitsSampling,
)
from matchcake.devices.swap_injection.branch_state import (  # noqa: E402
    DEGENERATE_OVERLAP_TOL,
)
from matchcake.operations import Rxx  # noqa: E402

from majorana_optimization.matchcake_patch import (  # noqa: E402
    LongRangeRxx,
    SwapAugmentedFermionicDevicePatch,
)
from majorana_optimization.matchcake_patch import (
    swap_augmented_fermionic_device_patch as device_patch_module,
)  # noqa: E402
from tests.configs import (  # noqa: E402
    ABSOLUTE_TOLERANCE,
    ENERGY_TOLERANCE,
    RELATIVE_TOLERANCE,
    UNIT_NORM_TOLERANCE,
)


def _statevector_expval(ops: list, observable: object, n: int) -> float:
    device = qml.device("default.qubit", wires=n)

    @qml.qnode(device)
    def circuit():
        for op in ops:
            if isinstance(op, LongRangeRxx):
                qml.IsingXX(op.theta, wires=op.wires)
            else:
                qml.apply(op)
        return qml.expval(observable)

    return float(circuit())


def _device_expval(ops: list, observable: object, n: int, **device_kwargs: object) -> tuple:
    device = SwapAugmentedFermionicDevicePatch(wires=n, **device_kwargs)
    device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
    value = float(qml.math.real(device.exact_expval(observable)))
    return value, device


def _statevector_probabilities(ops: list, n: int) -> np.ndarray:
    device = qml.device("default.qubit", wires=n)

    @qml.qnode(device)
    def circuit():
        for op in ops:
            if isinstance(op, LongRangeRxx):
                qml.IsingXX(op.theta, wires=op.wires)
            else:
                qml.apply(op)
        return qml.probs(wires=range(n))

    return np.asarray(circuit())


def _path_cost_mixer_ops(n: int, layers: int, seed: int) -> list:
    rng = np.random.RandomState(seed)
    edges = [(index, index + 1) for index in range(n - 1)]
    weights = {edge: float(rng.rand()) for edge in edges}
    gammas, betas = rng.uniform(0.1, 1.0, layers), rng.uniform(0.1, 1.0, layers)
    ops = []
    for layer in range(layers):
        for edge in edges:
            ops.append(Rxx(np.array([2.0 * gammas[layer] * weights[edge]]), wires=list(edge)))
        for wire in range(n):
            ops.append(qml.RZ(2.0 * betas[layer], wires=wire))
    return ops


def _rotated_qaoa_ops(n: int, edges: list, layers: int, seed: int) -> tuple:
    rng = np.random.RandomState(seed)
    weights = {edge: float(rng.rand()) for edge in edges}
    gammas, betas = rng.uniform(0.1, 1.0, layers), rng.uniform(0.1, 1.0, layers)
    ops = [qml.BasisState(np.zeros(n, dtype=int), wires=range(n))]
    for gamma, beta in zip(gammas, betas):
        for edge_i, edge_j in edges:
            angle = 2 * gamma * weights[(edge_i, edge_j)]
            if abs(edge_i - edge_j) == 1:
                ops.append(Rxx(angle, wires=[edge_i, edge_j]))
            else:
                ops.append(LongRangeRxx(angle, wires=[edge_i, edge_j]))
        for qubit in range(n):
            ops.append(qml.RZ(2 * beta, wires=qubit))
    observable = qml.sum(*[weights[edge] * (qml.X(edge[0]) @ qml.X(edge[1])) for edge in edges])
    return ops, observable


def _uniform_angle_rotated_ops(n: int, edges: list, layers: int, seed: int, theta: float) -> tuple:
    rng = np.random.RandomState(seed)
    weights = {edge: float(rng.rand()) for edge in edges}
    betas = rng.uniform(0.1, 1.0, layers)
    ops = [qml.BasisState(np.zeros(n, dtype=int), wires=range(n))]
    for beta in betas:
        for edge_i, edge_j in edges:
            gate = Rxx if abs(edge_i - edge_j) == 1 else LongRangeRxx
            ops.append(gate(theta, wires=[edge_i, edge_j]))
        for qubit in range(n):
            ops.append(qml.RZ(2 * beta, wires=qubit))
    observable = qml.sum(*[weights[edge] * (qml.X(edge[0]) @ qml.X(edge[1])) for edge in edges])
    return ops, observable


def _pruned_statevector_expval(ops: list, observable: object, n: int) -> float:
    identity, pauli_x = np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex)
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    for op in ops:
        if isinstance(op, qml.BasisState):
            state = np.zeros(2**n, dtype=complex)
            state[int("".join(str(int(bit)) for bit in np.asarray(op.parameters[0])), 2)] = 1.0
        elif isinstance(op, LongRangeRxx):
            theta, wires = float(op.theta), [int(wire) for wire in op.wires]
            if np.cos(theta / 2) ** 2 >= np.sin(theta / 2) ** 2:
                state = np.cos(theta / 2) * state
            else:
                monomial = np.array([[1.0 + 0j]])
                for wire in range(n):
                    monomial = np.kron(monomial, pauli_x if wire in wires else identity)
                state = (-1j * np.sin(theta / 2)) * (monomial @ state)
        else:
            state = np.asarray(qml.matrix(op, wire_order=list(range(n)))) @ state
    matrix = np.asarray(qml.matrix(observable, wire_order=list(range(n))))
    return float((state.conj() @ matrix @ state).real / (state.conj() @ state).real)


def _without_unit_budget_fast_path(monkeypatch: object) -> None:
    monkeypatch.setattr(
        SwapAugmentedFermionicDevicePatch,
        "_apply_long_range_rxx_at_unit_budget",
        lambda *args, **kwargs: False,
    )
    _without_preselection(monkeypatch)


def _without_preselection(monkeypatch: object) -> None:
    monkeypatch.setattr(
        SwapAugmentedFermionicDevicePatch,
        "_preselect_surviving_children",
        lambda *args, **kwargs: None,
    )


def _traced_preselections(monkeypatch: object) -> list:
    calls = []
    original = SwapAugmentedFermionicDevicePatch._preselect_surviving_children

    def traced(self, *args, **kwargs):
        preselection = original(self, *args, **kwargs)
        calls.append(preselection is not None)
        return preselection

    monkeypatch.setattr(SwapAugmentedFermionicDevicePatch, "_preselect_surviving_children", traced)
    return calls


def _traced_unit_budget_calls(monkeypatch: object) -> list:
    calls = []
    original = SwapAugmentedFermionicDevicePatch._apply_long_range_rxx_at_unit_budget

    def traced(self, *args, **kwargs):
        applied = original(self, *args, **kwargs)
        calls.append(applied)
        return applied

    monkeypatch.setattr(SwapAugmentedFermionicDevicePatch, "_apply_long_range_rxx_at_unit_budget", traced)
    return calls


def _without_branching_pair_mask(monkeypatch: object) -> None:
    original = device_patch_module.pair_ratio_matrix

    def unmasked(*args: object, **kwargs: object) -> object:
        kwargs["pair_mask"] = None
        return original(*args, **kwargs)

    monkeypatch.setattr(device_patch_module, "pair_ratio_matrix", unmasked)


def _traced_branching_ratio_grids(monkeypatch: object) -> list:
    grids = []
    original_apply = SwapAugmentedFermionicDevicePatch._apply_long_range_rxx
    original_ratio = device_patch_module.pair_ratio_matrix
    seen = {"mask": None}

    def traced_apply(self, op):
        state = self._branch_state
        seen["mask"] = None if state is None else np.asarray(state.string_pair_mask)
        return original_apply(self, op)

    def traced_ratio(*args: object, **kwargs: object) -> object:
        grid = original_ratio(*args, **kwargs)
        if seen["mask"] is not None and seen["mask"].shape[0] == int(qml.math.shape(grid)[0]):
            grids.append((seen["mask"].copy(), torch.as_tensor(grid).detach().clone()))
        return grid

    monkeypatch.setattr(SwapAugmentedFermionicDevicePatch, "_apply_long_range_rxx", traced_apply)
    monkeypatch.setattr(device_patch_module, "pair_ratio_matrix", traced_ratio)
    return grids


def _per_gate_qaoa_ops(seed: int, parameters: Optional[torch.Tensor] = None) -> tuple:
    rng = np.random.RandomState(seed)
    n, layers = int(rng.randint(5, 7)), int(rng.randint(1, 4))
    path = [(i, i + 1) for i in range(n - 1)]
    chords = [
        (i, j)
        for i in range(n)
        for j in range(i + 2, n)
        if not (i == 0 and j == n - 1) and rng.rand() < float(rng.choice([0.2, 0.5, 1.0]))
    ]
    gates = []
    for _ in range(layers):
        gates += [("rxx" if j == i + 1 else "chord", i, j) for i, j in path + chords]
        gates += [("rz", qubit, None) for qubit in range(n)]
    default = torch.tensor(rng.uniform(0.1, 2.9, len(gates)), dtype=torch.float64)
    angles = default if parameters is None else parameters
    ops = [qml.BasisState(np.zeros(n, dtype=int), wires=range(n))]
    for index, (kind, first, second) in enumerate(gates):
        if kind == "rxx":
            ops.append(Rxx(angles[index], wires=[first, second]))
        elif kind == "chord":
            ops.append(LongRangeRxx(angles[index], wires=[first, second]))
        else:
            ops.append(qml.RZ(angles[index], wires=first))
    observable = qml.sum(*[float(0.3 + 0.1 * j) * (qml.X(i) @ qml.X(j)) for i, j in sorted(path + chords)])
    return n, ops, observable, default


def _grid_magnitudes(grid: torch.Tensor, chi: int) -> np.ndarray:
    """Per-pair magnitude of a cross-weight grid, reduced over any trailing covariance batch axes."""
    return grid.abs().reshape(chi, chi, -1).amax(-1).numpy()


def _branch_fingerprint(device: SwapAugmentedFermionicDevicePatch) -> dict:
    state = device.branch_state
    return {
        "cov": torch.as_tensor(state.cov).detach().clone(),
        "weights": torch.as_tensor(state.weights).detach().clone(),
        "histories": list(state.histories),
        "mask": state.string_pair_mask.copy(),
        "chi": int(state.chi),
        "n_pruned": int(device.n_pruned_),
        "chi_recorded": int(device.chi_recorded_),
        "n_events": len(device._mixed_events),
    }


class TestSwapAugmentedFermionicDevicePatch:
    def test_single_long_range_rxx_matches_statevector(self):
        n = 5
        for wire_i, wire_j in ((0, 2), (0, 4), (1, 3)):
            for theta in (0.4, -1.1):
                ops = [qml.BasisState(np.array([0, 1, 1, 0, 1]), wires=range(n))]
                ops += [Rxx(0.3, wires=[0, 1]), LongRangeRxx(theta, wires=[wire_i, wire_j])]
                observable = qml.sum(qml.X(0) @ qml.X(1), qml.X(wire_i) @ qml.X(wire_j), qml.Z(2))
                exact = _statevector_expval(ops, observable, n)
                value, device = _device_expval(ops, observable, n)
                np.testing.assert_allclose(value, exact, atol=ABSOLUTE_TOLERANCE)
                assert device.branch_state.chi <= 2
                assert device.n_pruned_ == 0

    def test_adjacent_long_range_rxx_agrees_with_matchgate_rxx(self):
        n = 4
        base = [qml.BasisState(np.array([0, 1, 0, 1]), wires=range(n))]
        observable = qml.sum(qml.X(1) @ qml.X(2), qml.Z(0))
        matchgate_value, _ = _device_expval(base + [Rxx(0.8, wires=[1, 2])], observable, n)
        branched_value, device = _device_expval(base + [LongRangeRxx(0.8, wires=[1, 2])], observable, n)
        np.testing.assert_allclose(branched_value, matchgate_value, atol=ABSOLUTE_TOLERANCE)
        assert device.chi_recorded_ <= 2

    def test_layered_circuit_with_distant_edges_matches_statevector(self):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (1, 4)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=2, seed=7)
        exact = _statevector_expval(ops, observable, n)
        value, device = _device_expval(ops, observable, n)
        np.testing.assert_allclose(value, exact, atol=ABSOLUTE_TOLERANCE)
        assert device.branch_state.chi <= 2**2
        assert device.n_pruned_ == 0

    def test_chi_recorded_counts_one_branching_per_long_range_gate(self):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (2, 5)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=1, seed=3)
        value, device = _device_expval(ops, observable, n)
        assert np.isfinite(value)
        assert device.chi_recorded_ <= 2**2

    def test_chi_threshold_caps_rank_and_normalizes_at_measurement(self):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (2, 5), (1, 4)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=1, seed=11)
        exact = _statevector_expval(ops, observable, n)
        unpruned, unpruned_device = _device_expval(ops, observable, n)
        np.testing.assert_allclose(unpruned, exact, atol=ABSOLUTE_TOLERANCE)
        assert unpruned_device.chi_recorded_ > 4

        value, device = _device_expval(ops, observable, n, chi_threshold=4)
        assert device.branch_state.chi <= 4
        assert device.chi_recorded_ <= 4
        assert device.n_pruned_ > 0
        identity = float(qml.math.real(device.exact_expval(qml.Identity(0))))
        np.testing.assert_allclose(identity, 1.0, atol=UNIT_NORM_TOLERANCE)
        assert np.isfinite(value)

    def test_chi_threshold_one_is_the_gaussian_projection(self):
        n = 5
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=1, seed=5)
        value, device = _device_expval(ops, observable, n, chi_threshold=1)
        assert device.branch_state.chi == 1
        assert device.n_pruned_ > 0
        assert np.isfinite(value)

    def test_generous_threshold_keeps_the_run_exact(self):
        n = 5
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=2, seed=9)
        exact = _statevector_expval(ops, observable, n)
        value, device = _device_expval(ops, observable, n, chi_threshold=4096)
        np.testing.assert_allclose(value, exact, atol=ABSOLUTE_TOLERANCE)
        assert device.n_pruned_ == 0

    def test_genuine_swap_circuits_still_work_through_the_patch(self):
        n = 4
        ops = [qml.BasisState(np.array([0, 1, 1, 0]), wires=range(n)), qml.SWAP(wires=[1, 2]), Rxx(0.5, wires=[2, 3])]
        observable = qml.sum(qml.Z(1), qml.X(2) @ qml.X(3))
        exact = _statevector_expval(ops, observable, n)
        value, device = _device_expval(ops, observable, n)
        np.testing.assert_allclose(value, exact, atol=ABSOLUTE_TOLERANCE)
        assert device.chi_recorded_ >= 1

    def test_gradient_flows_through_the_branched_rotation(self):
        n = 4
        theta = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
        ops = [qml.BasisState(np.array([0, 1, 0, 1]), wires=range(n)), LongRangeRxx(theta, wires=[0, 3])]
        observable = qml.sum(qml.Z(0), qml.Z(1))
        device = SwapAugmentedFermionicDevicePatch(wires=n)
        device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
        energy = qml.math.real(device.exact_expval(observable))
        gradient = torch.autograd.grad(energy, theta)[0]
        assert torch.isfinite(gradient)
        assert abs(float(gradient)) > 0.0

    def test_gradient_matches_finite_differences(self):
        n = 4
        step = 1e-6

        def energy_at(theta_value: float) -> float:
            ops = [
                qml.BasisState(np.array([0, 1, 0, 1]), wires=range(n)),
                LongRangeRxx(torch.tensor(theta_value, dtype=torch.float64), wires=[0, 2]),
            ]
            observable = qml.sum(qml.Z(0), qml.Z(3))
            value, _ = _device_expval(ops, observable, n)
            return value

        theta = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
        ops = [qml.BasisState(np.array([0, 1, 0, 1]), wires=range(n)), LongRangeRxx(theta, wires=[0, 2])]
        observable = qml.sum(qml.Z(0), qml.Z(3))
        device = SwapAugmentedFermionicDevicePatch(wires=n)
        device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
        energy = qml.math.real(device.exact_expval(observable))
        gradient = float(torch.autograd.grad(energy, theta)[0])
        finite_difference = (energy_at(0.4 + step) - energy_at(0.4 - step)) / (2 * step)
        np.testing.assert_allclose(gradient, finite_difference, atol=ENERGY_TOLERANCE)

    def test_covariance_matrix_refuses_a_branched_state(self):
        n = 4
        ops = [qml.BasisState(np.array([0, 1, 0, 1]), wires=range(n)), LongRangeRxx(0.5, wires=[0, 3])]
        _, device = _device_expval(ops, qml.Z(0), n)
        with pytest.raises(ValueError, match="branching events"):
            _ = device.covariance_matrix
        assert KQubitsByKQubitsSampling._device_covariance(device) is None

    def test_covariance_matrix_refuses_after_an_end_of_stream_prune(self):
        n = 10
        ops = _path_cost_mixer_ops(n, layers=4, seed=0)
        device = SwapAugmentedFermionicDevicePatch(wires=n, shots=512, chi_threshold=512)
        device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
        assert device.branch_state.chi == 1 and not device._mixed_events and not device._cz_events
        assert device._sptm_prefix is not None, "the end-of-stream prune must have flushed the accumulator"
        with pytest.raises(ValueError, match="flushed"):
            _ = device.covariance_matrix
        assert KQubitsByKQubitsSampling._device_covariance(device) is None

    def test_covariance_matrix_guard_raises_value_error_specifically(self):
        branched_ops = [
            qml.BasisState(np.array([0, 1, 0, 1]), wires=range(4)),
            LongRangeRxx(0.5, wires=[0, 3]),
        ]
        _, branched_device = _device_expval(branched_ops, qml.Z(0), 4)
        flushed_device = SwapAugmentedFermionicDevicePatch(wires=10, shots=512, chi_threshold=512)
        flushed_ops = _path_cost_mixer_ops(10, layers=4, seed=0)
        flushed_device.execute_generator(iter(flushed_ops), reset=True, apply=True, n_ops=len(flushed_ops) + 4)
        assert flushed_device.branch_state.chi == 1

        for device in (branched_device, flushed_device):
            with pytest.raises(ValueError) as excinfo:
                _ = device.covariance_matrix
            assert type(excinfo.value) is ValueError, "the sampler's fallback is keyed on this exact type"
            assert KQubitsByKQubitsSampling._device_covariance(device) is None

    def test_reset_clears_the_patch_counters(self):
        n = 4
        ops = [qml.BasisState(np.array([0, 1, 0, 1]), wires=range(n)), LongRangeRxx(0.5, wires=[0, 3])]
        observable = qml.Z(0)
        _, device = _device_expval(ops, observable, n, chi_threshold=1)
        assert device.chi_recorded_ >= 1 and device.n_pruned_ >= 0
        device.reset()
        assert device.chi_recorded_ == 1
        assert device.n_pruned_ == 0

    @pytest.mark.parametrize("prune_criterion", ["diagonal", "row"])
    @pytest.mark.parametrize("prune_tol", [0.0, 1e-12, 0.5])
    @pytest.mark.parametrize("layers", [1, 3])
    def test_unit_budget_shortcut_reproduces_the_general_path_exactly(self, prune_criterion, prune_tol, layers):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (2, 5), (1, 4)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=layers, seed=13)
        kwargs = dict(chi_threshold=1, prune_criterion=prune_criterion, prune_tol=prune_tol)

        with pytest.MonkeyPatch.context() as monkeypatch:
            calls = _traced_unit_budget_calls(monkeypatch)
            fast_value, fast_device = _device_expval(ops, observable, n, **kwargs)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_unit_budget_fast_path(monkeypatch)
            general_value, general_device = _device_expval(ops, observable, n, **kwargs)

        expected_to_fire = prune_criterion == "diagonal" or prune_tol == 0.0
        assert calls, "no LongRangeRxx event reached the shortcut"
        assert all(call is expected_to_fire for call in calls), f"{calls[:8]} (expected {expected_to_fire})"

        fast, general = _branch_fingerprint(fast_device), _branch_fingerprint(general_device)
        if prune_tol < 0.5:
            assert general["n_pruned"] > 0, "the budget must actually bite, or the comparison is vacuous"
        np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["cov"].numpy(), general["cov"].numpy(), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["weights"].numpy(), general["weights"].numpy(), atol=0.0, rtol=0.0)
        assert fast["histories"] == general["histories"]
        assert np.array_equal(fast["mask"], general["mask"])
        for key in ("chi", "n_pruned", "chi_recorded", "n_events"):
            assert fast[key] == general[key], key

    @pytest.mark.parametrize("prune_criterion", ["diagonal", "row"])
    @pytest.mark.parametrize(
        "theta",
        [
            0.0,
            0.4,
            np.pi / 2 - 1e-12,
            np.pi / 2,
            np.pi / 2 + 1e-12,
            2.9,
            np.pi,
            4.5,
            -np.pi / 2,
            -2.5,
        ],
    )
    def test_unit_budget_shortcut_holds_across_the_decision_boundary(self, prune_criterion, theta):
        n = 5
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (1, 4), (0, 4)]
        ops, observable = _uniform_angle_rotated_ops(n, edges, layers=2, seed=7, theta=theta)
        kwargs = dict(chi_threshold=1, prune_criterion=prune_criterion, prune_tol=0.0)

        fast_value, fast_device = _device_expval(ops, observable, n, **kwargs)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_unit_budget_fast_path(monkeypatch)
            general_value, general_device = _device_expval(ops, observable, n, **kwargs)

        fast, general = _branch_fingerprint(fast_device), _branch_fingerprint(general_device)
        np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["cov"].numpy(), general["cov"].numpy(), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["weights"].numpy(), general["weights"].numpy(), atol=0.0, rtol=0.0)
        assert fast["histories"] == general["histories"]
        assert fast["n_pruned"] == general["n_pruned"]
        assert fast["chi_recorded"] == general["chi_recorded"]
        np.testing.assert_allclose(fast_value, _pruned_statevector_expval(ops, observable, n), atol=ABSOLUTE_TOLERANCE)

    def test_unit_budget_shortcut_is_exact_where_one_branch_vanishes(self):
        n = 6
        rng = np.random.RandomState(4)
        observable = qml.sum(qml.X(0) @ qml.X(3), qml.Z(2), 0.7 * (qml.X(1) @ qml.X(5)))
        for theta in (0.0, np.pi, -np.pi):
            for span in ((0, 3), (1, 5), (0, 5)):
                ops = [qml.BasisState(np.array([0, 1, 0, 1, 1, 0]), wires=range(n))]
                ops += [Rxx(float(rng.uniform(0.2, 1.2)), wires=[i, i + 1]) for i in range(n - 1)]
                ops.append(LongRangeRxx(theta, wires=list(span)))
                ops += [qml.RZ(float(rng.uniform(0.2, 1.2)), wires=wire) for wire in range(n)]
                value, device = _device_expval(ops, observable, n, chi_threshold=1)
                np.testing.assert_allclose(value, _statevector_expval(ops, observable, n), atol=ABSOLUTE_TOLERANCE)
                assert device.branch_state.chi == 1

    def test_unit_budget_shortcut_leaves_the_gradient_identical(self):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (2, 5), (1, 4)]

        def energy_and_gradient() -> tuple:
            gammas = torch.tensor([0.5, 2.6], dtype=torch.float64, requires_grad=True)
            ops = [qml.BasisState(np.zeros(n, dtype=int), wires=range(n))]
            for layer in range(2):
                for edge_i, edge_j in edges:
                    angle = gammas[layer] * (0.3 + 0.1 * edge_j)
                    if abs(edge_i - edge_j) == 1:
                        ops.append(Rxx(angle.reshape(1), wires=[edge_i, edge_j]))
                    else:
                        ops.append(LongRangeRxx(angle, wires=[edge_i, edge_j]))
                ops += [qml.RZ(0.7 + 0.1 * layer, wires=qubit) for qubit in range(n)]
            observable = qml.sum(*[(0.3 + 0.1 * edge[1]) * (qml.X(edge[0]) @ qml.X(edge[1])) for edge in edges])
            device = SwapAugmentedFermionicDevicePatch(wires=n, chi_threshold=1, prune_tol=0.0)
            device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
            energy = qml.math.real(device.exact_expval(observable))
            return float(energy), torch.autograd.grad(energy, gammas)[0]

        fast_energy, fast_gradient = energy_and_gradient()
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_unit_budget_fast_path(monkeypatch)
            general_energy, general_gradient = energy_and_gradient()

        assert torch.all(torch.isfinite(fast_gradient)) and float(torch.abs(fast_gradient).max()) > 0.0
        np.testing.assert_allclose(fast_energy, general_energy, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast_gradient.numpy(), general_gradient.numpy(), atol=0.0, rtol=0.0)

    def test_unit_budget_shortcut_declines_outside_its_guard(self):
        n = 5
        ops = [qml.BasisState(np.zeros(n, dtype=int), wires=range(n)), LongRangeRxx(0.7, wires=[0, 3])]
        calls = []
        original = SwapAugmentedFermionicDevicePatch._apply_long_range_rxx_at_unit_budget

        def traced(self, *args, **kwargs):
            applied = original(self, *args, **kwargs)
            calls.append(applied)
            return applied

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(SwapAugmentedFermionicDevicePatch, "_apply_long_range_rxx_at_unit_budget", traced)
            for kwargs, expected in (
                ({"chi_threshold": 1, "prune_tol": 0.0}, True),
                ({"chi_threshold": 1, "prune_criterion": "row", "prune_tol": 0.0}, True),
                ({"chi_threshold": 1, "prune_criterion": "row", "prune_tol": 1e-12}, False),
                ({"chi_threshold": 2}, False),
                ({"chi_threshold": 4096}, False),
                ({}, False),
            ):
                calls.clear()
                _device_expval(ops, qml.Z(0), n, **kwargs)
                assert calls == [expected], kwargs

    def test_unit_budget_shortcut_handles_batched_covariances(self):
        n = 5
        ops = [
            qml.BasisState(np.array([0, 1, 0, 1, 1]), wires=range(n)),
            Rxx(np.array([0.3, 0.9, 2.7]), wires=[0, 1]),
            LongRangeRxx(0.8, wires=[0, 3]),
            Rxx(np.array([0.4, 1.2, 0.2]), wires=[2, 3]),
            LongRangeRxx(2.6, wires=[1, 4]),
        ]
        observable = qml.sum(qml.X(0) @ qml.X(3), qml.Z(1))

        def batched_expval(**kwargs: object) -> tuple:
            device = SwapAugmentedFermionicDevicePatch(wires=n, **kwargs)
            device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
            value = np.asarray(qml.math.toarray(qml.math.real(device.exact_expval(observable))))
            return value, _branch_fingerprint(device)

        fast_value, fast = batched_expval(chi_threshold=1, prune_tol=0.0)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_unit_budget_fast_path(monkeypatch)
            general_value, general = batched_expval(chi_threshold=1, prune_tol=0.0)

        assert fast_value.shape == (3,) and fast["weights"].shape == (1, 1, 3)
        np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["cov"].numpy(), general["cov"].numpy(), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["weights"].numpy(), general["weights"].numpy(), atol=0.0, rtol=0.0)
        assert fast["histories"] == general["histories"]
        assert fast["n_pruned"] == general["n_pruned"] > 0

    def test_unit_budget_shortcut_declines_a_prune_tol_that_empties_the_state(self):
        n = 5
        ops = [qml.BasisState(np.zeros(n, dtype=int), wires=range(n)), LongRangeRxx(0.7, wires=[0, 3])]
        with pytest.MonkeyPatch.context() as monkeypatch:
            calls = _traced_unit_budget_calls(monkeypatch)
            with pytest.raises(IndexError):
                _device_expval(ops, qml.Z(0), n, chi_threshold=1, prune_tol=2.0)
        assert calls == [False], "the shortcut must decline rather than invent a survivor"

        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_unit_budget_fast_path(monkeypatch)
            with pytest.raises(IndexError):
                _device_expval(ops, qml.Z(0), n, chi_threshold=1, prune_tol=2.0)

        for prune_tol in (0.5, 1.0):
            fast_value, fast_device = _device_expval(ops, qml.Z(0), n, chi_threshold=1, prune_tol=prune_tol)
            with pytest.MonkeyPatch.context() as monkeypatch:
                _without_unit_budget_fast_path(monkeypatch)
                general_value, general_device = _device_expval(ops, qml.Z(0), n, chi_threshold=1, prune_tol=prune_tol)
            np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
            assert fast_device.n_pruned_ == general_device.n_pruned_ == 0
            assert fast_device.branch_state.chi == 1

    def test_unit_budget_shortcut_declines_a_batched_angle(self):
        n = 5
        ops = [
            qml.BasisState(np.array([0, 1, 0, 1, 1]), wires=range(n)),
            Rxx(0.4, wires=[0, 1]),
            LongRangeRxx(torch.tensor([0.8, 2.6, 1.4], dtype=torch.float64), wires=[0, 3]),
        ]
        observable = qml.sum(qml.X(0) @ qml.X(3), qml.Z(1))
        with pytest.MonkeyPatch.context() as monkeypatch:
            calls = _traced_unit_budget_calls(monkeypatch)
            fast_value, fast_device = _device_expval(ops, observable, n, chi_threshold=1, prune_tol=0.0)
        assert calls == [False]
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_unit_budget_fast_path(monkeypatch)
            general_value, general_device = _device_expval(ops, observable, n, chi_threshold=1, prune_tol=0.0)
        fast, general = _branch_fingerprint(fast_device), _branch_fingerprint(general_device)
        np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["weights"].numpy(), general["weights"].numpy(), atol=0.0, rtol=0.0)
        assert fast["histories"] == general["histories"]

    def test_unit_budget_shortcut_keeps_the_row_criterion_consistent_at_a_nonzero_tolerance(self):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (2, 5)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=2, seed=21)
        kwargs = dict(chi_threshold=1, prune_criterion="row", prune_tol=1e-12)
        with pytest.MonkeyPatch.context() as monkeypatch:
            calls = _traced_unit_budget_calls(monkeypatch)
            value, device = _device_expval(ops, observable, n, **kwargs)
        assert calls and not any(calls), "the shortcut must decline here; otherwise this compares general to general"
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_unit_budget_fast_path(monkeypatch)
            general_value, general_device = _device_expval(ops, observable, n, **kwargs)
        np.testing.assert_allclose(value, general_value, atol=0.0, rtol=0.0)
        assert device.n_pruned_ == general_device.n_pruned_

    def test_deep_pruned_circuit_never_empties_the_branch_state(self):
        n = 6
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=24, seed=7)
        value, device = _device_expval(ops, observable, n, chi_threshold=4, r_dtype=torch.float64)
        assert device.n_pruned_ > 0
        assert device.chi_recorded_ >= 1
        assert np.isfinite(value)

    def test_branching_grid_drops_exactly_the_masked_pairs(self):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (1, 5), (2, 5)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=3, seed=11)
        kwargs = dict(chi_threshold=8, prune_tol=0.0)

        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_preselection(monkeypatch)
            masked_grids = _traced_branching_ratio_grids(monkeypatch)
            _device_expval(ops, observable, n, **kwargs)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_preselection(monkeypatch)
            _without_branching_pair_mask(monkeypatch)
            unmasked_grids = _traced_branching_ratio_grids(monkeypatch)
            _device_expval(ops, observable, n, **kwargs)

        assert masked_grids, "no LongRangeRxx event reached the cross-weight grid"
        assert len(masked_grids) == len(unmasked_grids)
        assert any(mask.any() for mask, _ in masked_grids), "no pair was ever masked: the test is vacuous"
        for (mask, masked_grid), (unmasked_mask, unmasked_grid) in zip(masked_grids, unmasked_grids):
            assert np.array_equal(mask, unmasked_mask)
            chi = mask.shape[0]
            masked_values = _grid_magnitudes(masked_grid, chi)
            np.testing.assert_array_equal(masked_values[mask], 0.0)
            np.testing.assert_allclose(
                masked_grid.reshape(chi, chi, -1)[~mask].numpy(),
                unmasked_grid.reshape(chi, chi, -1)[~mask].numpy(),
                atol=0.0,
                rtol=0.0,
            )

    def test_branching_grid_is_bounded_by_the_degeneracy_tolerance(self):
        n = 6
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=4, seed=5)
        kwargs = dict(chi_threshold=8, prune_tol=0.0)
        bound = 1.0 / np.sqrt(DEGENERATE_OVERLAP_TOL)

        with pytest.MonkeyPatch.context() as monkeypatch:
            masked_grids = _traced_branching_ratio_grids(monkeypatch)
            _device_expval(ops, observable, n, **kwargs)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_branching_pair_mask(monkeypatch)
            unmasked_grids = _traced_branching_ratio_grids(monkeypatch)
            _device_expval(ops, observable, n, **kwargs)

        largest = max(float(_grid_magnitudes(grid, mask.shape[0]).max()) for mask, grid in masked_grids)
        assert largest <= bound, f"masked branching grid reached {largest:.3e}, above the {bound:.3e} bound"
        unmasked_largest = max(float(_grid_magnitudes(grid, mask.shape[0]).max()) for mask, grid in unmasked_grids)
        assert unmasked_largest > bound, f"the unmasked grid only reached {unmasked_largest:.3e}"

    def test_masked_branching_leaves_every_observable_identical(self):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 2), (1, 4), (0, 5)]
        for chi_threshold, layers in ((4, 3), (128, 2)):
            ops, observable = _rotated_qaoa_ops(n, edges, layers=layers, seed=17)
            value, device = _device_expval(ops, observable, n, chi_threshold=chi_threshold, prune_tol=0.0)
            with pytest.MonkeyPatch.context() as monkeypatch:
                _without_branching_pair_mask(monkeypatch)
                unmasked_value, unmasked_device = _device_expval(
                    ops, observable, n, chi_threshold=chi_threshold, prune_tol=0.0
                )

            fixed, pre_fix = _branch_fingerprint(device), _branch_fingerprint(unmasked_device)
            np.testing.assert_allclose(value, unmasked_value, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(fixed["cov"].numpy(), pre_fix["cov"].numpy(), atol=0.0, rtol=0.0)
            assert fixed["histories"] == pre_fix["histories"]
            assert np.array_equal(fixed["mask"], pre_fix["mask"])
            for key in ("chi", "n_pruned", "chi_recorded", "n_events"):
                assert fixed[key] == pre_fix[key], key
            healthy = ~fixed["mask"]
            np.testing.assert_allclose(
                fixed["weights"].numpy()[healthy], pre_fix["weights"].numpy()[healthy], atol=0.0, rtol=0.0
            )
            if chi_threshold >= 128:
                assert device.n_pruned_ == 0
                np.testing.assert_allclose(value, _statevector_expval(ops, observable, n), atol=ENERGY_TOLERANCE)

    def test_masked_branching_leaves_the_gradient_identical(self):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (1, 5)]
        observable = qml.sum(*[qml.X(edge[0]) @ qml.X(edge[1]) for edge in edges])

        def gradient_at(theta_value: float) -> tuple:
            theta = torch.tensor(theta_value, dtype=torch.float64, requires_grad=True)
            ops = [qml.BasisState(np.zeros(n, dtype=int), wires=range(n))]
            for layer in range(3):
                for edge_i, edge_j in edges:
                    angle = (0.7 + 0.3 * layer) * theta
                    gate = Rxx if abs(edge_i - edge_j) == 1 else LongRangeRxx
                    ops.append(gate(angle, wires=[edge_i, edge_j]))
                for qubit in range(n):
                    ops.append(qml.RZ(0.4 + 0.2 * layer, wires=qubit))
            device = SwapAugmentedFermionicDevicePatch(wires=n, chi_threshold=8, prune_tol=0.0)
            device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
            energy = qml.math.real(device.exact_expval(observable))
            return float(energy), float(torch.autograd.grad(energy, theta)[0])

        energy, gradient = gradient_at(0.55)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_branching_pair_mask(monkeypatch)
            unmasked_energy, unmasked_gradient = gradient_at(0.55)
        assert np.isfinite(gradient) and abs(gradient) > 0.0
        np.testing.assert_allclose(energy, unmasked_energy, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(gradient, unmasked_gradient, atol=0.0, rtol=1e-13)

    @pytest.mark.parametrize("prune_criterion", ["diagonal", "row"])
    @pytest.mark.parametrize("prune_tol", [0.0, 1e-12, 0.5])
    @pytest.mark.parametrize("chi_threshold", [2, 3, 5, 8])
    def test_preselection_reproduces_the_general_path_exactly(self, prune_criterion, prune_tol, chi_threshold):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (2, 5), (1, 4), (0, 5)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=2, seed=29)
        kwargs = dict(chi_threshold=chi_threshold, prune_criterion=prune_criterion, prune_tol=prune_tol)

        with pytest.MonkeyPatch.context() as monkeypatch:
            calls = _traced_preselections(monkeypatch)
            fast_value, fast_device = _device_expval(ops, observable, n, **kwargs)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_preselection(monkeypatch)
            general_value, general_device = _device_expval(ops, observable, n, **kwargs)

        allowed = prune_criterion == "diagonal" or prune_tol == 0.0
        assert calls, "no LongRangeRxx event reached the general path"
        fast, general = _branch_fingerprint(fast_device), _branch_fingerprint(general_device)
        if prune_tol < 0.5:
            assert general["n_pruned"] > 0, "the budget must actually bite, or the comparison is vacuous"
        assert any(calls) is (allowed and general["n_pruned"] > 0), f"{calls}, n_pruned = {general['n_pruned']}"
        np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["cov"].numpy(), general["cov"].numpy(), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["weights"].numpy(), general["weights"].numpy(), atol=0.0, rtol=0.0)
        assert fast["histories"] == general["histories"]
        assert np.array_equal(fast["mask"], general["mask"])
        for key in ("chi", "n_pruned", "chi_recorded", "n_events"):
            assert fast[key] == general[key], key

    def test_preselection_evaluates_only_the_cross_pairs_it_reads(self):
        n = 6
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        ops, observable = _rotated_qaoa_ops(n, edges, layers=2, seed=31)
        kwargs = dict(chi_threshold=8, prune_tol=0.0)

        with pytest.MonkeyPatch.context() as monkeypatch:
            preselected_grids = _traced_branching_ratio_grids(monkeypatch)
            _device_expval(ops, observable, n, **kwargs)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_preselection(monkeypatch)
            general_grids = _traced_branching_ratio_grids(monkeypatch)
            _device_expval(ops, observable, n, **kwargs)

        assert preselected_grids and len(preselected_grids) == len(general_grids)
        n_preselected, n_general = 0, 0
        for (mask, preselected_grid), (general_mask, general_grid) in zip(preselected_grids, general_grids):
            assert np.array_equal(mask, general_mask)
            chi = mask.shape[0]
            evaluated = _grid_magnitudes(preselected_grid, chi) > 0.0
            n_preselected += int(evaluated.sum())
            n_general += int((_grid_magnitudes(general_grid, chi) > 0.0).sum())
            np.testing.assert_allclose(
                preselected_grid.reshape(chi, chi, -1)[evaluated].numpy(),
                general_grid.reshape(chi, chi, -1)[evaluated].numpy(),
                atol=0.0,
                rtol=0.0,
            )
        assert n_preselected < n_general, f"{n_preselected} evaluated entries against {n_general}"

    def test_preselection_leaves_the_gradient_equal_to_round_off(self):
        seed = 300014

        def energy_and_gradient(chi_threshold: int, prune_tol: float) -> tuple:
            n, _, _, default = _per_gate_qaoa_ops(seed)
            parameters = default.clone().requires_grad_(True)
            _, ops, observable, _ = _per_gate_qaoa_ops(seed, parameters)
            device = SwapAugmentedFermionicDevicePatch(wires=n, chi_threshold=chi_threshold, prune_tol=prune_tol)
            device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
            energy = qml.math.real(device.exact_expval(observable))
            return float(energy), torch.autograd.grad(energy, parameters)[0], device.n_pruned_

        with pytest.MonkeyPatch.context() as monkeypatch:
            calls = _traced_preselections(monkeypatch)
            fast_energy, fast_gradient, n_pruned = energy_and_gradient(3, 1e-12)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_preselection(monkeypatch)
            general_energy, general_gradient, _ = energy_and_gradient(3, 1e-12)

        assert any(calls) and n_pruned > 0
        assert torch.all(torch.isfinite(fast_gradient)) and float(torch.abs(fast_gradient).max()) > 0.0
        np.testing.assert_allclose(fast_energy, general_energy, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(
            fast_gradient.numpy(), general_gradient.numpy(), rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )

    def test_preselection_declines_outside_its_guard(self):
        n = 5
        ops = [
            qml.BasisState(np.array([0, 1, 0, 1, 1]), wires=range(n)),
            Rxx(0.4, wires=[1, 2]),
            LongRangeRxx(0.7, wires=[0, 3]),
            LongRangeRxx(1.9, wires=[1, 4]),
            Rxx(0.6, wires=[2, 3]),
            LongRangeRxx(0.9, wires=[0, 2]),
        ]
        for kwargs, expected in (
            ({"chi_threshold": 2, "prune_tol": 0.0}, [False, True, True]),
            ({"chi_threshold": 2, "prune_criterion": "row", "prune_tol": 0.0}, [False, True, True]),
            ({"chi_threshold": 2, "prune_criterion": "row", "prune_tol": 1e-12}, [False, False, False]),
            ({"chi_threshold": 4096}, [False, False, False]),
            ({}, [False, False, False]),
        ):
            with pytest.MonkeyPatch.context() as monkeypatch:
                calls = _traced_preselections(monkeypatch)
                _device_expval(ops, qml.Z(0), n, **kwargs)
            assert calls == expected, kwargs
        for kwargs in ({"chi_threshold": 2, "prune_tol": 2.0}, {"chi_threshold": 0, "prune_tol": 0.0}):
            with pytest.MonkeyPatch.context() as monkeypatch:
                calls = _traced_preselections(monkeypatch)
                with pytest.raises(IndexError):
                    _device_expval(ops, qml.Z(0), n, **kwargs)
            assert not any(calls), kwargs
            with pytest.MonkeyPatch.context() as monkeypatch:
                _without_preselection(monkeypatch)
                with pytest.raises(IndexError):
                    _device_expval(ops, qml.Z(0), n, **kwargs)

    def test_preselection_handles_batched_covariances(self):
        n = 5
        ops = [
            qml.BasisState(np.array([0, 1, 0, 1, 1]), wires=range(n)),
            Rxx(np.array([0.3, 0.9, 2.7]), wires=[0, 1]),
            LongRangeRxx(0.8, wires=[0, 3]),
            Rxx(np.array([0.4, 1.2, 0.2]), wires=[2, 3]),
            LongRangeRxx(2.6, wires=[1, 4]),
            LongRangeRxx(1.3, wires=[0, 2]),
        ]
        observable = qml.sum(qml.X(0) @ qml.X(3), qml.Z(1))

        def batched_expval() -> tuple:
            device = SwapAugmentedFermionicDevicePatch(wires=n, chi_threshold=2, prune_tol=0.0)
            device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
            value = np.asarray(qml.math.toarray(qml.math.real(device.exact_expval(observable))))
            return value, _branch_fingerprint(device)

        with pytest.MonkeyPatch.context() as monkeypatch:
            calls = _traced_preselections(monkeypatch)
            fast_value, fast = batched_expval()
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_preselection(monkeypatch)
            general_value, general = batched_expval()

        assert any(calls)
        assert fast_value.shape == (3,) and fast["weights"].shape == (2, 2, 3)
        np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["cov"].numpy(), general["cov"].numpy(), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["weights"].numpy(), general["weights"].numpy(), atol=0.0, rtol=0.0)
        assert fast["histories"] == general["histories"]
        assert fast["n_pruned"] == general["n_pruned"] > 0

    def test_surviving_cross_pairs_marks_both_orientations(self):
        chi = 4
        needed = SwapAugmentedFermionicDevicePatch._surviving_cross_pairs([0, 1, chi + 2, chi + 0], chi)
        expected = np.zeros((chi, chi), dtype=bool)
        for unchanged in (0, 1):
            for flipped in (2, 0):
                expected[unchanged, flipped] = expected[flipped, unchanged] = True
        assert np.array_equal(needed, expected)
        assert needed[0, 0]
        assert not SwapAugmentedFermionicDevicePatch._surviving_cross_pairs([0, 1, 2], chi).any()
        assert not SwapAugmentedFermionicDevicePatch._surviving_cross_pairs([chi, chi + 3], chi).any()

    @pytest.mark.parametrize("seed", [300006, 300014, 700003])
    def test_preselection_reproduces_the_general_path_on_healthy_off_diagonal_pairs(self, seed):
        n, ops, observable, _ = _per_gate_qaoa_ops(seed)
        kwargs = dict(chi_threshold=4, prune_tol=0.0)
        with pytest.MonkeyPatch.context() as monkeypatch:
            grids = _traced_branching_ratio_grids(monkeypatch)
            calls = _traced_preselections(monkeypatch)
            fast_value, fast_device = _device_expval(ops, observable, n, **kwargs)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_preselection(monkeypatch)
            general_value, general_device = _device_expval(ops, observable, n, **kwargs)

        off_diagonal = 0
        for _, grid in grids:
            chi = int(qml.math.shape(grid)[0])
            evaluated = _grid_magnitudes(grid, chi) > 0.0
            off_diagonal += int((evaluated & ~np.eye(chi, dtype=bool)).sum())
        assert any(calls) and off_diagonal > 0, "no healthy off-diagonal pair was read: the test is vacuous"
        fast, general = _branch_fingerprint(fast_device), _branch_fingerprint(general_device)
        np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["weights"].numpy(), general["weights"].numpy(), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(fast["cov"].numpy(), general["cov"].numpy(), atol=0.0, rtol=0.0)
        assert fast["histories"] == general["histories"]
        assert fast["n_pruned"] == general["n_pruned"] > 0

    def test_preselection_counts_only_the_budget_prunes_when_the_cutoff_also_acts(self):
        n = 6
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (2, 5), (1, 4), (0, 2), (1, 5)]
        rng = np.random.RandomState(41)
        ops = [qml.BasisState(np.zeros(n, dtype=int), wires=range(n))]
        for _ in range(2):
            for edge_i, edge_j in edges:
                if abs(edge_i - edge_j) == 1:
                    ops.append(Rxx(float(rng.uniform(0.2, 1.2)), wires=[edge_i, edge_j]))
                else:
                    angle = float(rng.choice([0.2, 1.3])) * float(rng.choice([-1.0, 1.0]))
                    ops.append(LongRangeRxx(angle, wires=[edge_i, edge_j]))
            ops += [qml.RZ(float(rng.uniform(0.2, 1.2)), wires=qubit) for qubit in range(n)]
        observable = qml.sum(*[qml.X(edge[0]) @ qml.X(edge[1]) for edge in edges])
        kwargs = dict(chi_threshold=4, prune_tol=1e-2)
        mixed_events = []
        original = SwapAugmentedFermionicDevicePatch._preselect_surviving_children

        def traced(self, state, alpha, beta):
            preselection = original(self, state, alpha, beta)
            if preselection is not None and len(preselection[0]) + preselection[1] < 2 * state.chi:
                mixed_events.append(preselection[1])
            return preselection

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(SwapAugmentedFermionicDevicePatch, "_preselect_surviving_children", traced)
            fast_value, fast_device = _device_expval(ops, observable, n, **kwargs)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_preselection(monkeypatch)
            general_value, general_device = _device_expval(ops, observable, n, **kwargs)

        assert mixed_events, "no event had both the cutoff and the budget act: the test is vacuous"
        assert fast_device.n_pruned_ == general_device.n_pruned_ > 0
        np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
        assert _branch_fingerprint(fast_device)["histories"] == _branch_fingerprint(general_device)["histories"]

    def test_preselection_refreshes_the_cached_norm_between_events(self):
        n = 5
        first = [
            qml.BasisState(np.array([0, 1, 0, 1, 1]), wires=range(n)),
            Rxx(0.4, wires=[1, 2]),
            LongRangeRxx(0.7, wires=[0, 3]),
            LongRangeRxx(1.9, wires=[1, 4]),
        ]
        second = [LongRangeRxx(0.9, wires=[0, 2]), Rxx(0.5, wires=[2, 3]), LongRangeRxx(1.3, wires=[0, 4])]
        observable = qml.X(0) @ qml.X(2)

        def norms_and_values() -> tuple:
            device = SwapAugmentedFermionicDevicePatch(wires=n, chi_threshold=2, prune_tol=0.0)
            device.execute_generator(iter(first), reset=True, apply=True, n_ops=len(first) + 4)
            before = (float(qml.math.real(device.state_norm)), float(qml.math.real(device.exact_expval(observable))))
            device.apply_generator(iter(second))
            after = (float(qml.math.real(device.state_norm)), float(qml.math.real(device.exact_expval(observable))))
            return before, after

        with pytest.MonkeyPatch.context() as monkeypatch:
            calls = _traced_preselections(monkeypatch)
            fast = norms_and_values()
        with pytest.MonkeyPatch.context() as monkeypatch:
            _without_preselection(monkeypatch)
            general = norms_and_values()
        assert sum(calls) >= 2
        assert fast[0][0] != fast[1][0], "the norm must change across the second block, or the test is vacuous"
        np.testing.assert_allclose(np.array(fast), np.array(general), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("chi_threshold", [1, 3])
    def test_shortcuts_break_float32_near_ties_like_the_general_path(self, chi_threshold):
        n = 5
        kwargs = dict(chi_threshold=chi_threshold, prune_tol=0.0, r_dtype=torch.float32, c_dtype=torch.complex64)
        observable = qml.sum(qml.X(0) @ qml.X(2), qml.X(1) @ qml.X(4), qml.Z(1))
        spans = [(0, 2), (1, 3), (0, 3), (1, 4), (0, 4)]
        for epsilon in (-1e-7, -3e-8, 1e-9, 1e-8, 3e-8):
            theta = float(np.pi / 2 + epsilon)
            ops = [qml.BasisState(np.zeros(n, dtype=int), wires=range(n))]
            ops += [LongRangeRxx(theta, wires=list(span)) for span in spans]
            fast_value, fast_device = _device_expval(ops, observable, n, **kwargs)
            with pytest.MonkeyPatch.context() as monkeypatch:
                _without_unit_budget_fast_path(monkeypatch)
                general_value, general_device = _device_expval(ops, observable, n, **kwargs)
            fast, general = _branch_fingerprint(fast_device), _branch_fingerprint(general_device)
            assert fast["histories"] == general["histories"], epsilon
            np.testing.assert_allclose(fast_value, general_value, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(fast["weights"].numpy(), general["weights"].numpy(), atol=0.0, rtol=0.0)
