from typing import List

import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
import torch  # noqa: E402
from matchcake.operations import SptmCompZX  # noqa: E402

from majorana_optimization.graphs import DenseGraphInstance
from majorana_optimization.matchcake_patch import LongRangeRxx  # noqa: E402
from majorana_optimization.models.gamma_qaoa import GammaQaoa  # noqa: E402
from majorana_optimization.models.gamma_qaoa_fswap import (  # noqa: E402
    GammaQaoaFswap,
)
from majorana_optimization.qaoa_models.utils import boundary_transport  # noqa: E402
from majorana_optimization.qaoa_models.utils.boundary_transport import (  # noqa: E402
    fswap_transport_ops,
)
from tests.configs import (  # noqa: E402
    ABSOLUTE_TOLERANCE,
    ENERGY_TOLERANCE,
    FINITE_DIFFERENCE_TOLERANCE,
)
from tests.graph_helpers import CycleGraphInstance, NewmanWattsGraphInstance
from tests.test_models.test_gamma_qaoa import _statevector_energy  # noqa: E402

MAX_TEST_CHI = 16


def _prepared(model_class: type, adjacency: np.ndarray, n_layers: int, seed: int, **kwargs: object):
    torch.set_default_dtype(torch.float64)
    kwargs.setdefault("chi_threshold", MAX_TEST_CHI)
    model = model_class(n_layers=n_layers, random_state=seed, **kwargs)
    model._set_parameters(adjacency)
    rng = np.random.RandomState(seed)
    model.gamma_ = torch.nn.Parameter(torch.as_tensor(rng.uniform(0.1, 0.9, n_layers), dtype=torch.float64))
    model.beta_ = torch.nn.Parameter(torch.as_tensor(rng.uniform(0.1, 0.9, n_layers), dtype=torch.float64))
    return model


def _chain_form(ops: List[object]) -> List[object]:
    rendered: List[object] = []
    for op in ops:
        if isinstance(op, SptmCompZX):
            lower_wire, upper_wire = op.wires.tolist()
            first, last = min(lower_wire, upper_wire), max(lower_wire, upper_wire) + 1
            rendered.extend(fswap_transport_ops(first, last, reverse=lower_wire > upper_wire))
        else:
            rendered.append(op)
    return rendered


def _own_circuit_energy(model: GammaQaoaFswap) -> float:
    model._decision_cursor = 0
    with torch.no_grad():
        ops = _chain_form(list(model._core_circuit_gen(device=None)))
    device = qml.device("default.qubit", wires=model.n_qubits)
    observable = model._bare_cost_observable()

    @qml.qnode(device)
    def circuit():
        for op in ops:
            if isinstance(op, LongRangeRxx):
                qml.IsingXX(op.theta, wires=op.wires)
            else:
                qml.apply(op)
        return qml.expval(observable)

    return float(circuit())


class TestGammaQaoaFswap:
    def test_below_budget_matches_the_exact_parent(self):
        adjacency = NewmanWattsGraphInstance(6, seed=4, rewiring_probability=0.5).adjacency
        exact = _prepared(GammaQaoa, adjacency, n_layers=1, seed=4)
        hybrid = _prepared(GammaQaoaFswap, adjacency, n_layers=1, seed=4)
        np.testing.assert_allclose(float(hybrid()), float(exact()), atol=ABSOLUTE_TOLERANCE)
        assert not hybrid.switched_
        assert hybrid.n_pruned_ == 0

    def test_cycle_at_chi_one_stays_exact(self):
        adjacency = CycleGraphInstance(6, seed=2).adjacency
        model = _prepared(GammaQaoaFswap, adjacency, n_layers=2, seed=3, chi_threshold=1)
        energy = float(model())
        np.testing.assert_allclose(energy, _statevector_energy(model), atol=ABSOLUTE_TOLERANCE)
        assert model.chi_recorded_ == 1
        assert not model.switched_

    def test_switch_latches_and_freezes_the_rank(self):
        adjacency = DenseGraphInstance(6, seed=3).adjacency
        model = _prepared(GammaQaoaFswap, adjacency, n_layers=2, seed=7, chi_threshold=4)
        energy = float(model())
        assert np.isfinite(energy)
        assert model.switched_
        assert model.switch_point_ is not None
        assert model.chi_recorded_ <= 4
        assert model.n_pruned_ == 0
        decisions = model._transport_decisions
        first_switch = decisions.index(True)
        assert all(decisions[first_switch:])

    def test_chi_one_is_the_pure_gaussian_transport_model(self):
        adjacency = NewmanWattsGraphInstance(8, seed=6, rewiring_probability=0.3).adjacency
        model = _prepared(GammaQaoaFswap, adjacency, n_layers=1, seed=5, chi_threshold=1)
        energy = float(model())
        assert np.isfinite(energy)
        assert model.chi_recorded_ == 1
        exact = _statevector_energy(model)
        assert np.isfinite(exact)

    def test_gradient_flows_through_the_hybrid(self):
        adjacency = DenseGraphInstance(5, seed=1).adjacency
        model = _prepared(GammaQaoaFswap, adjacency, n_layers=1, seed=2, chi_threshold=2)
        energy = model()
        gradients = torch.autograd.grad(energy, [model.gamma_, model.beta_], allow_unused=False)
        assert all(torch.isfinite(gradient).all() for gradient in gradients)

    def test_switched_gradient_matches_finite_differences(self):
        adjacency = DenseGraphInstance(6, seed=3).adjacency

        def build() -> GammaQaoaFswap:
            return _prepared(GammaQaoaFswap, adjacency, n_layers=2, seed=7, chi_threshold=4)

        model = build()
        energy = model()
        assert model.switched_
        energy.backward()
        gradient = float(model.gamma_.grad[0])

        step = 1e-6
        plus, minus = build(), build()
        with torch.no_grad():
            plus.gamma_[0] += step
            minus.gamma_[0] -= step
        plus_energy = float(plus().detach())
        minus_energy = float(minus().detach())
        assert plus.switched_ and minus.switched_
        finite_difference = (plus_energy - minus_energy) / (2 * step)
        np.testing.assert_allclose(gradient, finite_difference, atol=FINITE_DIFFERENCE_TOLERANCE)

    def test_switched_regime_matches_statevector_of_its_own_circuit(self):
        adjacency = DenseGraphInstance(6, seed=3).adjacency
        model = _prepared(GammaQaoaFswap, adjacency, n_layers=2, seed=7, chi_threshold=4)
        energy = float(model())
        assert model.switched_
        assert model.n_pruned_ == 0
        np.testing.assert_allclose(energy, _own_circuit_energy(model), atol=ENERGY_TOLERANCE)

    def test_compiled_transport_matches_the_explicit_fswap_chain(self, monkeypatch):
        for n_nodes in (5, 6, 8):
            adjacency = DenseGraphInstance(n_nodes, seed=n_nodes).adjacency
            compiled_model = _prepared(GammaQaoaFswap, adjacency, n_layers=2, seed=1, chi_threshold=1)
            compiled_energy = float(compiled_model().detach())
            assert compiled_model.switched_
            with monkeypatch.context() as context:
                context.setattr(boundary_transport, "fswap_transport_sptm", boundary_transport.fswap_transport_ops)
                chain_model = _prepared(GammaQaoaFswap, adjacency, n_layers=2, seed=1, chi_threshold=1)
                chain_energy = float(chain_model().detach())
            np.testing.assert_allclose(compiled_energy, chain_energy, atol=ABSOLUTE_TOLERANCE)


class TestStreamedGradient:
    """The optimization energy's streamed gradient: identical energy and gradient, far less memory kept."""

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    @pytest.mark.parametrize("graph_name, n_nodes, chi", [("DenseGraphInstance", 6, 8), ("SparseGraphInstance", 8, 16)])
    def test_energy_gradient_and_memory(self, model_name, graph_name, n_nodes, chi):
        import majorana_optimization.graphs as graphs
        import majorana_optimization.models as models
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        instance = getattr(graphs, graph_name)(n_nodes=n_nodes, seed=0)
        adjacency = torch.as_tensor(instance.adjacency, dtype=torch.float64)
        results = {}
        for stream in (False, True):
            original = MonomialStringEngine.STREAM_GRADIENT
            try:
                MonomialStringEngine.STREAM_GRADIENT = stream
                model = getattr(models, model_name)(
                    chi_threshold=chi, n_layers=2, n_iterations=1, random_state=0
                )
                model._set_parameters(adjacency)
                energy = model()
                retained = _retained_saved_bytes(energy)
                parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
                gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
                results[stream] = (float(energy.detach()), gradient.numpy(), retained)
            finally:
                MonomialStringEngine.STREAM_GRADIENT = original
        assert results[True][0] == pytest.approx(results[False][0], abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(results[True][1], results[False][1], atol=1e-9)
        assert results[True][2] < results[False][2]


def _retained_saved_bytes(output):
    """Bytes of the tensors the autograd graph behind ``output`` still holds for its backward (by storage)."""
    seen, total, stack, visited = set(), 0, [output.grad_fn], set()
    while stack:
        node = stack.pop()
        if node is None or node in visited:
            continue
        visited.add(node)
        stack.extend(next_node for next_node, _ in node.next_functions)
        tensors = []
        for name in dir(node):
            if name.startswith("_saved_"):
                try:
                    value = getattr(node, name)
                except Exception:
                    continue
                tensors.extend(
                    item
                    for item in (value if isinstance(value, (tuple, list)) else [value])
                    if isinstance(item, torch.Tensor)
                )
        try:
            tensors.extend(item for item in node.saved_tensors if isinstance(item, torch.Tensor))
        except Exception:
            pass
        for tensor in tensors:
            key = (tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes())
            if key not in seen:
                seen.add(key)
                total += key[1]
    return total


class TestSavedTensorOffload:
    """MAJORANA_OFFLOAD_SAVED_TENSORS keeps the saved tensors on the host: same energy and gradient."""

    def test_offload_leaves_energy_and_gradient_unchanged(self, monkeypatch):
        import majorana_optimization.graphs as graphs
        import majorana_optimization.models as models

        adjacency = torch.as_tensor(graphs.DenseGraphInstance(n_nodes=6, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for offload in ("0", "1"):
            monkeypatch.setenv("MAJORANA_OFFLOAD_SAVED_TENSORS", offload)
            model = models.GammaQaoa(
                chi_threshold=8, n_layers=2, n_iterations=1, random_state=0
            )
            model._set_parameters(adjacency)
            energy = model()
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
            results[offload] = (float(energy.detach()), gradient.numpy())
        assert results["1"][0] == pytest.approx(results["0"][0], abs=1e-12)
        np.testing.assert_allclose(results["1"][1], results["0"][1], atol=1e-12)
