import numpy as np
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402

import majorana_optimization.models as models  # noqa: E402
from majorana_optimization.graphs import DenseGraphInstance, SparseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch import (  # noqa: E402
    MonomialStringEngine,
    SwapAugmentedFermionicDevicePatch,
)
from tests.configs import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE  # noqa: E402


class TestJointStateNorm:
    """The state norm taken from the observable's masked-pair blocks: same energy and gradient as two passes."""

    @staticmethod
    def _energy_and_gradient(model_name, graph, n_nodes, n_layers, chi, master_on_cpu, monkeypatch, joint):
        monkeypatch.setattr(SwapAugmentedFermionicDevicePatch, "JOINT_STATE_NORM", joint)
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", master_on_cpu)
        instance = (DenseGraphInstance if graph == "dense" else SparseGraphInstance)(n_nodes=n_nodes, seed=0)
        model = getattr(models, model_name)(
            chi_threshold=chi, n_layers=n_layers, n_iterations=1, random_state=0
        )
        model._set_parameters(torch.as_tensor(instance.adjacency, dtype=torch.float64))
        energy = model()
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
        return float(energy.detach()), gradient.numpy()

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    @pytest.mark.parametrize(
        "graph, n_nodes, n_layers, chi, master_on_cpu",
        [("dense", 7, 3, 16, True), ("sparse", 8, 3, 16, False), ("dense", 6, 2, 8, False)],
    )
    def test_the_energy_and_gradient_match_two_passes(
        self, model_name, graph, n_nodes, n_layers, chi, master_on_cpu, monkeypatch
    ):
        calls = []
        original = SwapAugmentedFermionicDevicePatch._unnormalized_expval_with_norm

        def spy(self, observable):
            result = original(self, observable)
            if result is not None:
                calls.append(1)
            return result

        monkeypatch.setattr(SwapAugmentedFermionicDevicePatch, "_unnormalized_expval_with_norm", spy)
        separate = self._energy_and_gradient(
            model_name, graph, n_nodes, n_layers, chi, master_on_cpu, monkeypatch, joint=False
        )
        assert not calls
        joint = self._energy_and_gradient(
            model_name, graph, n_nodes, n_layers, chi, master_on_cpu, monkeypatch, joint=True
        )
        if model_name == "GammaQaoa":
            assert calls, "the joint path never ran, so this test would prove nothing"
        else:
            assert not calls
        assert joint[0] == pytest.approx(separate[0], abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(joint[1], separate[1], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)

    def test_the_cached_norm_is_the_separate_norm(self, monkeypatch):
        import pennylane as qml

        from tests.test_matchcake_patch.test_batched_exact_expvals import (
            _ran_device_with_grad,
        )

        _, device = _ran_device_with_grad("dense", 6, 2, 8)
        assert device.n_pruned_ and device.branch_state.degenerate
        observable = qml.X(0) @ qml.X(1) + 0.5 * qml.X(2) @ qml.X(4)
        separate_value = device._unnormalized_expval(observable)
        separate_norm = device._unnormalized_expval(qml.Identity(device.wires[0]))
        device._state_norm_cache = None
        joint_value = device.exact_expval(observable)
        assert device._state_norm_cache is not None
        np.testing.assert_allclose(
            float(qml.math.real(device._state_norm_cache)), float(qml.math.real(separate_norm)), rtol=1e-12
        )
        np.testing.assert_allclose(
            float(qml.math.real(joint_value)),
            float(qml.math.real(separate_value / separate_norm)),
            rtol=1e-12,
            atol=1e-14,
        )

    def test_a_cached_norm_is_not_recomputed(self, monkeypatch):
        import pennylane as qml

        from tests.test_matchcake_patch.test_batched_exact_expvals import (
            _ran_device_with_grad,
        )

        _, device = _ran_device_with_grad("dense", 6, 2, 8)
        norm = device.state_norm
        calls = []
        monkeypatch.setattr(
            SwapAugmentedFermionicDevicePatch,
            "_unnormalized_expval_with_norm",
            lambda self, observable: calls.append(1),
        )
        device.exact_expval(qml.X(0) @ qml.X(1))
        assert not calls and device._state_norm_cache is norm

    def test_an_observable_routed_elsewhere_takes_the_separate_passes(self):
        import pennylane as qml

        from tests.test_matchcake_patch.test_batched_exact_expvals import _ran_device_with_grad

        _, device = _ran_device_with_grad("dense", 6, 2, 8)
        projector = qml.Projector([0, 1], wires=[0, 1])
        assert not device._is_branch_routed(projector)
        assert device._unnormalized_expval_with_norm(projector) is None
        assert device._unnormalized_expval_with_norm(qml.X(0) @ qml.X(1)) is not None

    def test_the_joint_masked_pass_streams_its_gradient(self, monkeypatch):
        from majorana_optimization.matchcake_patch import StreamedScalarSum

        shapes = []
        original = StreamedScalarSum.evaluate.__func__

        def spy(cls, *args, **kwargs):
            shapes.append(tuple(kwargs.get("shape", ())))
            return original(cls, *args, **kwargs)

        monkeypatch.setattr(StreamedScalarSum, "evaluate", classmethod(spy))
        self._energy_and_gradient("GammaQaoa", "dense", 6, 2, 8, False, monkeypatch, joint=True)
        assert (2,) in shapes
