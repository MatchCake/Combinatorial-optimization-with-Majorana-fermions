import threading
from typing import Dict, Tuple

import numpy as np
import pennylane as qml
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402

from majorana_optimization.graphs import DenseGraphInstance, SparseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch import MonomialStringEngine  # noqa: E402
from majorana_optimization.models import GammaQaoa, GammaQaoaFswap  # noqa: E402
from tests.test_matchcake_patch.test_batched_exact_expvals import (  # noqa: E402
    _ran_device_with_grad,
)


def _saved_storage_bytes(root: object) -> int:
    """Bytes of every distinct storage a graph keeps for its backward, walked from ``root``."""
    seen, stack, storages = set(), [root], {}
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        for name in dir(node):
            if name.startswith("_saved_") and not name.endswith("_name"):
                value = getattr(node, name)
                for item in value if isinstance(value, (tuple, list)) else [value]:
                    if isinstance(item, torch.Tensor):
                        storages[item.untyped_storage().data_ptr()] = item.untyped_storage().nbytes()
        stack.extend(child for child, _ in node.next_functions)
    return sum(storages.values())


class TestStreamedMaskedSum:
    """The streamed masked-pair sum against plain autograd: same value, same gradient, a graph of the inputs only."""

    @staticmethod
    def _model(model_class: type, adjacency: np.ndarray, n_layers: int, chi_threshold: int):
        model = model_class(
            chi_threshold=chi_threshold, n_layers=n_layers, n_iterations=1, random_state=0
        )
        model._set_parameters(torch.as_tensor(adjacency, dtype=torch.float64))
        generator = np.random.RandomState(0)
        model.gamma_ = torch.nn.Parameter(torch.as_tensor(generator.uniform(0.1, 0.9, n_layers)))
        model.beta_ = torch.nn.Parameter(torch.as_tensor(generator.uniform(0.1, 0.9, n_layers)))
        return model

    @staticmethod
    def _with_streaming(stream: bool, function: object) -> object:
        original = MonomialStringEngine.STREAM_GRADIENT
        try:
            MonomialStringEngine.STREAM_GRADIENT = stream
            return function()
        finally:
            MonomialStringEngine.STREAM_GRADIENT = original

    @pytest.mark.parametrize(
        "model_class, instance, n_layers, chi_threshold",
        [
            (GammaQaoa, DenseGraphInstance(n_nodes=5, seed=1), 2, 4),
            (GammaQaoa, SparseGraphInstance(n_nodes=6, seed=2), 2, 64),
            (GammaQaoaFswap, DenseGraphInstance(n_nodes=5, seed=3), 2, 4),
        ],
    )
    def test_value_and_gradient_match_plain_autograd(self, model_class, instance, n_layers, chi_threshold):
        def energy_and_gradient():
            model = self._model(model_class, instance.adjacency, n_layers, chi_threshold)
            energy = model()
            gradients = torch.autograd.grad(energy, [model.gamma_, model.beta_])
            return float(energy), torch.cat([gradient.reshape(-1) for gradient in gradients]).numpy()

        streamed = self._with_streaming(True, energy_and_gradient)
        plain = self._with_streaming(False, energy_and_gradient)
        assert streamed[0] == pytest.approx(plain[0], abs=1e-12)
        np.testing.assert_allclose(streamed[1], plain[1], atol=1e-11)

    def test_the_retained_graph_is_a_fraction_of_the_plain_one(self):
        instance = DenseGraphInstance(n_nodes=7, seed=0)

        def retained():
            energy = self._model(GammaQaoa, instance.adjacency, 2, 16)()
            return _saved_storage_bytes(energy.grad_fn), energy

        from majorana_optimization.matchcake_patch import MonomialStringEngine

        original = MonomialStringEngine.MASTER_WICK
        try:
            MonomialStringEngine.MASTER_WICK = False
            streamed_bytes, streamed_energy = self._with_streaming(True, retained)
            plain_bytes, _ = self._with_streaming(False, retained)
            MonomialStringEngine.MASTER_WICK = True
            MonomialStringEngine.MASTER_WICK_ON_CPU = True
            master_streamed_bytes, _ = self._with_streaming(True, retained)
            master_plain_bytes, _ = self._with_streaming(False, retained)
        finally:
            MonomialStringEngine.MASTER_WICK = original
            MonomialStringEngine.MASTER_WICK_ON_CPU = False
        assert plain_bytes > 0
        assert streamed_bytes < plain_bytes / 4
        assert master_streamed_bytes < master_plain_bytes
        names = set()
        stack = [streamed_energy.grad_fn]
        while stack:
            node = stack.pop()
            if node is not None and type(node).__name__ not in names:
                names.add(type(node).__name__)
                stack.extend(child for child, _ in node.next_functions)
        assert "StreamedScalarSumBackward" in names

    @pytest.mark.parametrize("mask_kind", ["device", "symmetric_with_diagonal", "asymmetric"])
    @pytest.mark.parametrize(
        "observable",
        [
            qml.sum(*[(1.0 + 0.2 * k) * (qml.X(0) @ qml.X(k)) for k in range(1, 5)]),
            qml.Identity(0),
            qml.Z(2),
            qml.s_prod(1 + 2j, qml.X(0) @ qml.X(3)),
            qml.X(0) @ qml.X(1) @ qml.X(2),
        ],
    )
    def test_every_observable_kind_and_mask_matches_plain_autograd(self, observable, mask_kind):
        def value_and_gradient():
            model, device = _ran_device_with_grad("dense", 5, 2, 4)
            branch = device.branch_state
            mask = branch.string_pair_mask
            if mask_kind == "asymmetric":
                mask = np.triu(np.ones_like(mask), 1) | np.eye(mask.shape[0], dtype=bool)
            elif mask_kind == "symmetric_with_diagonal":
                mask = mask | np.eye(mask.shape[0], dtype=bool)
            value = torch.as_tensor(
                device.string_engine.branch_pair_hamiltonian_expval(
                    observable, list(device.wires), branch.histories, mask
                )
            )
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradients = torch.autograd.grad(value, parameters, allow_unused=True)
            flat = [gradient.reshape(-1) for gradient in gradients if gradient is not None]
            return float(value), (torch.cat(flat).numpy() if flat else np.zeros(0))

        streamed = self._with_streaming(True, value_and_gradient)
        plain = self._with_streaming(False, value_and_gradient)
        assert streamed[0] == pytest.approx(plain[0], abs=1e-10)
        np.testing.assert_allclose(streamed[1], plain[1], atol=1e-10)

    def test_a_retained_graph_backpropagates_twice_and_accumulates(self):
        instance = DenseGraphInstance(n_nodes=5, seed=1)
        model = self._with_streaming(True, lambda: self._model(GammaQaoa, instance.adjacency, 2, 4))
        energy = self._with_streaming(True, model)
        energy.backward(retain_graph=True)
        first = model.gamma_.grad.clone()
        energy.backward(retain_graph=True)
        torch.testing.assert_close(model.gamma_.grad, 2.0 * first)

    def test_a_second_derivative_either_matches_plain_autograd_or_raises(self):
        instance = DenseGraphInstance(n_nodes=5, seed=1)

        def hessian_row():
            model = self._model(GammaQaoa, instance.adjacency, 2, 4)
            first = torch.autograd.grad(model(), [model.gamma_], create_graph=True)[0]
            return torch.autograd.grad(first[0], [model.gamma_], allow_unused=True)[0].detach().numpy()

        try:
            streamed = self._with_streaming(True, hessian_row)
        except RuntimeError:
            return
        plain = self._with_streaming(False, hessian_row)
        np.testing.assert_allclose(streamed, plain, atol=1e-9)


class TestPlacedStreamedMaskedSum:
    """``MAJORANA_STREAM_DEVICES``: the masked sum split over several (emulated, CPU) devices is the single-device one."""

    @pytest.mark.parametrize("master_on_cpu", [False, True])
    @pytest.mark.parametrize("model_class", [GammaQaoa, GammaQaoaFswap])
    def test_energy_and_gradient_match_one_device(self, model_class, master_on_cpu, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", master_on_cpu)
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 64 * 1024)
        from majorana_optimization.matchcake_patch import BlockPlacement

        dealt = []
        partition = BlockPlacement.partition

        def recording_partition(placement, costs):
            parts = partition(placement, costs)
            dealt.append(sum(1 for part in parts if part))
            return parts

        monkeypatch.setattr(BlockPlacement, "partition", recording_partition)
        outcomes = []
        for setting in ("1", "cpu,cpu,cpu"):
            monkeypatch.setenv("MAJORANA_STREAM_DEVICES", setting)
            model = TestStreamedMaskedSum._model(model_class, DenseGraphInstance(n_nodes=6, seed=3).adjacency, 2, 8)
            energy = model()
            gradients = torch.autograd.grad(energy, [model.gamma_, model.beta_])
            outcomes.append((float(energy.detach()), torch.cat([g.reshape(-1) for g in gradients]).numpy()))
        assert outcomes[1][0] == pytest.approx(outcomes[0][0], rel=1e-12)
        np.testing.assert_allclose(outcomes[1][1], outcomes[0][1], rtol=1e-10, atol=1e-12)
        assert dealt and max(dealt) == 3

    @staticmethod
    def _energy_and_gradient(model_class: type) -> Tuple[float, bytes]:
        """The optimization energy and the raw bytes of its gradient, for a bitwise comparison.

        :param model_class: the gammaQAOA model class.
        :return: the energy and the gradient's bytes.
        :rtype: Tuple[float, bytes]
        """
        model = TestStreamedMaskedSum._model(model_class, DenseGraphInstance(n_nodes=6, seed=3).adjacency, 2, 8)
        energy = model()
        gradients = torch.autograd.grad(energy, [model.gamma_, model.beta_])
        return float(energy.detach()), torch.cat([g.reshape(-1) for g in gradients]).numpy().tobytes()

    @pytest.mark.parametrize("grad", [True, False])
    @pytest.mark.parametrize("setting", ["cpu,cpu,cpu,cpu,cpu", "cpu:0,cpu:0,cpu:0,cpu:0,cpu:0"])
    def test_many_workers_give_the_same_bits_on_every_run(self, setting, grad, monkeypatch) -> None:
        """Static deal, ascending blocks per device, reduction in device order: nothing depends on thread timing."""
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 1)
        monkeypatch.setenv("MAJORANA_STREAM_DEVICES", setting)
        outcomes = set()
        for _ in range(4):
            if grad:
                outcomes.add(self._energy_and_gradient(GammaQaoaFswap))
            else:
                with torch.no_grad():
                    outcomes.add(
                        (
                            float(
                                TestStreamedMaskedSum._model(
                                    GammaQaoaFswap, DenseGraphInstance(n_nodes=6, seed=3).adjacency, 2, 8
                                )()
                            ),
                            b"",
                        )
                    )
        assert len(outcomes) == 1

    def test_a_placed_forward_leaves_an_enclosing_saved_tensor_hook_pair_alone(self, monkeypatch) -> None:
        """Hooks are thread-local: the workers' graphs never reach an offload context entered by the caller."""
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 64 * 1024)
        packed: Dict[str, object] = {"count": 0, "threads": set()}

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            packed["count"] += 1
            packed["threads"].add(threading.current_thread() is threading.main_thread())
            return tensor

        monkeypatch.setattr(
            GammaQaoa,
            "_saved_tensor_placement",
            lambda self: torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor),
        )
        counts = []
        for setting in ("1", "cpu,cpu,cpu"):
            monkeypatch.setenv("MAJORANA_STREAM_DEVICES", setting)
            packed["count"], packed["threads"] = 0, set()
            self._energy_and_gradient(GammaQaoa)
            counts.append((packed["count"], set(packed["threads"])))
        assert counts[1] == counts[0] and counts[1][1] == {True}

    def test_the_cost_of_a_block_counts_its_real_jobs(self) -> None:
        _, device = _ran_device_with_grad("dense", 6, 2, 8)
        branch, engine = device.branch_state, device.string_engine
        jobs = engine._jobs(branch.histories, branch.string_pair_mask)
        (_, lists), *_ = engine._termwise_sub_groups(jobs).items()
        lengths: Dict[int, int] = {}
        n_jobs = len(lists[0])
        exact = engine._block_cost((lists, 0, n_jobs, lengths))
        planned_larger_than_the_list = engine._block_cost((lists, 0, n_jobs + 1000, lengths))
        assert exact > 0.0
        assert planned_larger_than_the_list == exact
