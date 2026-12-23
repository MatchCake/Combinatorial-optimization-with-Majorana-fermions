import contextlib
from typing import Dict, List
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402

from majorana_optimization.graphs import DenseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch import (  # noqa: E402
    MonomialStringEngine,
)
from majorana_optimization.models import GammaQaoa, GammaQaoaFswap  # noqa: E402
from majorana_optimization.models.saved_tensor_offload import SavedTensorOffload  # noqa: E402

OFFLOAD = "MAJORANA_OFFLOAD_SAVED_TENSORS"


def _model(model_class: type, n_nodes: int = 6, chi_threshold: int = 8):
    model = model_class(chi_threshold=chi_threshold, n_layers=2, n_iterations=1, random_state=0)
    model._set_parameters(torch.as_tensor(DenseGraphInstance(n_nodes=n_nodes, seed=3).adjacency, dtype=torch.float64))
    generator = np.random.RandomState(0)
    model.gamma_ = torch.nn.Parameter(torch.as_tensor(generator.uniform(0.1, 0.9, 2)))
    model.beta_ = torch.nn.Parameter(torch.as_tensor(generator.uniform(0.1, 0.9, 2)))
    return model


class TestBranchedSavedTensorPlacement:
    """Saved-tensor offload (default on CUDA, ``MAJORANA_OFFLOAD_SAVED_TENSORS``): the same energy and gradient, with the
    streamed blocks outside the offload.
    """

    def test_the_flag_offloads_everything_without_save_on_cpu(self, monkeypatch):
        def refuse(**kwargs: object) -> object:
            raise AssertionError("save_on_cpu must not be used")

        monkeypatch.setattr(torch.autograd.graph, "save_on_cpu", refuse)
        monkeypatch.setenv(OFFLOAD, "1")
        model = _model(GammaQaoa)
        placement = model._saved_tensor_placement()
        assert isinstance(placement, SavedTensorOffload)
        assert placement._budget == 0

    @pytest.mark.parametrize(
        "setting, expected",
        [
            (None, "budget"),
            ("", "budget"),
            ("auto", "budget"),
            ("0", "none"),
            ("off", "none"),
            ("1", "all"),
            ("on", "all"),
        ],
    )
    def test_a_cuda_model_offloads_over_budget_unless_told_otherwise(self, setting, expected, monkeypatch):
        chosen: List[str] = []

        def budget(device: object, fraction: float = 0.5) -> object:
            chosen.append("budget")
            assert fraction == 0.5
            return contextlib.nullcontext()

        monkeypatch.setattr(SavedTensorOffload, "for_device", staticmethod(budget))
        monkeypatch.delenv("MAJORANA_OFFLOAD_GPU_FRACTION", raising=False)
        if setting is None:
            monkeypatch.delenv(OFFLOAD, raising=False)
        else:
            monkeypatch.setenv(OFFLOAD, setting)
        model = _model(GammaQaoa)
        monkeypatch.setattr(model, "_model_device", lambda: torch.device("cuda"))
        placement = model._saved_tensor_placement()
        if isinstance(placement, SavedTensorOffload) and placement._budget == 0:
            chosen.append("all")
        assert chosen == ([] if expected == "none" else [expected])

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize("model_class", [GammaQaoa, GammaQaoaFswap])
    def test_the_energy_and_gradient_are_unchanged(self, model_class, stream, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "STREAM_GRADIENT", stream)
        outcomes = []
        for offload in (False, True):
            if offload:
                monkeypatch.setenv(OFFLOAD, "1")
            else:
                monkeypatch.delenv(OFFLOAD, raising=False)
            model = _model(model_class)
            energy = model()
            gradients = torch.autograd.grad(energy, [model.gamma_, model.beta_])
            outcomes.append((float(energy.detach()), torch.cat([g.reshape(-1) for g in gradients]).numpy()))
        assert outcomes[1][0] == pytest.approx(outcomes[0][0], rel=1e-13, abs=1e-15)
        np.testing.assert_allclose(outcomes[1][1], outcomes[0][1], rtol=1e-13, atol=1e-14)

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize("model_class", [GammaQaoa, GammaQaoaFswap])
    def test_the_default_offload_of_a_cuda_model_leaves_the_energy_and_gradient_unchanged(
        self, model_class, stream, monkeypatch
    ) -> None:
        """The path a CUDA job takes with the variable unset (budgeted offload), on the CPU with a zero budget."""
        monkeypatch.setattr(MonomialStringEngine, "STREAM_GRADIENT", stream)
        monkeypatch.delenv(OFFLOAD, raising=False)
        original = model_class._saved_tensor_placement
        entered: List[Dict[str, object]] = []

        def recording(device: object, fraction: float = 0.5) -> object:
            entered.append({"fraction": fraction})
            return SavedTensorOffload(0)

        def as_cuda(model: GammaQaoa) -> object:
            with mock.patch.object(model, "_model_device", return_value=torch.device("cuda")):
                return original(model)

        outcomes = []
        for offload in (False, True):
            if offload:
                monkeypatch.setattr(model_class, "_saved_tensor_placement", as_cuda)
                monkeypatch.setattr(SavedTensorOffload, "for_device", staticmethod(recording))
            model = _model(model_class)
            energy = model()
            gradients = torch.autograd.grad(energy, [model.gamma_, model.beta_])
            outcomes.append((float(energy.detach()), torch.cat([g.reshape(-1) for g in gradients]).numpy()))
        assert entered == [{"fraction": 0.5}]
        assert outcomes[1][0] == outcomes[0][0]
        np.testing.assert_array_equal(outcomes[1][1], outcomes[0][1])

    @staticmethod
    def _hooked_forward(monkeypatch, stream: bool, grad: bool = True) -> Dict[str, int]:
        packed = {"count": 0, "bytes": 0}

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            packed["count"] += 1
            packed["bytes"] += tensor.numel() * tensor.element_size()
            return tensor

        monkeypatch.setattr(MonomialStringEngine, "STREAM_GRADIENT", stream)
        monkeypatch.setattr(
            GammaQaoa,
            "_saved_tensor_placement",
            staticmethod(lambda: torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor)),
        )
        model = _model(GammaQaoa, n_nodes=7, chi_threshold=16)
        with torch.set_grad_enabled(grad):
            model()
        return packed

    def test_streamed_blocks_bypass_an_enclosing_hook_pair(self, monkeypatch):
        plain = self._hooked_forward(monkeypatch, stream=False)
        streamed = self._hooked_forward(monkeypatch, stream=True)
        assert plain["bytes"] > 0
        assert streamed["bytes"] < plain["bytes"] / 4
        assert streamed["count"] < plain["count"]

    def test_a_forward_without_gradient_saves_nothing(self, monkeypatch):
        assert self._hooked_forward(monkeypatch, stream=True, grad=False) == {"count": 0, "bytes": 0}


class TestSavedTensorOffload:
    """The budgeted offload context: saved tensors kept up to the budget, the overflow copied to the host and back."""

    @staticmethod
    def _gradient(budget: int) -> tuple:
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(64, 64, dtype=torch.float64, generator=generator, requires_grad=True)
        offload = SavedTensorOffload(budget, device_type="cpu")
        with offload:
            y = torch.sin(x @ x) @ torch.cos(x)
        (gradient,) = torch.autograd.grad(y.sum(), [x])
        return gradient, offload

    def test_the_gradient_is_the_same_whatever_the_budget(self):
        reference, _ = self._gradient(10**12)
        for budget in (0, 40_000, 10**12):
            gradient, _ = self._gradient(budget)
            torch.testing.assert_close(gradient, reference, rtol=0, atol=0)

    @pytest.mark.parametrize("negative", [False, True])
    def test_a_non_contiguous_conjugate_view_crosses_with_its_values(self, negative):
        generator = torch.Generator().manual_seed(1)
        base = torch.complex(
            torch.randn(1, 4, 4, dtype=torch.float64, generator=generator),
            torch.randn(1, 4, 4, dtype=torch.float64, generator=generator),
        )
        view = base.transpose(-1, -2).conj()
        if negative:
            view = view.imag
        assert not view.is_contiguous() and (view.is_neg() if negative else view.is_conj())
        offload = SavedTensorOffload(0, device_type="cpu")
        restored = offload._unpack(offload._pack(view))
        assert not restored.is_conj() and not restored.is_neg()
        torch.testing.assert_close(restored, view.resolve_conj().resolve_neg(), rtol=0, atol=0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="the corrupting copy is CUDA's device-to-host one")
    def test_a_conjugate_view_survives_the_device_round_trip(self):  # pragma: no cover
        base = torch.randn(1, 4, 4, dtype=torch.complex128, device="cuda")
        view = base.transpose(-1, -2).conj()
        offload = SavedTensorOffload(0)
        restored = offload._unpack(offload._pack(view))
        torch.testing.assert_close(restored, view.resolve_conj(), rtol=0, atol=0)

    @pytest.mark.parametrize(
        "budget",
        [
            0,
            10**12,
        ],
    )
    def test_an_in_place_write_to_a_saved_tensor_is_never_a_silent_wrong_gradient(self, budget):
        leaf = torch.tensor([0.3, 0.7], dtype=torch.float64, requires_grad=True)
        with SavedTensorOffload(budget, device_type="cpu"):
            saved = leaf * 1.0
            sine = saved.sin()
            saved.add_(1.0)
        expected = torch.cos(torch.tensor([0.3, 0.7], dtype=torch.float64))
        try:
            (gradient,) = torch.autograd.grad(sine.sum(), [leaf])
        except RuntimeError:
            return
        torch.testing.assert_close(gradient, expected)

    @pytest.mark.parametrize("fraction", ["abc", "nan", "inf", ""])
    def test_an_unusable_budget_fraction_does_not_crash_the_forward(self, fraction, monkeypatch):
        monkeypatch.delenv(OFFLOAD, raising=False)
        monkeypatch.setenv("MAJORANA_OFFLOAD_GPU_FRACTION", fraction)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (8 * 1024**3, 16 * 1024**3))
        model = _model(GammaQaoa)
        monkeypatch.setattr(model, "_model_device", lambda: torch.device("cuda"))
        model._saved_tensor_placement()
