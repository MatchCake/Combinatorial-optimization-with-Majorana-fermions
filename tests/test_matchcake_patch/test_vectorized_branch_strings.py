import numpy as np
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402

import majorana_optimization.models as models  # noqa: E402
from majorana_optimization.graphs import DenseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch import MonomialStringEngine  # noqa: E402
from tests.configs import (  # noqa: E402
    ABSOLUTE_TOLERANCE,
    RELATIVE_TOLERANCE,
    WICK_REASSOCIATION_TOLERANCE,
)
from tests.test_matchcake_patch.test_batched_exact_expvals import (  # noqa: E402
    _ran_device_with_grad,
)


class TestVectorizedBranchStrings:
    """A branch's compressed strings from one product per same-frame run and one gather per run
    (``VECTORIZE_BRANCH_STRINGS``): the same strings as the event-by-event construction.
    """

    @staticmethod
    def _strings(engine: MonomialStringEngine, history, vectorized: bool, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "VECTORIZE_BRANCH_STRINGS", vectorized)
        return engine._build_branch_strings(tuple(history))

    @pytest.mark.parametrize(
        "graph, n_nodes, n_layers, chi", [("dense", 6, 2, 8), ("sparse", 6, 3, 8), ("dense", 7, 3, 16)]
    )
    def test_every_branch_string_is_the_same(self, graph, n_nodes, n_layers, chi, monkeypatch):
        _, device = _ran_device_with_grad(graph, n_nodes, n_layers, chi)
        engine = device.string_engine
        histories = list(device.branch_state.histories)
        assert any(any(history) for history in histories), "no branch took a type-1 choice"
        for history in histories:
            reference = self._strings(engine, history, False, monkeypatch)
            obtained = self._strings(engine, history, True, monkeypatch)
            assert len(obtained) == len(reference)
            for (coefficient, vectors), (expected_coefficient, expected_vectors) in zip(obtained, reference):
                np.testing.assert_allclose(
                    complex(torch.as_tensor(coefficient).detach()),
                    complex(torch.as_tensor(expected_coefficient).detach()),
                    rtol=RELATIVE_TOLERANCE,
                    atol=WICK_REASSOCIATION_TOLERANCE,
                )
                assert len(vectors) == len(expected_vectors)
                for vector, expected in zip(vectors, expected_vectors):
                    assert torch.equal(vector.detach(), expected.detach())

    def test_the_coefficient_gradient_reaches_every_event(self, monkeypatch):
        _, device = _ran_device_with_grad("dense", 6, 2, 8)
        engine = device.string_engine
        history = max(device.branch_state.histories, key=sum)
        leaves = [
            payload[name]
            for payload in engine._event_vectors
            if payload["kind"] == "monomial"
            for name in ("alpha", "beta_kappa")
            if isinstance(payload[name], torch.Tensor) and payload[name].requires_grad
        ]
        assert leaves, "the events carry no differentiable coefficient"
        gradients = {}
        for vectorized in (False, True):
            strings = self._strings(engine, history, vectorized, monkeypatch)
            total = sum(torch.real(torch.as_tensor(coefficient) * (1.0 + 0.5j)) for coefficient, _ in strings)
            gradients[vectorized] = torch.autograd.grad(total, leaves, allow_unused=True, retain_graph=True)
        assert any(want is not None for want in gradients[False])
        for got, want in zip(gradients[True], gradients[False]):
            got_value = 0.0 if got is None else complex(got)
            want_value = 0.0 if want is None else complex(want)
            np.testing.assert_allclose(got_value, want_value, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)

    def test_the_gathered_mode_vectors_are_the_single_ones(self):
        _, device = _ran_device_with_grad("dense", 5, 2, 4)
        engine = device.string_engine
        suffix = next(payload["suffix"] for payload in engine._event_vectors if payload["kind"] == "monomial")
        for frame in (suffix, None):
            modes = [3, 1, 4, 6]
            gathered = engine._mode_vectors(frame, modes)
            assert len(gathered) == len(modes)
            for vector, mode in zip(gathered, modes):
                assert torch.equal(vector.detach(), engine._mode_vector(frame, mode).detach())
        assert engine._mode_vectors(suffix, []) == []

    def test_a_batched_coefficient_keeps_the_event_by_event_product(self):
        _, device = _ran_device_with_grad("dense", 5, 2, 4)
        engine = device.string_engine
        assert engine._stacked_event_coefficients() is not None
        del engine._event_coefficient_stack
        payload = next(payload for payload in engine._event_vectors if payload["kind"] == "monomial")
        payload["alpha"] = torch.ones(2, dtype=torch.complex128) * payload["alpha"]
        assert engine._stacked_event_coefficients() is None

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_the_model_energy_and_gradient_match(self, model_name, monkeypatch):
        adjacency = torch.as_tensor(DenseGraphInstance(n_nodes=7, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for vectorized in (False, True):
            monkeypatch.setattr(MonomialStringEngine, "VECTORIZE_BRANCH_STRINGS", vectorized)
            model = getattr(models, model_name)(
                chi_threshold=16, n_layers=3, n_iterations=1, random_state=0
            )
            model._set_parameters(adjacency)
            energy = model()
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
            results[vectorized] = (float(energy.detach()), gradient.numpy())
        assert results[True][0] == pytest.approx(results[False][0], abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(
            results[True][1], results[False][1], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )
