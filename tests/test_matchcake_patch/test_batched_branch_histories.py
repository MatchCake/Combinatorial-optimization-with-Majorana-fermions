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


class TestBatchedBranchHistories:
    """Every history's string groups built in one pass (``BATCH_BRANCH_HISTORIES``): the per-history groups, the vectors
    bit for bit and the coefficients to round-off, with the same gradients.
    """

    @staticmethod
    def _per_history(engine: MonomialStringEngine, histories, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "BATCH_BRANCH_HISTORIES", False)
        engine._history_groups = {}
        return {tuple(history): engine._get_history_groups(tuple(history)) for history in histories}

    @staticmethod
    def _batched(engine: MonomialStringEngine, histories, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "BATCH_BRANCH_HISTORIES", True)
        engine._history_groups = {}
        if hasattr(engine, "_history_run_plan_cache"):
            del engine._history_run_plan_cache
        engine._prefill_history_groups(histories)
        return {tuple(history): engine._history_groups[tuple(history)] for history in histories}

    @pytest.mark.parametrize(
        "graph, n_nodes, n_layers, chi", [("dense", 6, 2, 8), ("sparse", 6, 3, 8), ("dense", 7, 3, 16)]
    )
    def test_every_history_has_the_per_history_groups(self, graph, n_nodes, n_layers, chi, monkeypatch):
        _, device = _ran_device_with_grad(graph, n_nodes, n_layers, chi)
        engine = device.string_engine
        histories = [tuple(history) for history in device.branch_state.histories]
        assert any(any(history) for history in histories), "no branch took a type-1 choice"
        assert engine._history_run_plan() is not None
        batched = self._batched(engine, histories, monkeypatch)
        reference = self._per_history(engine, histories, monkeypatch)
        for history in histories:
            for side in (0, 1):
                got, want = batched[history][side], reference[history][side]
                assert set(got) == set(want)
                for length in want:
                    (got_coefficients, got_vectors), (want_coefficients, want_vectors) = got[length], want[length]
                    assert got_vectors.shape == want_vectors.shape
                    assert torch.equal(got_vectors.detach(), want_vectors.detach())
                    np.testing.assert_allclose(
                        got_coefficients.detach().numpy(),
                        want_coefficients.detach().numpy(),
                        rtol=RELATIVE_TOLERANCE,
                        atol=WICK_REASSOCIATION_TOLERANCE,
                    )

    def test_a_cz_event_declines_the_batched_build(self, monkeypatch):
        _, device = _ran_device_with_grad("dense", 5, 2, 4)
        engine = device.string_engine
        payload = dict(engine._event_vectors[0])
        engine._event_vectors = [{"kind": "cz", "j": payload.get("m", [])[:2], "k": []}] + list(engine._event_vectors)
        if hasattr(engine, "_history_run_plan_cache"):
            del engine._history_run_plan_cache
        assert engine._history_run_plan() is None
        engine._history_groups = {}
        engine._prefill_history_groups([(0,) * len(engine._event_vectors), (1,) * len(engine._event_vectors)])
        assert engine._history_groups == {}

    def test_a_support_that_is_not_ascending_declines_the_batched_build(self):
        _, device = _ran_device_with_grad("dense", 5, 2, 4)
        engine = device.string_engine
        position = next(index for index, payload in enumerate(engine._event_vectors) if len(payload["support"]) > 1)
        engine._event_vectors[position] = dict(engine._event_vectors[position])
        engine._event_vectors[position]["support"] = list(reversed(engine._event_vectors[position]["support"]))
        if hasattr(engine, "_history_run_plan_cache"):
            del engine._history_run_plan_cache
        assert engine._history_run_plan() is None

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_the_model_energy_and_gradient_match(self, model_name, monkeypatch):
        adjacency = torch.as_tensor(DenseGraphInstance(n_nodes=7, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for batched in (False, True):
            monkeypatch.setattr(MonomialStringEngine, "BATCH_BRANCH_HISTORIES", batched)
            model = getattr(models, model_name)(
                chi_threshold=16, n_layers=3, n_iterations=1, random_state=0
            )
            model._set_parameters(adjacency)
            energy = model()
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
            results[batched] = (float(energy.detach()), gradient.numpy())
        assert results[True][0] == pytest.approx(results[False][0], abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(
            results[True][1], results[False][1], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )
