from typing import Any, List, Optional

import numpy as np
import pytest

from majorana_optimization.maxcut import SamplingReadout, SamplingTrace
from tests.configs import ABSOLUTE_TOLERANCE

N_QUBITS = 4


class _RecordingModel:
    """A stand-in model that hands back a scripted shot record and remembers how it was called.

    :param cuts_by_batch: the cut each batch's shots should score, one entry per batch.
    """

    def __init__(self, cuts_by_batch: List[float]) -> None:
        """:param cuts_by_batch: the cut each batch's shots should score."""
        self.cuts_by_batch = list(cuts_by_batch)
        self.calls: List[dict] = []
        self.n_qubits = N_QUBITS
        self._samples: Optional[np.ndarray] = None

    def sample(self, **kwargs: Any) -> np.ndarray:
        """:param kwargs: ``n_shots`` and ``seed_offset``."""
        self.calls.append(dict(kwargs))
        n_shots = int(kwargs["n_shots"])
        self._samples = np.zeros((n_shots, N_QUBITS), dtype=int)
        self._samples[:, 0] = len(self.calls) - 1
        return self._samples

    def get_cuts_from_bitstring(self, bitstring: Any) -> np.ndarray:
        """:param bitstring: the batch's shots."""
        marks = np.asarray(bitstring)[:, 0].astype(int)
        return np.asarray([self.cuts_by_batch[mark] for mark in marks], dtype=float)


class TestSamplingReadout:
    """The batched driver behind the sampling budget ladder."""

    def test_draws_the_whole_budget_in_batches(self) -> None:
        """The batches sum to the budget exactly, with the last one short rather than over."""
        model = _RecordingModel([1.0, 1.0, 1.0])
        SamplingReadout(n_shots=250, batch_size=100).run(model)
        assert [call["n_shots"] for call in model.calls] == [100, 100, 50]

    def test_every_batch_gets_its_own_seed_offset(self) -> None:
        """Each batch uses its own seed; one seed for every batch would repeat a single batch."""
        model = _RecordingModel([1.0, 1.0, 1.0, 1.0])
        SamplingReadout(n_shots=400, batch_size=100).run(model)
        assert [call["seed_offset"] for call in model.calls] == [0, 1, 2, 3]

    def test_records_the_running_best_across_batches(self) -> None:
        """A later batch that improves on an earlier one moves the ladder; a worse one does not."""
        model = _RecordingModel([2.0, 5.0, 3.0])
        trace = SamplingReadout(n_shots=300, batch_size=100, checkpoints=[100, 200, 300]).run(model)
        assert trace.cuts() == {100: 2.0, 200: 5.0, 300: 5.0}

    def test_the_full_budget_is_always_a_checkpoint(self) -> None:
        """Otherwise a 10^7 run tops out at 2^23 and silently discards the last 1.6 million shots."""
        readout = SamplingReadout(n_shots=10_000_000)
        assert readout.checkpoints[-1] == 10_000_000

    def test_checkpoints_beyond_the_budget_are_dropped(self) -> None:
        """A ladder point the run never reaches would report a measurement that never happened."""
        readout = SamplingReadout(n_shots=500, checkpoints=[100, 500, 5000])
        assert readout.checkpoints == [100, 500]

    def test_clears_the_models_shot_record(self) -> None:
        """The read-out does not attach a large array to the model."""
        model = _RecordingModel([1.0, 1.0])
        SamplingReadout(n_shots=200, batch_size=100).run(model)
        assert model._samples is None

    def test_keeps_the_winning_bitstring_when_asked(self) -> None:
        """The best assignment is recoverable at each checkpoint, not just its cut."""
        model = _RecordingModel([2.0, 5.0])
        trace = SamplingReadout(n_shots=200, batch_size=100, checkpoints=[100, 200]).run(model)
        best = trace.best_bitstrings()
        assert best[200] is not None
        assert len(best[200]) == N_QUBITS

    def test_omitting_the_bitstrings_still_records_the_cuts(self) -> None:
        """The cut ladder is the read-out's product; the assignments are optional weight."""
        model = _RecordingModel([2.0, 5.0])
        trace = SamplingReadout(n_shots=200, batch_size=100, checkpoints=[100, 200], keep_bitstrings=False).run(model)
        assert trace.cuts() == {100: 2.0, 200: 5.0}
        assert trace.best_bitstrings()[200] is None

    def test_a_budget_below_one_is_refused(self) -> None:
        """Zero shots is refused."""
        with pytest.raises(ValueError, match="at least 1"):
            SamplingReadout(n_shots=0)

    def test_one_batch_covers_a_budget_smaller_than_the_batch_size(self) -> None:
        """The common small-N case must not draw a batch larger than the budget it was given."""
        model = _RecordingModel([3.0])
        trace = SamplingReadout(n_shots=64, batch_size=1_000_000).run(model)
        assert [call["n_shots"] for call in model.calls] == [64]
        assert trace.cuts()[64] == pytest.approx(3.0, abs=ABSOLUTE_TOLERANCE)

    def test_default_ladder_matches_the_rounding_trace(self) -> None:
        """The two read-outs are compared at equal budgets, so they must publish the same checkpoints."""
        from majorana_optimization.maxcut.rounding_trace import RoundingTrace

        assert SamplingTrace.default_checkpoints(4096) == RoundingTrace.default_checkpoints(4096)
