from typing import Any, List, Optional, Sequence

import numpy as np

from .sampling_trace import SamplingTrace


class SamplingReadout:
    """Draw a model's shots in batches and record the running-best cut at every budget on the ladder.

    :param n_shots: the total shot budget.
    :param checkpoints: the shot counts to record; defaults to :meth:`SamplingTrace.default_checkpoints` capped at
        ``n_shots``.
    :param batch_size: shots per draw.
    :param keep_bitstrings: record the winning assignment at each checkpoint as well as its cut.
    """

    DEFAULT_BATCH_SIZE: int = 1_000_000

    def __init__(
        self,
        n_shots: int,
        checkpoints: Optional[Sequence[int]] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        keep_bitstrings: bool = True,
    ) -> None:
        """:param n_shots: the total shot budget."""
        self.n_shots = int(n_shots)
        if self.n_shots < 1:
            raise ValueError(f"n_shots must be at least 1, got {self.n_shots}")
        self.batch_size = max(1, int(batch_size))
        self.keep_bitstrings = bool(keep_bitstrings)
        self.checkpoints: List[int] = [
            int(point)
            for point in (SamplingTrace.default_checkpoints(self.n_shots) if checkpoints is None else checkpoints)
            if 0 < int(point) <= self.n_shots
        ]
        if self.n_shots not in self.checkpoints:
            self.checkpoints.append(self.n_shots)
        self.checkpoints = sorted(set(self.checkpoints))

    def run(self, model: Any) -> SamplingTrace:
        """Draw the whole budget in batches, feeding each batch's cuts to a fresh trace.

        :param model: a fitted model exposing ``sample``, ``get_cuts_from_bitstring`` and ``n_qubits``.
        :return: the completed trace.
        :rtype: SamplingTrace
        """
        from matchcake.utils.torch_utils import to_numpy

        trace = SamplingTrace(self.checkpoints, n_qubits=int(getattr(model, "n_qubits", 0)) or None)
        remaining = self.n_shots
        index = 0
        while remaining > 0:
            batch = min(self.batch_size, remaining)
            model._samples = None
            samples = np.asarray(to_numpy(model.sample(n_shots=batch, seed_offset=index)), dtype=np.int8).reshape(
                batch, -1
            )
            cuts = np.asarray(to_numpy(model.get_cuts_from_bitstring(samples)), dtype=float).reshape(-1)
            trace.observe(cuts, samples if self.keep_bitstrings else None)
            remaining -= batch
            index += 1
        model._samples = None
        return trace
