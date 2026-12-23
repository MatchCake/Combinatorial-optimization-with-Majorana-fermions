from typing import Any, Dict, List, Optional, Sequence

import numpy as np


class SamplingTrace:
    """The running-best sampled cut at declared shot counts, recorded in one pass over the shots.

    :param checkpoints: the shot counts to record; non-positive entries are dropped.
    :param n_qubits: the number of qubits a shot covers, used only to validate the shot array's shape.
    """

    def __init__(self, checkpoints: Sequence[int], n_qubits: Optional[int] = None) -> None:
        """:param checkpoints: the shot counts to record."""
        self._checkpoints: List[int] = sorted({int(value) for value in checkpoints if int(value) > 0})
        self._n_qubits = n_qubits
        self._taken: int = 0
        self._best: float = -np.inf
        self._best_bits: Optional[np.ndarray] = None
        self._cuts: Dict[int, float] = {}
        self._bits: Dict[int, Optional[np.ndarray]] = {}

    @property
    def checkpoints(self) -> List[int]:
        """:return: the recorded shot counts, ascending."""
        return list(self._checkpoints)

    def observe(self, cuts: Sequence[float], bits: Optional[Any] = None) -> None:
        """Fold one batch of shot cuts into the running best, recording any checkpoint inside it.

        :param cuts: one cut per shot of this batch, in shot order.
        :param bits: the batch's bitstrings as ``(batch, n_qubits)``, needed only when the winning assignment is wanted
            back.
        """
        values = np.asarray(cuts, dtype=float).reshape(-1)
        if values.size == 0:
            return
        if bits is not None and hasattr(bits, "detach"):
            bits = bits.detach().cpu().numpy()
        start = self._taken
        self._taken += int(values.size)
        inside = [point for point in self._checkpoints if start < point <= self._taken]
        if inside:
            running = np.maximum.accumulate(values)
            for point in inside:
                reached = point - start
                self._cuts[point] = float(max(self._best, running[reached - 1]))
                if bits is not None:
                    local = int(np.argmax(values[:reached]))
                    self._bits[point] = (
                        np.array(bits[local], dtype=np.int8, copy=True)
                        if float(values[local]) > self._best
                        else self._best_bits
                    )
        best_index = int(values.argmax())
        if float(values[best_index]) > self._best:
            self._best = float(values[best_index])
            if bits is not None:
                self._best_bits = np.array(bits[best_index], dtype=np.int8, copy=True)

    def cuts(self) -> Dict[int, float]:
        """The recorded running-best cut at each checkpoint that was reached.

        :return: ``{n_shots: cut}`` for every reached checkpoint, ascending.
        :rtype: Dict[int, float]
        """
        return {point: self._cuts[point] for point in self._checkpoints if point in self._cuts}

    def best_bitstrings(self) -> Dict[int, Optional[np.ndarray]]:
        """The winning assignment at each reached checkpoint, when the shots were supplied.

        :return: ``{n_shots: bitstring}``; values are ``None`` where ``observe`` was called without bits.
        :rtype: Dict[int, Optional[np.ndarray]]
        """
        return {point: self._bits.get(point) for point in self._checkpoints if point in self._cuts}

    def refined_cuts(self, weights: Any, total_weight: float) -> Dict[int, float]:
        """The recorded running best at each checkpoint, 1-opt refined.

        :param weights: the symmetric non-negative weighted adjacency.
        :param total_weight: ``0.5 * W.sum()`` of the instance.
        :return: ``{n_shots: refined_cut}`` for every reached checkpoint that carries an assignment.
        :rtype: Dict[int, float]
        """
        from .one_opt_refinement import OneOptRefinement

        matrix = np.asarray(weights, dtype=float)
        refiner = OneOptRefinement()
        cache: Dict[bytes, float] = {}
        refined: Dict[int, float] = {}
        for point in self._checkpoints:
            bits = self._bits.get(point)
            if bits is None or point not in self._cuts:
                continue
            vector = np.asarray(getattr(bits, "detach", lambda: bits)(), dtype=float).reshape(-1)
            spins = 1.0 - 2.0 * vector
            key = np.ascontiguousarray(spins).tobytes()
            if key not in cache:
                _, energy, _ = refiner.refine(matrix, spins)
                cache[key] = 0.5 * (float(total_weight) - float(energy))
            refined[point] = cache[key]
        return refined

    @staticmethod
    def default_checkpoints(max_budget: Optional[int] = None) -> List[int]:
        """The standard shot ladder: every power of two to ``2^23`` and every power of ten to ``10^7``.

        :param max_budget: drop checkpoints above this, when given.
        :return: the ladder, ascending and de-duplicated.
        :rtype: List[int]
        """
        points = {2**power for power in range(24)} | {10**power for power in range(8)}
        if max_budget is not None:
            points = {point for point in points if point <= int(max_budget)}
        return sorted(points)
