from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np


class RoundingTrace:
    """The running best of a hyperplane rounding, recorded at declared draw counts.

    :param checkpoints: the draw counts to record, in any order; duplicates and non-positive entries are dropped.
    :param initial_energy: the energy of the deterministic candidate the solvers score outside the budget, which every
        checkpoint therefore starts from.
    """

    def __init__(
        self,
        checkpoints: Sequence[int],
        initial_energy: float = float("inf"),
        initial_sides: Optional[Any] = None,
    ) -> None:
        """:param checkpoints: the draw counts to record.
        :param initial_energy: energy of the deterministic candidate, or ``inf``.
        :param initial_sides: that candidate's assignment.
        """
        self._checkpoints: List[int] = sorted({int(value) for value in checkpoints if int(value) > 0})
        self._best = float(initial_energy)
        self._drawn = 0
        self._energies: Dict[int, float] = {}
        self._sides: Dict[int, Any] = {}
        self._best_sides: Any = initial_sides

    @property
    def checkpoints(self) -> List[int]:
        """:return: the declared draw counts, ascending."""
        return list(self._checkpoints)

    def observe(self, energies: Union[Sequence[float], np.ndarray], sides: Optional[Any] = None) -> None:
        """Fold one batch of per-hyperplane energies into the running best, recording any checkpoint inside it.

        :param energies: one energy per hyperplane of this batch, in draw order.
        :param sides: the batch's assignments as ``(n_nodes, batch)``, needed only when the checkpoints are to be 1-opt
            refined (:meth:`refined_cuts`).
        """
        values = np.asarray(energies, dtype=float).reshape(-1)
        if values.size == 0:
            return
        start = self._drawn
        self._drawn += int(values.size)
        inside = [point for point in self._checkpoints if start < point <= self._drawn]
        if inside:
            running = np.minimum.accumulate(values)
            for point in inside:
                reached = point - start
                self._energies[point] = float(min(self._best, running[reached - 1]))
                if sides is not None:
                    local = int(np.argmin(values[:reached]))
                    self._sides[point] = (
                        self._column(sides, local) if float(values[local]) < self._best else self._best_sides
                    )
        batch_best_index = int(values.argmin())
        batch_best = float(values[batch_best_index])
        if batch_best < self._best:
            self._best = batch_best
            if sides is not None:
                self._best_sides = self._column(sides, batch_best_index)

    def energies(self) -> Dict[int, float]:
        """The recorded running-best energy at each checkpoint that was reached.

        :return: ``{n_draws: energy}`` for every reached checkpoint, ascending.
        :rtype: Dict[int, float]
        """
        return {point: self._energies[point] for point in self._checkpoints if point in self._energies}

    def cuts(self, total_weight: float) -> Dict[int, float]:
        """The recorded running best at each checkpoint, as cut weights.

        :param total_weight: ``0.5 * W.sum()`` of the instance.
        :return: ``{n_draws: cut}`` for every reached checkpoint, ascending.
        :rtype: Dict[int, float]
        """
        return {point: 0.5 * (float(total_weight) - energy) for point, energy in self.energies().items()}

    def refined_cuts(self, weights: Any, total_weight: float) -> Dict[int, float]:
        """The recorded running best at each checkpoint, after 1-opt refinement.

        :param weights: the symmetric non-negative weighted adjacency.
        :param total_weight: ``0.5 * W.sum()`` of the instance.
        :return: ``{n_draws: refined_cut}`` for every reached checkpoint that carries an assignment.
        :rtype: Dict[int, float]
        """
        from .one_opt_refinement import OneOptRefinement

        matrix = np.asarray(weights, dtype=float)
        refiner = OneOptRefinement()
        cache: Dict[bytes, float] = {}
        refined: Dict[int, float] = {}
        for point in self._checkpoints:
            sides = self._sides.get(point)
            if sides is None:
                continue
            if hasattr(sides, "detach"):
                sides = sides.detach().cpu().numpy()
            vector = np.asarray(sides, dtype=float).reshape(-1)
            key = np.ascontiguousarray(vector).tobytes()
            if key not in cache:
                _, energy, _ = refiner.refine(matrix, vector)
                cache[key] = 0.5 * (float(total_weight) - float(energy))
            refined[point] = cache[key]
        return refined

    @staticmethod
    def _column(sides: Any, index: int) -> np.ndarray:
        """One assignment of a batch as its own host float64 copy, from a NumPy array or a tensor on any device.

        :param sides: the batch's ``(n_nodes, batch)`` assignments.
        :param index: which column.
        :return: the column.
        :rtype: numpy.ndarray
        """
        column = sides[:, index]
        if hasattr(column, "detach"):
            column = column.detach().cpu().numpy()
        return np.array(column, dtype=float, copy=True)

    @staticmethod
    def default_checkpoints(max_budget: Optional[int] = None) -> List[int]:
        """Every power of two to ``2^23`` and every power of ten to ``10^7``, de-duplicated.

        :param max_budget: drop checkpoints above this, for a section running a smaller budget; ``None`` keeps all of
            them.
        :return: the draw counts, ascending.
        :rtype: List[int]
        """
        points = {2**power for power in range(24)} | {10**power for power in range(8)}
        if max_budget is not None:
            points = {point for point in points if point <= int(max_budget)}
        return sorted(points)
