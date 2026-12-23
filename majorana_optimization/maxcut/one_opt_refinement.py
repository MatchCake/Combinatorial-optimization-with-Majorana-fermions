from typing import Optional, Tuple

import numpy as np


class OneOptRefinement:
    """Single-flip (1-opt) local search on a MaxCut assignment: move one vertex at a time while it pays.

    :param tolerance: Smallest gain worth a flip, relative to the mean absolute row sum of ``W`` so the threshold does
        not depend on how the weights are scaled.
    :param max_flips: Hard cap on accepted flips (default ``100 * n_nodes``), a runaway guard only.
    """

    @staticmethod
    def energy(adjacency: np.ndarray, spins: np.ndarray) -> float:
        """The diagonal-``ZZ`` energy ``<H_ZZ> = 0.5 s^T W s`` of an assignment.

        :param adjacency: Dense symmetric weighted adjacency ``W`` with zero diagonal.
        :param spins: The ``+-1`` assignment ``s``.
        :return: The energy, in the convention a good cut minimises.
        :rtype: float
        """
        return 0.5 * float(spins @ (adjacency @ spins))

    def __init__(self, tolerance: float = 1e-12, max_flips: Optional[int] = None) -> None:
        self.tolerance = float(tolerance)
        self.max_flips = max_flips

    def refine(self, adjacency: np.ndarray, spins: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """Flip single vertices, steepest first, until no single flip lowers the energy.

        :param adjacency: Dense symmetric weighted adjacency ``W`` with zero diagonal.
        :param spins: The starting ``+-1`` assignment; never modified in place.
        :return: ``(refined_spins, refined_energy, n_flips)``.
        :rtype: Tuple[numpy.ndarray, float, int]
        """
        weights = np.asarray(adjacency, dtype=np.float64)
        refined = np.asarray(spins, dtype=np.float64).copy()
        n_nodes = refined.size
        if n_nodes == 0:
            return refined, 0.0, 0
        field = weights @ refined
        energy = 0.5 * float(refined @ field)
        threshold = self.tolerance * float(np.abs(weights).sum()) / n_nodes
        cap = self.max_flips if self.max_flips is not None else 100 * n_nodes
        n_flips = 0
        while n_flips < cap:
            gains = refined * field
            best = int(np.argmax(gains))
            if gains[best] <= threshold:
                break
            energy -= 2.0 * float(gains[best])
            field -= 2.0 * refined[best] * weights[:, best]
            refined[best] = -refined[best]
            n_flips += 1
        return refined, energy, n_flips
