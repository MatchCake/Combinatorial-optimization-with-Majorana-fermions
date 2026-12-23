from typing import List, Optional, Tuple

import numpy as np

from majorana_optimization.graphs.graph_instance import GraphInstance


class ChordalCycleGraphInstance(GraphInstance):
    """A cycle on ``n_nodes`` nodes plus exactly ``n_chords`` chords, nested in the chord count.

    :param n_nodes: Number of graph nodes (at least 3, so the cycle exists).
    :param seed: Seed selecting the instance (the chord permutation and the edge weights).
    :param n_chords: Number of chords added to the cycle, at most ``n_nodes (n_nodes - 3) / 2``.
    """

    NAME: str = "chordal_cycle"
    MIN_NODES: int = 3

    @staticmethod
    def max_chords(n_nodes: int) -> int:
        """The number of candidate chords of a cycle on ``n_nodes`` nodes.

        :param n_nodes: the number of graph nodes.
        :return: the largest constructible ``n_chords``.
        :rtype: int
        """
        return max(0, n_nodes * (n_nodes - 3) // 2)

    def __init__(self, n_nodes: int, seed: int = 0, n_chords: int = 0) -> None:
        """:param n_nodes: number of graph nodes (at least 3).
        :param seed: seed selecting the chord permutation and the edge weights.
        :param n_chords: number of chords added to the cycle backbone.
        :raises ValueError: if ``n_nodes`` is below 3, or ``n_chords`` is negative or exceeds :meth:`max_chords`.
        """
        super().__init__(n_nodes=n_nodes, seed=seed)
        if n_nodes < self.MIN_NODES:
            raise ValueError(f"a chordal cycle needs at least {self.MIN_NODES} nodes, got {n_nodes}")
        if not 0 <= n_chords <= self.max_chords(n_nodes):
            raise ValueError(
                f"n_chords must lie in [0, {self.max_chords(n_nodes)}] for n_nodes={n_nodes}, got {n_chords}"
            )
        self._n_chords = int(n_chords)
        self._selected: Optional[List[Tuple[int, int]]] = None

    def _edges(self) -> List[Tuple[int, int]]:
        """Enumerate the cycle backbone plus the selected chords.

        :return: The ``n_nodes + n_chords`` edges, normalized to ``(i, j)`` with ``i < j``.
        :rtype: List[Tuple[int, int]]
        """
        return self._ring_edges() + self._chords()

    def _build_adjacency(self) -> np.ndarray:
        """Draw the ``U(0, 1)`` weights in the nesting-stable order ``ring + chords``.

        :return: The ``n_nodes x n_nodes`` symmetric, zero-diagonal adjacency.
        :rtype: numpy.ndarray
        """
        ordered_edges = self._ring_edges() + self._chords()
        rng = np.random.RandomState(self._seed)
        weights = rng.uniform(0.0, 1.0, size=len(ordered_edges))
        adjacency = np.zeros((self._n_nodes, self._n_nodes), dtype=np.float64)
        for (node_a, node_b), weight in zip(ordered_edges, weights):
            adjacency[node_a, node_b] = weight
            adjacency[node_b, node_a] = weight
        return adjacency

    def _ring_edges(self) -> List[Tuple[int, int]]:
        """The cycle backbone ``0 - 1 - ... - (n_nodes - 1) - 0``, sorted.

        :return: The ``n_nodes`` ring edges as ``(i, j)`` pairs with ``i < j``.
        :rtype: List[Tuple[int, int]]
        """
        return sorted([(node, node + 1) for node in range(self._n_nodes - 1)] + [(0, self._n_nodes - 1)])

    def _chord_candidates(self) -> List[Tuple[int, int]]:
        """Every node pair at ring distance above 1, in lexicographic order.

        :return: The candidate chords as ``(i, j)`` pairs with ``i < j``.
        :rtype: List[Tuple[int, int]]
        """
        candidates: List[Tuple[int, int]] = []
        for node_a in range(self._n_nodes):
            for node_b in range(node_a + 1, self._n_nodes):
                separation = node_b - node_a
                if min(separation, self._n_nodes - separation) > 1:
                    candidates.append((node_a, node_b))
        return candidates

    def _chords(self) -> List[Tuple[int, int]]:
        """The selected chords: the first ``n_chords`` of the seed's candidate permutation, cached.

        :return: The selected chords, in permutation order (not sorted).
        :rtype: List[Tuple[int, int]]
        """
        if self._selected is None:
            candidates = self._chord_candidates()
            permutation = np.random.RandomState(self._seed).permutation(len(candidates))
            self._selected = [candidates[int(index)] for index in permutation[: self._n_chords]]
        return self._selected

    @property
    def chords(self) -> List[Tuple[int, int]]:
        """The chords added on top of the ring backbone.

        :return: The selected chords, in permutation order.
        :rtype: List[Tuple[int, int]]
        """
        return list(self._chords())

    @property
    def n_chords(self) -> int:
        """The number of chords added on top of the ring backbone.

        :return: The chord count.
        :rtype: int
        """
        return self._n_chords
