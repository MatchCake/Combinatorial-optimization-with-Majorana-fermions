import abc
from typing import List, Optional, Tuple

import numpy as np


class GraphInstance(abc.ABC):
    """Abstract base class for weighted MaxCut graph instances with i.i.d. ``U(0, 1)`` edge weights.

    :param n_nodes: Number of graph nodes.
    :param seed: Seed selecting the instance (topology randomness, where any, and edge weights).
    """

    NAME: str = ""

    def __init__(self, n_nodes: int, seed: int = 0) -> None:
        self._n_nodes = n_nodes
        self._seed = seed
        self._sorted_edges: Optional[List[Tuple[int, int]]] = None
        self._cached_adjacency: Optional[np.ndarray] = None

    @abc.abstractmethod
    def _edges(self) -> List[Tuple[int, int]]:
        """Enumerate the edges of the graph.

        :return: The edge list as ``(i, j)`` pairs with ``i < j``, in any order.
        :rtype: List[Tuple[int, int]]
        """
        raise NotImplementedError

    def _edge_list(self) -> List[Tuple[int, int]]:
        """Return the sorted edge list, computing and caching it on first call.

        :return: The edges sorted lexicographically.
        :rtype: List[Tuple[int, int]]
        """
        if self._sorted_edges is None:
            self._sorted_edges = sorted(self._edges())
        return self._sorted_edges

    def _build_adjacency(self) -> np.ndarray:
        """Draw the symmetric ``U(0, 1)``-weighted adjacency in sorted edge order.

        :return: The ``n_nodes x n_nodes`` symmetric, zero-diagonal adjacency.
        :rtype: numpy.ndarray
        """
        sorted_edges = self._edge_list()
        rng = np.random.RandomState(self._seed)
        weights = rng.uniform(0.0, 1.0, size=len(sorted_edges))
        adjacency = np.zeros((self._n_nodes, self._n_nodes), dtype=np.float64)
        for (node_a, node_b), weight in zip(sorted_edges, weights):
            adjacency[node_a, node_b] = weight
            adjacency[node_b, node_a] = weight
        return adjacency

    @property
    def adjacency(self) -> np.ndarray:
        """The weighted adjacency matrix, built lazily and cached.

        :return: The ``n_nodes x n_nodes`` symmetric, zero-diagonal ``float64`` adjacency.
        :rtype: numpy.ndarray
        """
        if self._cached_adjacency is None:
            self._cached_adjacency = self._build_adjacency()
        return self._cached_adjacency

    @property
    def edges(self) -> List[Tuple[int, int]]:
        """The unweighted edge list, sorted, without building the adjacency.

        :return: The ``(i, j)`` pairs with ``i < j``, sorted lexicographically.
        :rtype: List[Tuple[int, int]]
        """
        return list(self._edge_list())

    @property
    def n_nodes(self) -> int:
        """The number of graph nodes.

        :return: The node count.
        :rtype: int
        """
        return self._n_nodes

    @property
    def n_edges(self) -> int:
        """The number of graph edges.

        :return: The edge count.
        :rtype: int
        """
        return len(self._edge_list())

    @property
    def seed(self) -> int:
        """The seed selecting the instance.

        :return: The seed.
        :rtype: int
        """
        return self._seed

    @property
    def total_weight(self) -> float:
        """The total edge weight ``sum_{i<j} W_ij``.

        :return: The summed upper-triangle weight.
        :rtype: float
        """
        return 0.5 * float(self.adjacency.sum())
