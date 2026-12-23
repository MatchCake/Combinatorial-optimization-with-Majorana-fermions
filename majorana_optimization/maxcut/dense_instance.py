import numpy as np


class DenseMaxCutInstance:
    """A dense random MaxCut instance: a complete graph with i.i.d. ``U(0, 1)`` edge weights.

    :param n_nodes: Number of graph nodes.
    :param seed: Seed selecting the instance.
    """

    def __init__(self, n_nodes: int, seed: int) -> None:
        self.n_nodes = n_nodes
        self.seed = seed
        self._adjacency = self._build()

    def _build(self) -> np.ndarray:
        """Draw the symmetric ``U(0, 1)`` complete-graph adjacency.

        :return: The ``n_nodes x n_nodes`` symmetric, zero-diagonal adjacency.
        :rtype: numpy.ndarray
        """
        rng = np.random.RandomState(self.seed)
        upper_indices = np.triu_indices(self.n_nodes, k=1)
        weights = rng.uniform(0.0, 1.0, size=upper_indices[0].size)
        adjacency = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float64)
        adjacency[upper_indices] = weights
        adjacency += adjacency.T
        return adjacency

    @property
    def adjacency(self) -> np.ndarray:
        """The dense weighted adjacency matrix.

        :return: The ``n_nodes x n_nodes`` adjacency.
        :rtype: numpy.ndarray
        """
        return self._adjacency

    @property
    def total_weight(self) -> float:
        """The total edge weight ``sum_{i<j} W_ij``.

        :return: The summed upper-triangle weight.
        :rtype: float
        """
        return 0.5 * float(self._adjacency.sum())
