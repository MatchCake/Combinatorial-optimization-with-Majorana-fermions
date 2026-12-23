from typing import List, Tuple

from majorana_optimization.graphs.graph_instance import GraphInstance


class DenseGraphInstance(GraphInstance):
    """A complete graph with i.i.d. ``U(0, 1)`` edge weights.

    :param n_nodes: Number of graph nodes.
    :param seed: Seed selecting the instance (edge weights only, the topology is fixed).
    """

    NAME: str = "dense"

    def _edges(self) -> List[Tuple[int, int]]:
        """Enumerate all ``n_nodes * (n_nodes - 1) / 2`` complete-graph edges.

        :return: Every pair ``(i, j)`` with ``i < j``.
        :rtype: List[Tuple[int, int]]
        """
        return [(node_a, node_b) for node_a in range(self._n_nodes) for node_b in range(node_a + 1, self._n_nodes)]
