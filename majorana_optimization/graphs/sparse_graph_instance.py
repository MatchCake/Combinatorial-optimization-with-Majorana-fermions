from typing import List, Tuple

from majorana_optimization.graphs.graph_instance import GraphInstance


class SparseGraphInstance(GraphInstance):
    """A random ``degree``-regular graph with i.i.d. ``U(0, 1)`` edge weights.

    :param n_nodes: Number of graph nodes.
    :param seed: Seed selecting the instance (topology and edge weights).
    :param degree: Degree of every node.
    :raises ValueError: If ``n_nodes * degree`` is odd, since no such regular graph exists.
    """

    NAME: str = "sparse"

    def __init__(self, n_nodes: int, seed: int = 0, degree: int = 3) -> None:
        if (n_nodes * degree) % 2 != 0:
            raise ValueError(
                f"No {degree}-regular graph on {n_nodes} nodes exists: n_nodes * degree must be even, "
                f"got {n_nodes} * {degree} = {n_nodes * degree}."
            )
        super().__init__(n_nodes=n_nodes, seed=seed)
        self._degree = degree

    def _edges(self) -> List[Tuple[int, int]]:
        """Enumerate the random regular graph edges, normalized to ``(i, j)`` with ``i < j``.

        :return: The ``n_nodes * degree / 2`` edges.
        :rtype: List[Tuple[int, int]]
        """
        import networkx

        graph = networkx.random_regular_graph(self._degree, self._n_nodes, seed=self._seed)
        return [(min(node_a, node_b), max(node_a, node_b)) for node_a, node_b in graph.edges()]

    @property
    def degree(self) -> int:
        """The degree of every node.

        :return: The regular degree.
        :rtype: int
        """
        return self._degree
