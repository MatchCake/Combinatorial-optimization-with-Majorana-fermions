from typing import List, Optional, Tuple

from majorana_optimization.graphs.graph_instance import GraphInstance


class CycleGraphInstance(GraphInstance):
    """A cycle graph ``0 - 1 - ... - (n_nodes - 1) - 0`` with i.i.d. ``U(0, 1)`` edge weights.

    :param n_nodes: Number of graph nodes.
    :param seed: Seed selecting the instance (edge weights only, the topology is fixed).
    """

    NAME: str = "cycle"

    def _edges(self) -> List[Tuple[int, int]]:
        """Enumerate the path edges ``(i, i + 1)`` plus the wrap-around edge ``(0, n_nodes - 1)``.

        :return: The ``n_nodes`` cycle edges (``n_nodes - 1`` for ``n_nodes = 2``).
        :rtype: List[Tuple[int, int]]
        """
        edges = [(node, node + 1) for node in range(self._n_nodes - 1)]
        if self._n_nodes >= 3:
            edges.append((0, self._n_nodes - 1))
        return edges


class PathGraphInstance(GraphInstance):
    """A path graph ``0 - 1 - ... - (n_nodes - 1)`` with i.i.d. ``U(0, 1)`` edge weights.

    :param n_nodes: Number of graph nodes.
    :param seed: Seed selecting the instance (edge weights only, the topology is fixed).
    """

    NAME: str = "path"

    def _edges(self) -> List[Tuple[int, int]]:
        """Enumerate the path edges ``(i, i + 1)``.

        :return: The ``n_nodes - 1`` path edges.
        :rtype: List[Tuple[int, int]]
        """
        return [(node, node + 1) for node in range(self._n_nodes - 1)]


class NewmanWattsGraphInstance(GraphInstance):
    """A Newman-Watts graph (a cycle with added long-range shortcuts) with i.i.d. ``U(0, 1)`` edge weights.

    :param n_nodes: Number of graph nodes.
    :param seed: Seed selecting the instance (shortcut placement and edge weights).
    :param mean_degree: Number of nearest ring neighbours each node connects to (the surviving backbone).
    :param rewiring_probability: Probability of adding a shortcut per ring edge.
    """

    NAME: str = "newman_watts"

    def __init__(
        self,
        n_nodes: int,
        seed: int = 0,
        mean_degree: int = 2,
        rewiring_probability: float = 0.1,
        shortcut_density: Optional[float] = None,
    ) -> None:
        """:param n_nodes: number of graph nodes.
        :param seed: seed selecting the instance (shortcut placement and edge weights).
        :param mean_degree: number of nearest ring neighbours each node connects to (the backbone).
        :param rewiring_probability: fixed shortcut-addition probability per ring edge.
        :param shortcut_density: when given, overrides ``rewiring_probability`` with ``c / n_nodes`` for ``c =
            shortcut_density``.
        """
        super().__init__(n_nodes=n_nodes, seed=seed)
        self._mean_degree = mean_degree
        self._shortcut_density = shortcut_density
        self._rewiring_probability = (
            shortcut_density / n_nodes if shortcut_density is not None else rewiring_probability
        )

    def _edges(self) -> List[Tuple[int, int]]:
        """Enumerate the Newman-Watts edges, normalized to ``(i, j)`` with ``i < j``.

        :return: The edges of the cycle backbone plus the added shortcuts.
        :rtype: List[Tuple[int, int]]
        """
        import networkx

        graph = networkx.newman_watts_strogatz_graph(
            self._n_nodes,
            k=self._mean_degree,
            p=self._rewiring_probability,
            seed=self._seed,
        )
        return [(min(node_a, node_b), max(node_a, node_b)) for node_a, node_b in graph.edges()]

    @property
    def mean_degree(self) -> int:
        """The number of nearest ring neighbours each node connects to (the surviving backbone).

        :return: The ring degree.
        :rtype: int
        """
        return self._mean_degree

    @property
    def n_shortcut_edges(self) -> int:
        """The number of long-range shortcut edges added on top of the ring backbone.

        :return: The shortcut edge count.
        :rtype: int
        """
        half_degree = self._mean_degree // 2
        n_shortcuts = 0
        for node_a, node_b in self._edge_list():
            separation = node_b - node_a
            ring_distance = min(separation, self._n_nodes - separation)
            if ring_distance > half_degree:
                n_shortcuts += 1
        return n_shortcuts

    @property
    def rewiring_probability(self) -> float:
        """The probability of adding a shortcut per ring edge.

        :return: The shortcut-addition probability.
        :rtype: float
        """
        return self._rewiring_probability
