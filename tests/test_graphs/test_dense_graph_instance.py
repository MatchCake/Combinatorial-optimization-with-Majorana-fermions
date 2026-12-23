import numpy as np

from majorana_optimization.graphs import DenseGraphInstance
from majorana_optimization.maxcut import DenseMaxCutInstance


class TestDenseGraphInstance:
    def test_edge_count(self):
        assert DenseGraphInstance(5, seed=0).n_edges == 10

    def test_matches_dense_maxcut_instance_exactly(self):
        for n_nodes, seed in [(2, 0), (5, 0), (5, 7), (8, 3), (12, 42)]:
            graph_adjacency = DenseGraphInstance(n_nodes, seed=seed).adjacency
            maxcut_adjacency = DenseMaxCutInstance(n_nodes, seed).adjacency
            np.testing.assert_array_equal(graph_adjacency, maxcut_adjacency)

    def test_deterministic_per_seed(self):
        first = DenseGraphInstance(7, seed=4).adjacency
        second = DenseGraphInstance(7, seed=4).adjacency
        np.testing.assert_array_equal(first, second)

    def test_distinct_seeds_differ(self):
        assert not np.array_equal(DenseGraphInstance(7, seed=0).adjacency, DenseGraphInstance(7, seed=1).adjacency)
