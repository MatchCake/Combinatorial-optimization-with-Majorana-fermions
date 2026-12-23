import numpy as np
import pytest

from majorana_optimization.graphs import ChordalCycleGraphInstance
from tests.configs import ABSOLUTE_TOLERANCE


class TestChordalCycleGraphInstance:
    """A cycle plus exactly ``n_chords`` chords."""

    def test_edge_count_is_the_cycle_plus_the_chords(self):
        for n_chords in range(0, 6):
            instance = ChordalCycleGraphInstance(8, seed=1, n_chords=n_chords)
            assert instance.n_edges == 8 + n_chords
            assert instance.n_chords == n_chords

    def test_the_backbone_is_always_the_full_cycle(self):
        instance = ChordalCycleGraphInstance(9, seed=5, n_chords=4)
        adjacency = instance.adjacency
        for node in range(9):
            assert adjacency[node, (node + 1) % 9] > 0.0

    def test_chord_count_of_the_built_graph_matches_the_request(self):
        for n_nodes in (5, 7, 10):
            for n_chords in range(0, ChordalCycleGraphInstance.max_chords(n_nodes) + 1):
                instance = ChordalCycleGraphInstance(n_nodes, seed=2, n_chords=n_chords)
                adjacency = instance.adjacency
                counted = 0
                for node_a in range(n_nodes):
                    for node_b in range(node_a + 1, n_nodes):
                        separation = node_b - node_a
                        if adjacency[node_a, node_b] > 0.0 and min(separation, n_nodes - separation) > 1:
                            counted += 1
                assert counted == n_chords, (n_nodes, n_chords)

    def test_construction_is_nested_in_the_chord_count(self):
        n_nodes, seed = 9, 3
        previous_edges = None
        for n_chords in range(0, ChordalCycleGraphInstance.max_chords(n_nodes) + 1):
            instance = ChordalCycleGraphInstance(n_nodes, seed=seed, n_chords=n_chords)
            edges = {tuple(edge) for edge in np.argwhere(np.triu(instance.adjacency) > 0.0)}
            if previous_edges is not None:
                assert previous_edges < edges
                assert len(edges - previous_edges) == 1
            previous_edges = edges

    def test_shared_edges_keep_their_weights_across_the_chord_count(self):
        n_nodes, seed = 9, 3
        base = ChordalCycleGraphInstance(n_nodes, seed=seed, n_chords=2).adjacency
        extended = ChordalCycleGraphInstance(n_nodes, seed=seed, n_chords=3).adjacency
        shared = base > 0.0
        np.testing.assert_allclose(extended[shared], base[shared], atol=ABSOLUTE_TOLERANCE)

    def test_zero_chords_is_exactly_the_cycle(self):
        instance = ChordalCycleGraphInstance(7, seed=0, n_chords=0)
        adjacency = instance.adjacency
        assert instance.n_edges == 7
        expected = [(node, node + 1) for node in range(6)] + [(0, 6)]
        assert {tuple(edge) for edge in np.argwhere(np.triu(adjacency) > 0.0)} == set(expected)

    def test_deterministic_per_seed(self):
        first = ChordalCycleGraphInstance(10, seed=4, n_chords=3).adjacency
        second = ChordalCycleGraphInstance(10, seed=4, n_chords=3).adjacency
        np.testing.assert_array_equal(first, second)

    def test_distinct_seeds_place_distinct_chords(self):
        first = ChordalCycleGraphInstance(10, seed=0, n_chords=3)
        second = ChordalCycleGraphInstance(10, seed=1, n_chords=3)
        assert set(first.chords) != set(second.chords)

    def test_max_chords(self):
        assert ChordalCycleGraphInstance.max_chords(3) == 0
        assert ChordalCycleGraphInstance.max_chords(4) == 2
        assert ChordalCycleGraphInstance.max_chords(5) == 5
        assert ChordalCycleGraphInstance.max_chords(10) == 10 * 9 // 2 - 10

    def test_rejects_an_impossible_request(self):
        with pytest.raises(ValueError, match="n_chords must lie in"):
            ChordalCycleGraphInstance(5, seed=0, n_chords=6)
        with pytest.raises(ValueError, match="n_chords must lie in"):
            ChordalCycleGraphInstance(5, seed=0, n_chords=-1)
        with pytest.raises(ValueError, match="at least 3 nodes"):
            ChordalCycleGraphInstance(2, seed=0, n_chords=0)
