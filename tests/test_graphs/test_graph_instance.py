from typing import List, Tuple

import numpy as np

from majorana_optimization.graphs import GraphInstance
from tests.configs import ABSOLUTE_TOLERANCE


class _ForwardTriangleGraphInstance(GraphInstance):
    """A triangle with a pendant node, edges enumerated in sorted order."""

    NAME = "forward_triangle"

    def _edges(self) -> List[Tuple[int, int]]:
        return [(0, 1), (0, 2), (1, 2), (2, 3)]


class _ReversedTriangleGraphInstance(GraphInstance):
    """The same graph as ``_ForwardTriangleGraphInstance`` with edges enumerated in reversed order."""

    NAME = "reversed_triangle"

    def _edges(self) -> List[Tuple[int, int]]:
        return [(2, 3), (1, 2), (0, 2), (0, 1)]


class TestGraphInstance:
    def test_symmetric_zero_diagonal(self):
        adjacency = _ForwardTriangleGraphInstance(4, seed=0).adjacency
        np.testing.assert_allclose(adjacency, adjacency.T, atol=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(np.diag(adjacency), 0.0, atol=ABSOLUTE_TOLERANCE)

    def test_dtype_is_float64(self):
        assert _ForwardTriangleGraphInstance(4, seed=0).adjacency.dtype == np.float64

    def test_weights_in_unit_interval(self):
        adjacency = _ForwardTriangleGraphInstance(4, seed=3).adjacency
        upper = adjacency[np.triu_indices(4, k=1)]
        assert upper.min() >= 0.0
        assert upper.max() <= 1.0

    def test_deterministic_per_seed(self):
        first = _ForwardTriangleGraphInstance(4, seed=5).adjacency
        second = _ForwardTriangleGraphInstance(4, seed=5).adjacency
        np.testing.assert_array_equal(first, second)

    def test_distinct_seeds_differ(self):
        first = _ForwardTriangleGraphInstance(4, seed=0).adjacency
        second = _ForwardTriangleGraphInstance(4, seed=1).adjacency
        assert not np.array_equal(first, second)

    def test_edges_are_sorted_whatever_the_enumeration_order(self):
        assert _ReversedTriangleGraphInstance(4, seed=0).edges == [(0, 1), (0, 2), (1, 2), (2, 3)]

    def test_edges_is_a_copy(self):
        instance = _ForwardTriangleGraphInstance(4, seed=0)
        instance.edges.append((0, 3))
        assert instance.n_edges == 4

    def test_n_nodes_and_n_edges(self):
        instance = _ForwardTriangleGraphInstance(4, seed=0)
        assert instance.n_nodes == 4
        assert instance.n_edges == 4

    def test_total_weight_matches_adjacency(self):
        instance = _ForwardTriangleGraphInstance(4, seed=2)
        np.testing.assert_allclose(instance.total_weight, 0.5 * instance.adjacency.sum(), atol=ABSOLUTE_TOLERANCE)

    def test_storage_order_independence(self):
        forward = _ForwardTriangleGraphInstance(4, seed=7).adjacency
        reversed_order = _ReversedTriangleGraphInstance(4, seed=7).adjacency
        np.testing.assert_array_equal(forward, reversed_order)
