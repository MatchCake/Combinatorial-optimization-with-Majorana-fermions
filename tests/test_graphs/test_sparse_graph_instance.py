import numpy as np
import pytest

from majorana_optimization.graphs import SparseGraphInstance


class TestSparseGraphInstance:
    def test_odd_node_degree_product_raises(self):
        with pytest.raises(ValueError, match="must be even"):
            SparseGraphInstance(5, seed=0, degree=3)

    def test_deterministic_per_seed(self):
        first = SparseGraphInstance(10, seed=4).adjacency
        second = SparseGraphInstance(10, seed=4).adjacency
        np.testing.assert_array_equal(first, second)

    def test_distinct_seeds_differ(self):
        assert not np.array_equal(SparseGraphInstance(10, seed=0).adjacency, SparseGraphInstance(10, seed=1).adjacency)
