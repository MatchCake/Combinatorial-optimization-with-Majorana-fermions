import numpy as np

from majorana_optimization.maxcut import DenseMaxCutInstance
from tests.configs import ABSOLUTE_TOLERANCE


class TestDenseMaxCutInstance:
    def test_symmetric_zero_diagonal(self):
        adjacency = DenseMaxCutInstance(7, 0).adjacency
        np.testing.assert_allclose(adjacency, adjacency.T, atol=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(np.diag(adjacency), 0.0, atol=ABSOLUTE_TOLERANCE)

    def test_weights_in_unit_interval(self):
        adjacency = DenseMaxCutInstance(20, 3).adjacency
        upper = adjacency[np.triu_indices(20, k=1)]
        assert upper.min() >= 0.0
        assert upper.max() <= 1.0

    def test_deterministic_per_seed(self):
        first = DenseMaxCutInstance(10, 5).adjacency
        second = DenseMaxCutInstance(10, 5).adjacency
        np.testing.assert_array_equal(first, second)

    def test_distinct_seeds_differ(self):
        assert not np.array_equal(DenseMaxCutInstance(10, 0).adjacency, DenseMaxCutInstance(10, 1).adjacency)

    def test_total_weight(self):
        instance = DenseMaxCutInstance(8, 2)
        np.testing.assert_allclose(instance.total_weight, 0.5 * instance.adjacency.sum(), atol=ABSOLUTE_TOLERANCE)
