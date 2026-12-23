from typing import Sequence

import numpy as np

from majorana_optimization.qaoa_models import ExactMaxCut
from tests.configs import ABSOLUTE_TOLERANCE


def _random_adjacency(n_nodes: int, seed: int) -> np.ndarray:
    """Dense random weighted adjacency matrix (zero diagonal, symmetric).

    :param n_nodes: Number of nodes.
    :param seed: Seed of the ``np.random.RandomState`` drawing the weights.
    :return: The symmetric ``(n_nodes, n_nodes)`` adjacency matrix.
    :rtype: np.ndarray
    """
    rng = np.random.RandomState(seed)
    upper = np.triu(rng.uniform(0.1, 1.0, size=(n_nodes, n_nodes)), 1)
    return upper + upper.T


def _cut_value(adjacency: np.ndarray, assignment: Sequence[int]) -> float:
    """Cut value of a sign assignment, summed edge by edge.

    :param adjacency: The symmetric adjacency matrix.
    :param assignment: The binary partition assignment, one bit per node.
    :return: The total weight of the edges crossing the partition.
    :rtype: float
    """
    n_nodes = adjacency.shape[0]
    total = 0.0
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if assignment[i] != assignment[j]:
                total += float(adjacency[i, j])
    return total


class TestExactMaxCut:
    """Brute-force MaxCut reference (:class:`~majorana_optimization.qaoa_models.utils.exact_max_cut.ExactMaxCut`), the
    denominator of every approximation ratio in the experiments.
    """

    def test_unit_square_cycle_has_max_cut_four(self) -> None:
        adjacency = np.zeros((4, 4))
        for i in range(4):
            j = (i + 1) % 4
            adjacency[i, j] = adjacency[j, i] = 1.0
        solver = ExactMaxCut(adjacency)
        np.testing.assert_allclose(float(solver.max_cut), 4.0, atol=ABSOLUTE_TOLERANCE)
        state = np.asarray(solver.max_cut_state)
        assert state[0] != state[1]
        assert state[1] != state[2]
        assert state[2] != state[3]

    def test_agrees_with_exhaustive_enumeration_on_random_instance(self) -> None:
        n_nodes = 6
        adjacency = _random_adjacency(n_nodes, 3)
        best = max(_cut_value(adjacency, [(index >> bit) & 1 for bit in range(n_nodes)]) for index in range(2**n_nodes))
        np.testing.assert_allclose(float(ExactMaxCut(adjacency).max_cut), best, atol=ABSOLUTE_TOLERANCE)

    def test_returned_cut_matches_returned_assignment(self) -> None:
        adjacency = _random_adjacency(6, 3)
        solver = ExactMaxCut(adjacency)
        np.testing.assert_allclose(
            float(solver.max_cut), _cut_value(adjacency, np.asarray(solver.max_cut_state)), atol=ABSOLUTE_TOLERANCE
        )
