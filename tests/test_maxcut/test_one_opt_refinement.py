import numpy as np
import pytest

from majorana_optimization.maxcut import DenseMaxCutInstance, OneOptRefinement
from tests.configs import ABSOLUTE_TOLERANCE


class TestOneOptRefinement:
    @staticmethod
    def _brute_force_energy(adjacency: np.ndarray) -> float:
        """Lowest ``0.5 s^T W s`` over every assignment, for graphs small enough to enumerate."""
        n_nodes = adjacency.shape[0]
        best = np.inf
        for mask in range(2**n_nodes):
            spins = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(n_nodes)])
            best = min(best, 0.5 * float(spins @ adjacency @ spins))
        return best

    def test_energy_matches_the_pairwise_sum(self):
        adjacency = DenseMaxCutInstance(7, 0).adjacency
        spins = np.sign(np.random.RandomState(0).standard_normal(7))
        expected = sum(adjacency[i, j] * spins[i] * spins[j] for i in range(7) for j in range(7) if i != j) * 0.5
        assert OneOptRefinement.energy(adjacency, spins) == pytest.approx(expected, abs=ABSOLUTE_TOLERANCE)

    def test_never_increases_the_energy(self):
        adjacency = DenseMaxCutInstance(24, 3).adjacency
        rng = np.random.RandomState(7)
        refinement = OneOptRefinement()
        for _ in range(10):
            spins = np.sign(rng.standard_normal(24))
            before = OneOptRefinement.energy(adjacency, spins)
            _, after, _ = refinement.refine(adjacency, spins)
            assert after <= before + ABSOLUTE_TOLERANCE

    def test_returned_energy_matches_the_returned_spins(self):
        adjacency = DenseMaxCutInstance(40, 1).adjacency
        spins = np.sign(np.random.RandomState(11).standard_normal(40))
        refined, energy, n_flips = OneOptRefinement().refine(adjacency, spins)
        assert n_flips > 0
        assert energy == pytest.approx(OneOptRefinement.energy(adjacency, refined), abs=1e-9)

    def test_output_is_a_valid_assignment(self):
        adjacency = DenseMaxCutInstance(16, 2).adjacency
        spins = np.sign(np.random.RandomState(5).standard_normal(16))
        refined, _, _ = OneOptRefinement().refine(adjacency, spins)
        assert set(np.unique(refined)) <= {-1.0, 1.0}
        assert refined.shape == spins.shape

    def test_no_single_flip_improves_the_result(self):
        adjacency = DenseMaxCutInstance(30, 4).adjacency
        spins = np.sign(np.random.RandomState(9).standard_normal(30))
        refined, energy, _ = OneOptRefinement().refine(adjacency, spins)
        for index in range(30):
            flipped = refined.copy()
            flipped[index] = -flipped[index]
            assert OneOptRefinement.energy(adjacency, flipped) >= energy - ABSOLUTE_TOLERANCE

    def test_idempotent(self):
        adjacency = DenseMaxCutInstance(20, 6).adjacency
        spins = np.sign(np.random.RandomState(2).standard_normal(20))
        refinement = OneOptRefinement()
        refined, energy, _ = refinement.refine(adjacency, spins)
        again, again_energy, n_flips = refinement.refine(adjacency, refined)
        assert n_flips == 0
        assert again_energy == pytest.approx(energy, abs=1e-9)
        assert np.array_equal(again, refined)

    def test_does_not_mutate_the_input(self):
        adjacency = DenseMaxCutInstance(12, 0).adjacency
        spins = np.sign(np.random.RandomState(3).standard_normal(12))
        original = spins.copy()
        OneOptRefinement().refine(adjacency, spins)
        assert np.array_equal(spins, original)

    def test_reaches_the_optimum_on_a_graph_it_cannot_get_stuck_on(self):
        adjacency = np.zeros((8, 8))
        for i in range(4):
            for j in range(4, 8):
                adjacency[i, j] = adjacency[j, i] = 1.0
        spins = np.ones(8)
        _, energy, _ = OneOptRefinement().refine(adjacency, spins)
        assert energy == pytest.approx(self._brute_force_energy(adjacency), abs=ABSOLUTE_TOLERANCE)

    def test_flip_cap_is_respected(self):
        adjacency = DenseMaxCutInstance(30, 8).adjacency
        spins = np.sign(np.random.RandomState(1).standard_normal(30))
        _, _, n_flips = OneOptRefinement(max_flips=3).refine(adjacency, spins)
        assert n_flips == 3

    def test_empty_graph(self):
        refined, energy, n_flips = OneOptRefinement().refine(np.zeros((0, 0)), np.zeros(0))
        assert refined.size == 0 and energy == 0.0 and n_flips == 0

    def test_scale_invariance_of_the_threshold(self):
        adjacency = DenseMaxCutInstance(18, 5).adjacency
        spins = np.sign(np.random.RandomState(4).standard_normal(18))
        refinement = OneOptRefinement()
        small, _, small_flips = refinement.refine(adjacency * 1e-8, spins)
        large, _, large_flips = refinement.refine(adjacency * 1e8, spins)
        assert small_flips == large_flips
        assert np.array_equal(small, large)
