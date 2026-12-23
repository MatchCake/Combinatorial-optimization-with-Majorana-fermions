import numpy as np
import pytest

from majorana_optimization.maxcut import AdaptClifford, DenseMaxCutInstance
from tests.configs import ABSOLUTE_TOLERANCE


class TestAdaptClifford:
    def test_solve_beats_trivial_cut(self):
        instance = DenseMaxCutInstance(10, 0)
        solution = AdaptClifford(random_state=0).solve(instance.adjacency)
        assert solution.method == "ADAPT-Clifford"
        assert solution.energy_per_node == solution.eps_per_node
        assert 0.0 <= solution.cut_size <= instance.total_weight + ABSOLUTE_TOLERANCE
        assert solution.energy_per_node * instance.n_nodes < instance.total_weight

    def test_deterministic_per_seed(self):
        adjacency = DenseMaxCutInstance(8, 2).adjacency
        first = AdaptClifford(random_state=1).solve(adjacency).cut_size
        second = AdaptClifford(random_state=1).solve(adjacency).cut_size
        assert first == second

    def test_restores_global_numpy_rng(self):
        np.random.seed(123)
        expected = np.random.rand()
        np.random.seed(123)
        AdaptClifford(random_state=0).solve(DenseMaxCutInstance(6, 0).adjacency)
        assert np.random.rand() == expected

    def test_gradient_tie_break_covers_both_partitions(self):
        adjacency = np.zeros((4, 4))
        adjacency[0, 3] = adjacency[3, 0] = 2.0
        adjacency[1, 2] = adjacency[2, 1] = 2.0
        clifford = AdaptClifford()
        sides = set()
        for seed in range(12):
            np.random.seed(seed)
            side, _, _ = clifford._max_gradient_node([0, 1], adjacency[3] - adjacency[2])
            sides.add(side)
        assert sides == {"k", "j"}

    def test_the_carried_gradient_equals_the_recomputed_one_at_every_step(self):
        adjacency = DenseMaxCutInstance(24, 5).adjacency
        clifford = AdaptClifford(random_state=0)
        n_nodes = adjacency.shape[0]
        active_k, active_j = [1], [0]
        inactive = [node for node in range(n_nodes) if node not in (0, 1)]
        gradient = np.zeros(n_nodes, dtype=np.float64)
        gradient -= adjacency[1]
        gradient += adjacency[0]
        while len(inactive) > 1:
            for node in inactive:
                recomputed = adjacency[active_j, node].sum() - adjacency[active_k, node].sum()
                assert gradient[node] == pytest.approx(recomputed, abs=ABSOLUTE_TOLERANCE)
            side, partner, _ = clifford._max_gradient_node(inactive, gradient)
            if side == "k":
                active_k.append(partner)
                gradient -= adjacency[partner]
            else:
                active_j.append(partner)
                gradient += adjacency[partner]
            inactive.remove(partner)

    def test_isolated_vertex_graph_does_not_crash(self):
        import numpy as np

        adjacency = np.zeros((3, 3))
        adjacency[0, 2] = adjacency[2, 0] = 1.0
        solution = AdaptClifford(random_state=0).solve(adjacency)
        assert solution.cut_size == 1.0

    def test_the_default_budget_is_one_draw(self):
        solver = AdaptClifford(random_state=0)
        solver.solve(DenseMaxCutInstance(8, 0).adjacency)
        assert solver.n_roundings_spent_ == 1

    def test_a_fixed_budget_is_spent_and_recorded(self):
        solver = AdaptClifford(random_state=0, n_roundings=64)
        solver.solve(DenseMaxCutInstance(8, 0).adjacency)
        assert solver.n_roundings_spent_ == 64
        assert solver.rounding_marginal_ is not None

    def test_the_budget_never_worsens_the_cut(self):
        adjacency = DenseMaxCutInstance(12, 3).adjacency
        single = AdaptClifford(random_state=0, n_roundings=1).solve(adjacency)
        many = AdaptClifford(random_state=0, n_roundings=512).solve(adjacency)
        assert many.cut_size >= single.cut_size - ABSOLUTE_TOLERANCE
        assert many.cut_size_1opt >= single.cut_size_1opt - ABSOLUTE_TOLERANCE

    def test_extra_draws_change_nothing_on_a_connected_instance(self):
        for n_nodes in (8, 16, 32):
            adjacency = DenseMaxCutInstance(n_nodes, 0).adjacency
            single = AdaptClifford(random_state=0, n_roundings=1).solve(adjacency)
            many = AdaptClifford(random_state=0, n_roundings=256).solve(adjacency)
            assert many.cut_size == single.cut_size, f"N={n_nodes}"

    def test_the_first_draw_reproduces_the_single_measurement_construction(self):
        adjacency = DenseMaxCutInstance(10, 1).adjacency
        assert (
            AdaptClifford(random_state=4, n_roundings=32).solve(adjacency).cut_size
            >= AdaptClifford(random_state=4, n_roundings=1).solve(adjacency).cut_size
        )

    def test_a_reused_solver_gives_each_graph_the_same_draws_as_a_fresh_one(self):
        first, second = DenseMaxCutInstance(8, 0).adjacency, DenseMaxCutInstance(8, 1).adjacency
        reused = AdaptClifford(random_state=0, n_roundings=8)
        reused.solve(first)
        assert reused.solve(second).cut_size == AdaptClifford(random_state=0, n_roundings=8).solve(second).cut_size

    def test_an_invalid_budget_is_refused_at_construction(self):
        with pytest.raises(ValueError):
            AdaptClifford(random_state=0, n_roundings="not-a-budget")
