from majorana_optimization.maxcut import MaxCutSolution


class TestMaxCutSolution:
    def test_as_dict_has_all_fields(self):
        solution = MaxCutSolution(
            method="GW",
            n_nodes=8,
            seed=1,
            energy_per_node=-1.0,
            eps_per_node=-1.0,
            cut_size=5.0,
            wall_time=0.3,
        )
        record = solution.as_dict()
        assert record == {
            "method": "GW",
            "n_nodes": 8,
            "seed": 1,
            "energy_per_node": -1.0,
            "eps_per_node": -1.0,
            "cut_size": 5.0,
            "wall_time": 0.3,
            "eps_per_node_1opt": None,
            "cut_size_1opt": None,
            "n_1opt_flips": None,
            "diagnostics": None,
        }

    def test_as_dict_carries_the_refined_cut_and_diagnostics(self):
        solution = MaxCutSolution(
            method="GW",
            n_nodes=8,
            seed=1,
            energy_per_node=-1.0,
            eps_per_node=-1.0,
            cut_size=5.0,
            wall_time=0.3,
            eps_per_node_1opt=-1.25,
            cut_size_1opt=6.0,
            n_1opt_flips=2,
            diagnostics={"sdp_bound_per_node": -2.0},
        )
        record = solution.as_dict()
        assert record["eps_per_node"] == -1.0 and record["cut_size"] == 5.0
        assert record["eps_per_node_1opt"] == -1.25
        assert record["cut_size_1opt"] == 6.0
        assert record["n_1opt_flips"] == 2
        assert record["diagnostics"] == {"sdp_bound_per_node": -2.0}
