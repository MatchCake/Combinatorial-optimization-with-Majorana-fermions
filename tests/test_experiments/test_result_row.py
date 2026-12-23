import pytest

from majorana_optimization.experiments.result_row import ResultRow

EXPECTED_KEYS = {
    "graph",
    "graph_params",
    "n_nodes",
    "seed",
    "edge_list",
    "method",
    "n_layers",
    "n_iterations",
    "chi_threshold",
    "optimizer",
    "learning_rate",
    "readout",
    "n_shots",
    "n_round_hyperplanes",
    "angle_jitter",
    "method_params",
    "gamma",
    "beta",
    "energy",
    "H_per_N",
    "cut_sampling",
    "cut_rounding",
    "samples",
    "rounded_partition",
    "total_weight",
    "max_cut",
    "ground_energy",
    "ratio_cut",
    "ratio_energy",
    "one_opt",
    "wall_time",
    "chi_recorded",
    "n_pruned",
    "switched",
    "n_nonfinite_grad",
    "N",
    "eps_per_N",
    "ratio",
}


class TestResultRow:
    """The uniform per-(method, instance) result row and its derived-output fill-ins."""

    def test_empty_row_carries_every_key_at_none(self) -> None:
        row = ResultRow().to_dict()
        assert set(row) == EXPECTED_KEYS
        assert all(value is None for value in row.values())

    def test_derived_outputs_on_a_hand_example(self) -> None:
        row = ResultRow(n_nodes=4, total_weight=5.0, max_cut=3.0, energy=-0.5, cut_rounding=2.0).to_dict()
        assert row["N"] == 4
        assert row["ground_energy"] == pytest.approx(-1.0)
        assert row["H_per_N"] == pytest.approx(-0.125)
        assert row["ratio_cut"] == pytest.approx(2.0 / 3.0)
        assert row["ratio_energy"] == pytest.approx(0.5)
        assert row["eps_per_N"] == pytest.approx(0.25)
        assert row["ratio"] == pytest.approx(2.0 / 3.0)

    def test_sampling_cut_feeds_the_ratio_when_rounding_absent(self) -> None:
        row = ResultRow(n_nodes=2, total_weight=4.0, max_cut=4.0, cut_sampling=3.0).to_dict()
        assert row["ratio_cut"] == pytest.approx(0.75)
        assert row["eps_per_N"] == pytest.approx(-1.0)

    def test_explicit_values_are_not_overwritten(self) -> None:
        row = ResultRow(
            n_nodes=4,
            total_weight=5.0,
            max_cut=3.0,
            energy=-0.5,
            cut_rounding=2.0,
            ground_energy=-9.0,
            ratio_cut=0.1,
            ratio=0.2,
            eps_per_N=0.9,
            H_per_N=0.8,
        ).to_dict()
        assert row["ground_energy"] == -9.0
        assert row["ratio_cut"] == 0.1
        assert row["ratio"] == 0.2
        assert row["eps_per_N"] == 0.9
        assert row["H_per_N"] == 0.8

    def test_zero_max_cut_leaves_ratios_none(self) -> None:
        row = ResultRow(n_nodes=3, total_weight=0.0, max_cut=0.0, energy=0.0, cut_rounding=0.0).to_dict()
        assert row["ratio_cut"] is None and row["ratio"] is None
        assert row["ratio_energy"] is None
