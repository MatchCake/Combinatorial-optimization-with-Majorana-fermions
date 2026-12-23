import pytest

from majorana_optimization.maxcut import RoundingBudget


class TestRoundingBudget:
    def test_the_budget_is_spent_in_two_halves(self):
        calls = []

        def evaluate(count):
            calls.append(count)
            return len(calls), -float(len(calls))

        candidate, energy, spent, marginal = RoundingBudget(100).run(evaluate)
        assert calls == [50, 50]
        assert (candidate, energy, spent) == (2, -2.0, 100)
        assert marginal == pytest.approx(1.0)

    def test_a_single_rounding_is_one_call(self):
        calls = []

        def evaluate(count):
            calls.append(count)
            return "only", -1.0

        assert RoundingBudget(1).run(evaluate) == ("only", -1.0, 1, 1.0)
        assert calls == [1]

    def test_the_best_candidate_is_kept(self):
        energies = iter([-3.0, -1.0])
        candidate, energy, _, marginal = RoundingBudget(10).run(lambda count: (count, next(energies)))
        assert (candidate, energy, marginal) == (5, -3.0, 0.0)

    @pytest.mark.parametrize("spec", ["", "2x", "N^2.5", "10", 0, -5, 1.5, None, True])
    def test_anything_but_a_positive_int_is_rejected(self, spec):
        with pytest.raises(ValueError):
            RoundingBudget(spec)

    @pytest.mark.parametrize("n_roundings,expected", [(10_000_000, "1e7"), (2_500_000, "2.5e6"), (256, "256"), (1, "1")])
    def test_label(self, n_roundings, expected):
        assert RoundingBudget(n_roundings).label() == expected
