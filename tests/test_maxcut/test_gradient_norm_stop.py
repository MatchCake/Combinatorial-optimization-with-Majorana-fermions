from majorana_optimization.maxcut import GradientNormStop


class TestGradientNormStop:
    def test_does_not_fire_on_the_first_step(self):
        stop = GradientNormStop(tolerance=1e-4)
        assert stop.should_stop(10.0) is False
        assert stop.initial_norm == 10.0

    def test_fires_once_the_norm_falls_to_the_tolerance(self):
        stop = GradientNormStop(tolerance=1e-2)
        stop.should_stop(10.0)
        assert stop.should_stop(0.2) is False
        assert stop.should_stop(0.1) is True

    def test_is_relative_so_rescaling_the_problem_changes_nothing(self):
        small, large = GradientNormStop(tolerance=1e-3), GradientNormStop(tolerance=1e-3)
        norms = [7.0, 3.0, 0.5, 0.006, 0.004]
        small_calls = [small.should_stop(value * 1e-9) for value in norms]
        large_calls = [large.should_stop(value * 1e9) for value in norms]
        assert small_calls == large_calls
        assert small_calls[-1] is True

    def test_zero_tolerance_never_fires(self):
        stop = GradientNormStop(tolerance=0.0)
        assert stop.should_stop(1.0) is False
        assert stop.should_stop(0.0) is False
        assert stop.converged is False

    def test_a_trajectory_that_starts_stationary_is_already_converged(self):
        stop = GradientNormStop(tolerance=1e-4)
        assert stop.should_stop(0.0) is True

    def test_counts_every_step_it_saw(self):
        stop = GradientNormStop(tolerance=1e-6)
        for value in (5.0, 4.0, 3.0, 2.0):
            stop.should_stop(value)
        assert stop.n_steps == 4

    def test_converged_tracks_the_last_verdict(self):
        stop = GradientNormStop(tolerance=1e-1)
        stop.should_stop(1.0)
        assert stop.converged is False
        stop.should_stop(0.05)
        assert stop.converged is True
