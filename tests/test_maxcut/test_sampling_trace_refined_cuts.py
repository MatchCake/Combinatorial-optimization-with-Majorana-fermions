import numpy as np

from majorana_optimization.maxcut.sampling_trace import SamplingTrace


class TestSamplingTraceRefinedCuts:
    """The sampled budget ladder, 1-opt refined, recorded in both the raw and the refined regime."""

    WEIGHTS = np.array([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])

    @classmethod
    def _total_weight(cls) -> float:
        """:return: ``0.5 * W.sum()``, the convention every cut in this package is scored against.
        :rtype: float
        """
        return 0.5 * float(cls.WEIGHTS.sum())

    def test_a_refined_checkpoint_is_never_worse_than_its_raw_one(self) -> None:
        trace = SamplingTrace([1, 2], n_qubits=4)
        trace.observe([0.0], np.array([[0, 0, 0, 0]]))
        trace.observe([2.0], np.array([[0, 1, 1, 0]]))

        raw, refined = trace.cuts(), trace.refined_cuts(self.WEIGHTS, self._total_weight())
        assert set(refined) == set(raw)
        assert all(refined[point] >= raw[point] - 1e-9 for point in raw)
        assert refined[1] > raw[1]

    def test_the_bits_are_mapped_into_the_spin_convention(self) -> None:
        """0/1 bits in, ``+-1`` spins to the refiner, and the refined optimum is the true optimum."""
        trace = SamplingTrace([1], n_qubits=4)
        trace.observe([0.0], np.array([[0, 0, 0, 0]]))
        refined = trace.refined_cuts(self.WEIGHTS, self._total_weight())
        assert refined[1] == 4.0

    def test_no_bitstrings_means_no_refined_ladder(self) -> None:
        trace = SamplingTrace([1], n_qubits=2)
        trace.observe([1.0], None)
        assert trace.cuts() == {1: 1.0}
        assert trace.refined_cuts(np.array([[0.0, 1.0], [1.0, 0.0]]), 1.0) == {}

    def test_a_checkpoint_beyond_the_shots_taken_is_absent(self) -> None:
        trace = SamplingTrace([1, 1024], n_qubits=4)
        trace.observe([2.0], np.array([[0, 1, 1, 0]]))
        assert 1024 not in trace.refined_cuts(self.WEIGHTS, self._total_weight())

    def test_repeated_winners_are_refined_once(self) -> None:
        """De-duplication by winning assignment, which is what makes the ladder affordable."""
        calls = {"n": 0}
        from majorana_optimization.maxcut import one_opt_refinement

        real = one_opt_refinement.OneOptRefinement.refine

        def counting(self, adjacency, spins):
            calls["n"] += 1
            return real(self, adjacency, spins)

        one_opt_refinement.OneOptRefinement.refine = counting
        try:
            trace = SamplingTrace([1, 2, 3], n_qubits=4)
            for _ in range(3):
                trace.observe([2.0], np.array([[0, 1, 1, 0]]))
            refined = trace.refined_cuts(self.WEIGHTS, self._total_weight())
        finally:
            one_opt_refinement.OneOptRefinement.refine = real

        assert len(refined) == 3
        assert calls["n"] == 1, f"one distinct assignment must cost one local search, not {calls['n']}"
