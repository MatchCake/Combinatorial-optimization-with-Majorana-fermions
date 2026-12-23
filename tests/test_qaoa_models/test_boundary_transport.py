import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
from matchcake.operations import SptmCompZX  # noqa: E402
from matchcake.operations.single_particle_transition_matrices import (  # noqa: E402
    SingleParticleTransitionMatrixOperation,
)
from pennylane.wires import Wires  # noqa: E402

from majorana_optimization.qaoa_models.utils.boundary_transport import (
    adjacent_generator,
    boundary_ising_transport_ops,
    fswap_transport_ops,
    fswap_transport_sptm,
)
from tests.configs import ABSOLUTE_TOLERANCE  # noqa: E402

TRANSPORT_SPANS = (2, 3, 4, 5, 6, 7, 8, 9)
TRANSPORT_OFFSETS = (0, 1, 3, 7)


class TestBoundaryTransport:
    @staticmethod
    def _composed_sptm(ops: list, wires: range) -> np.ndarray:
        span = Wires(wires)
        total = None
        for op in ops:
            padded = SingleParticleTransitionMatrixOperation.from_operation(op).pad(span)
            matrix = np.real(np.asarray(qml.math.toarray(padded.matrix()))).astype(float)
            total = matrix if total is None else total @ matrix
        return total

    @staticmethod
    def _even_parity_gaussian_state(n: int) -> np.ndarray:
        rng = np.random.RandomState(1)
        device = qml.device("default.qubit", wires=n)

        @qml.qnode(device)
        def prep():
            qml.BasisState(np.zeros(n, dtype=int), wires=range(n))
            for _ in range(5):
                wire = rng.randint(n - 1)
                qml.IsingXX(rng.rand(), wires=[wire, wire + 1])
                qml.RZ(rng.rand(), wires=rng.randint(n))
            return qml.state()

        return np.asarray(prep())

    def test_adjacent_generator_table(self):
        assert adjacent_generator(("X", "X")) == ("Y", "Y", -1)
        assert adjacent_generator(("Y", "Y")) == ("X", "X", -1)
        assert adjacent_generator(("X", "Y")) == ("Y", "X", +1)
        assert adjacent_generator(("Y", "X")) == ("X", "Y", +1)

    def test_compiled_transport_matches_the_explicit_chain_sptm(self):
        for offset in TRANSPORT_OFFSETS:
            for span in TRANSPORT_SPANS:
                first, last = offset, offset + span
                touched_modes = range(first, last)
                for reverse in (False, True):
                    chain = self._composed_sptm(fswap_transport_ops(first, last, reverse=reverse), touched_modes)
                    compiled = self._composed_sptm(fswap_transport_sptm(first, last, reverse=reverse), touched_modes)
                    assert compiled.shape == (2 * span, 2 * span)
                    assert np.array_equal(chain, compiled), (first, last, reverse)
                    assert set(np.unique(chain).tolist()) <= {0.0, 1.0}
                    np.testing.assert_allclose(np.linalg.det(chain), 1.0, atol=ABSOLUTE_TOLERANCE)
                    np.testing.assert_allclose(chain @ chain.T, np.eye(2 * span), atol=ABSOLUTE_TOLERANCE)

    def test_compiled_transport_back_inverts_the_compiled_transport(self):
        for offset in TRANSPORT_OFFSETS:
            for span in TRANSPORT_SPANS:
                first, last = offset, offset + span
                touched_modes = range(first, last)
                forward = self._composed_sptm(fswap_transport_sptm(first, last), touched_modes)
                backward = self._composed_sptm(fswap_transport_sptm(first, last, reverse=True), touched_modes)
                assert np.array_equal(backward, forward.T)
                assert np.array_equal(forward @ backward, np.eye(2 * span))

    def test_compiled_transport_stops_one_mode_short_of_last(self):
        first, last = 0, 6
        compiled = fswap_transport_sptm(first, last)[0]
        assert compiled.wires.tolist() == [first, last - 1]
        assert np.shape(compiled.matrix()) == (2 * (last - first), 2 * (last - first))
        assert np.shape(SptmCompZX(wires=[first, last]).matrix()) == (2 * (last - first + 1),) * 2

    def test_compiled_transport_is_empty_on_a_span_with_nothing_to_transport(self):
        for first, last in ((3, 4), (3, 3)):
            assert fswap_transport_sptm(first, last) == []
            assert fswap_transport_ops(first, last) == []

    def test_compiled_and_chain_op_lists_are_the_same_gaussian_rotation(self):
        for n in (4, 6, 8):
            for span in ((0, n - 1), (0, n - 2), (1, n - 1)):
                touched_modes = range(span[0], span[1] + 1)
                for boundary_pair in (("X", "X"), ("Y", "Y")):
                    for phi in (0.4, 1.3, 2.7):
                        chain = boundary_ising_transport_ops(boundary_pair, phi, n, wires=span, compiled=False)
                        compiled = boundary_ising_transport_ops(boundary_pair, phi, n, wires=span, compiled=True)
                        np.testing.assert_allclose(
                            self._composed_sptm(compiled, touched_modes),
                            self._composed_sptm(chain, touched_modes),
                            atol=ABSOLUTE_TOLERANCE,
                        )

    def test_wrap_reproduces_direct_isingxx_on_even_sector(self):
        for n in (4, 5, 6):
            psi = self._even_parity_gaussian_state(n)
            device = qml.device("default.qubit", wires=n)

            def evolve(ops):
                @qml.qnode(device)
                def circuit():
                    qml.StatePrep(psi / np.linalg.norm(psi), wires=range(n))
                    for op in ops:
                        qml.apply(op)
                    return qml.state()

                return np.asarray(circuit())

            for phi in (0.4, 1.3, 2.7):
                transported = evolve(boundary_ising_transport_ops(("X", "X"), phi, n, compiled=False))
                direct = evolve([qml.IsingXX(phi, wires=[0, n - 1])])
                assert np.allclose(transported, direct, atol=1e-12)

    def test_compiled_transport_is_unsafe_on_a_dense_backend_even_at_span_two(self):
        span_two = fswap_transport_sptm(0, 2)[0]
        matrix = np.real(np.asarray(qml.math.toarray(span_two.matrix()))).astype(float)
        assert matrix.shape == (4, 4)
        pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]])
        np.testing.assert_allclose(matrix, np.kron(pauli_x, np.eye(2)), atol=ABSOLUTE_TOLERANCE)
        for span in (3, 4, 5):
            assert np.shape(fswap_transport_sptm(0, span)[0].matrix()) == (2 * span, 2 * span)

    def test_spans_shorter_than_two_modes_are_refused(self):
        for span_wires in ((0, 1), (3, 4), (0, 0), (2, 2)):
            for compiled in (True, False):
                with pytest.raises(ValueError, match="shorter than the two modes"):
                    boundary_ising_transport_ops(("X", "X"), 0.3, 6, wires=span_wires, compiled=compiled)

    def test_mixed_pairs_have_no_native_ising_gate(self):
        for boundary_pair in (("X", "Y"), ("Y", "X")):
            for compiled in (True, False):
                with pytest.raises(ValueError, match="no native Ising gate"):
                    boundary_ising_transport_ops(boundary_pair, 0.3, 6, compiled=compiled)
