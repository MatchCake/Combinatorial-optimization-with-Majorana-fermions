import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402

from majorana_optimization.matchcake_patch import LongRangeRxx  # noqa: E402
from tests.configs import ABSOLUTE_TOLERANCE  # noqa: E402


class TestLongRangeRxx:
    def test_matrix_matches_ising_xx(self):
        for theta in (0.0, 0.3, -1.2, np.pi):
            np.testing.assert_allclose(
                LongRangeRxx.compute_matrix(theta),
                qml.IsingXX.compute_matrix(theta),
                atol=ABSOLUTE_TOLERANCE,
            )

    def test_decomposition_is_a_single_ising_xx(self):
        operation = LongRangeRxx(0.7, wires=[0, 3])
        decomposition = operation.compute_decomposition()
        assert len(decomposition) == 1
        assert isinstance(decomposition[0], qml.IsingXX)
        assert list(decomposition[0].wires) == [0, 3]
        np.testing.assert_allclose(decomposition[0].parameters[0], 0.7, atol=ABSOLUTE_TOLERANCE)

    def test_theta_property(self):
        operation = LongRangeRxx(0.25, wires=[1, 4])
        np.testing.assert_allclose(operation.theta, 0.25, atol=ABSOLUTE_TOLERANCE)
