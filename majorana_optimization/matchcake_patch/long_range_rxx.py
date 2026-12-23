from typing import Sequence

import numpy as np
import pennylane as qml
from pennylane.operation import Operation
from pennylane.wires import Wires


class LongRangeRxx(Operation):
    """The bare two-qubit rotation ``exp(-i theta/2 X_i X_j)`` at arbitrary wire distance."""

    num_params = 1
    num_wires = 2
    par_domain = "R"

    @staticmethod
    def compute_matrix(theta: "qml.typing.TensorLike") -> np.ndarray:
        """The dense unitary, identical to ``qml.IsingXX``.

        :param theta: the rotation angle.
        :return: the ``4 x 4`` unitary.
        :rtype: numpy.ndarray
        """
        return qml.IsingXX.compute_matrix(theta)

    def __init__(self, theta: "qml.typing.TensorLike", wires: Sequence[int], id: str = None) -> None:
        """:param theta: the rotation angle of ``exp(-i theta/2 X_i X_j)``.
        :param wires: the two target wires ``(i, j)``, any distance apart.
        :param id: optional PennyLane operation id.
        """
        super().__init__(theta, wires=Wires(wires), id=id)

    def compute_decomposition(self, *params: "qml.typing.TensorLike", **hyperparameters: object) -> list:
        """The statevector decomposition (a single ``qml.IsingXX``), so exact devices can execute the op.

        :param params: the operation parameters (the angle).
        :param hyperparameters: unused.
        :return: the decomposition.
        :rtype: list
        """
        return [qml.IsingXX(self.parameters[0], wires=self.wires)]

    @property
    def theta(self) -> "qml.typing.TensorLike":
        """:return: the rotation angle."""
        return self.parameters[0]
