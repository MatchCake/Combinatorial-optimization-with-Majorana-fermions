import numpy as np
import scipy.sparse as sp


class JordanWigner:
    """Jordan-Wigner transform on a fixed number of fermionic modes."""

    _IDENTITY = sp.identity(2, format="csr", dtype=np.complex128)
    _PAULI = {
        "X": sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=np.complex128)),
        "Y": sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=np.complex128)),
        "Z": sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=np.complex128)),
    }

    def __init__(self, n_modes: int) -> None:
        """:param n_modes: number of fermionic modes (qubits) spanning the :math:`2^n` Hilbert space."""
        self._n_modes = n_modes

    @property
    def n_modes(self) -> int:
        """:return: number of modes."""
        return self._n_modes

    @property
    def dimension(self) -> int:
        """:return: Hilbert-space dimension :math:`2^n`."""
        return 2**self._n_modes

    def annihilation(self, mode: int) -> sp.csr_matrix:
        """Annihilation operator on ``mode`` carrying its Jordan-Wigner parity string.

        :param mode: index of the mode to annihilate.
        :return: the operator as a sparse matrix.
        :rtype: scipy.sparse.csr_matrix
        """
        dim = self.dimension
        states = np.arange(dim)
        occupied = (states >> mode) & 1 == 1
        source = states[occupied]
        target = source & ~(1 << mode)
        parity = np.array([bin(value & ((1 << mode) - 1)).count("1") for value in source]) & 1
        sign = (1 - 2 * parity).astype(np.complex128)
        return sp.csr_matrix((sign, (target, source)), shape=(dim, dim))

    def number(self, mode: int) -> sp.csr_matrix:
        """Number operator :math:`n_p` on ``mode``.

        :param mode: index of the mode.
        :return: the diagonal number operator.
        :rtype: scipy.sparse.csr_matrix
        """
        diagonal = ((np.arange(self.dimension) >> mode) & 1).astype(np.complex128)
        return sp.diags(diagonal, format="csr")

    def pauli_string(self, ops: dict[int, str]) -> sp.csr_matrix:
        """Tensor product of single-qubit Paulis with identity on the remaining qubits.

        :param ops: mapping of qubit index to one of ``"X"``, ``"Y"``, ``"Z"``.
        :return: the Pauli string as a sparse matrix.
        :rtype: scipy.sparse.csr_matrix
        """
        out = sp.identity(1, format="csr", dtype=np.complex128)
        for qubit in range(self._n_modes - 1, -1, -1):
            label = ops.get(qubit)
            factor = self._PAULI[label] if label else self._IDENTITY
            out = sp.kron(out, factor, format="csr")
        return out
