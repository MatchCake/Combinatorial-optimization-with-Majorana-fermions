import numpy as np
import pytest
import torch
from scipy.linalg import expm, null_space, schur

from tests.jordan_wigner import JordanWigner
from majorana_optimization.maxcut import DenseMaxCutInstance, MeanFieldMaxCut
from tests.configs import ABSOLUTE_TOLERANCE


@pytest.mark.parametrize("n_modes, filling", [(2, 1), (4, 1), (4, 2), (5, 2), (5, 4), (6, 3)])
@pytest.mark.parametrize("seed", [0, 1, 2])
class TestMeanFieldStateUnitary:
    """Exact :math:`2^N` check of the paper's unitary ``eq:gMF-unitary`` and evolved state ``eq:gMF-state``."""

    @staticmethod
    def random_orbitals(n_modes: int, filling: int, seed: int) -> np.ndarray:
        return np.linalg.qr(np.random.default_rng(seed).normal(size=(n_modes, filling)))[0]

    @staticmethod
    def complete(orbitals: np.ndarray, seed: int) -> np.ndarray:
        """Return ``O = [X | X_perp]`` with ``det O = 1`` and a random choice of ``X_perp``."""
        complement = null_space(orbitals.T)
        mixing = np.random.default_rng(seed).normal(size=(complement.shape[1], complement.shape[1]))
        completed = np.hstack([orbitals, complement @ np.linalg.qr(mixing)[0]])
        completed[:, -1] *= np.sign(np.linalg.det(completed))
        return completed

    @staticmethod
    def antisymmetric_logarithm(rotation: np.ndarray) -> np.ndarray:
        """Real antisymmetric ``Theta`` with ``exp(Theta) = rotation``, also when ``rotation`` has eigenvalues -1."""
        blocks, basis = schur(rotation, output="real")
        generator = np.zeros_like(blocks)
        reflected = []
        index = 0
        while index < len(blocks):
            if index + 1 < len(blocks) and abs(blocks[index + 1, index]) > ABSOLUTE_TOLERANCE:
                angle = np.arctan2(blocks[index + 1, index], blocks[index, index])
                generator[index + 1, index], generator[index, index + 1] = angle, -angle
                index += 2
                continue
            if blocks[index, index] < 0:
                reflected.append(index)
            index += 1
        for first, second in zip(reflected[::2], reflected[1::2], strict=True):
            generator[second, first], generator[first, second] = np.pi, -np.pi
        return basis @ generator @ basis.T

    @staticmethod
    def annihilation_operators(n_modes: int) -> list[np.ndarray]:
        """Build ``c_j = (gamma_2j + i gamma_2j+1) / 2`` from the Pauli strings of ``eq:jw``."""
        jordan_wigner = JordanWigner(n_modes)
        operators = []
        for mode in range(n_modes):
            parity = {qubit: "Z" for qubit in range(mode)}
            gamma_even = jordan_wigner.pauli_string({**parity, mode: "X"})
            gamma_odd = jordan_wigner.pauli_string({**parity, mode: "Y"})
            operators.append(((gamma_even + 1j * gamma_odd) / 2).toarray())
        return operators

    @staticmethod
    def basis_state(occupied: list[int], n_modes: int) -> np.ndarray:
        state = np.zeros(2**n_modes, dtype=np.complex128)
        state[sum(1 << int(mode) for mode in occupied)] = 1.0
        return state

    @classmethod
    def unitary(cls, completed: np.ndarray) -> np.ndarray:
        """Build ``U(X)`` literally as written in ``eq:gMF-unitary``."""
        theta = cls.antisymmetric_logarithm(completed)
        np.testing.assert_allclose(theta, -theta.T, atol=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(expm(theta), completed, atol=ABSOLUTE_TOLERANCE)
        c = cls.annihilation_operators(len(completed))
        modes = range(len(completed))
        return expm(sum(theta[i, j] * c[i].conj().T @ c[j] for i in modes for j in modes))

    def test_full_qr_of_the_orbitals_gives_the_empty_orbitals(self, n_modes, filling, seed):
        orbitals = self.random_orbitals(n_modes, filling, seed)
        empty_orbitals = np.linalg.qr(orbitals, mode="complete")[0][:, filling:]
        completed = np.hstack([orbitals, empty_orbitals])
        np.testing.assert_allclose(completed.T @ completed, np.eye(n_modes), atol=ABSOLUTE_TOLERANCE)
        other_basis = self.complete(orbitals, seed)[:, filling:]
        np.testing.assert_allclose(
            empty_orbitals @ empty_orbitals.T, other_basis @ other_basis.T, atol=ABSOLUTE_TOLERANCE
        )

    def test_unitary_rotates_the_creation_operators(self, n_modes, filling, seed):
        completed = self.complete(self.random_orbitals(n_modes, filling, seed), seed)
        unitary = self.unitary(completed)
        c = self.annihilation_operators(n_modes)
        np.testing.assert_allclose(unitary @ unitary.conj().T, np.eye(2**n_modes), atol=ABSOLUTE_TOLERANCE)
        for a in range(n_modes):
            expected = sum(completed[i, a] * c[i].conj().T for i in range(n_modes))
            np.testing.assert_allclose(unitary @ c[a].conj().T @ unitary.conj().T, expected, atol=ABSOLUTE_TOLERANCE)

    def test_evolved_state_is_the_product_of_orbitals(self, n_modes, filling, seed):
        orbitals = self.random_orbitals(n_modes, filling, seed)
        c = self.annihilation_operators(n_modes)
        expected = self.basis_state([], n_modes)
        for a in reversed(range(filling)):
            expected = sum(orbitals[i, a] * c[i].conj().T for i in range(n_modes)) @ expected
        reference = self.basis_state(range(filling), n_modes)
        for completion_seed in (seed, seed + 100):
            state = self.unitary(self.complete(orbitals, completion_seed)) @ reference
            np.testing.assert_allclose(state, expected, atol=ABSOLUTE_TOLERANCE)

    def test_evolved_state_has_the_density_and_energy_of_the_solver(self, n_modes, filling, seed):
        orbitals = self.random_orbitals(n_modes, filling, seed)
        state = self.unitary(self.complete(orbitals, seed)) @ self.basis_state(range(filling), n_modes)
        c = self.annihilation_operators(n_modes)
        density = np.array([[np.vdot(c_i @ state, c_j @ state) for c_j in c] for c_i in c])
        np.testing.assert_allclose(density, orbitals @ orbitals.T, atol=ABSOLUTE_TOLERANCE)

        adjacency = DenseMaxCutInstance(n_modes, seed).adjacency
        jordan_wigner = JordanWigner(n_modes)
        exact_energy = sum(
            adjacency[i, j] * np.vdot(state, jordan_wigner.pauli_string({i: "Z", j: "Z"}) @ state).real
            for i in range(n_modes)
            for j in range(i + 1, n_modes)
        )
        solver_energy = MeanFieldMaxCut.wick_energy(torch.as_tensor(adjacency), torch.as_tensor(orbitals))
        np.testing.assert_allclose(float(solver_energy), exact_energy, atol=ABSOLUTE_TOLERANCE)

    def test_integral_orbitals_prepare_a_single_cut(self, n_modes, filling, seed):
        subset = np.random.default_rng(seed).permutation(n_modes)[:filling]
        completed = self.complete(np.eye(n_modes)[:, subset], seed)
        state = self.unitary(completed) @ self.basis_state(range(filling), n_modes)
        np.testing.assert_allclose(np.abs(state), self.basis_state(subset, n_modes).real, atol=ABSOLUTE_TOLERANCE)
