import numpy as np
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402

from tests.jordan_wigner import JordanWigner  # noqa: E402
from majorana_optimization.maxcut import DenseMaxCutInstance  # noqa: E402
from majorana_optimization.models import GammaMeanField  # noqa: E402
from tests.configs import ABSOLUTE_TOLERANCE, ENERGY_TOLERANCE  # noqa: E402

ORACLE_SIZES = (4, 6, 8)


def _slater_statevector(orbitals: np.ndarray) -> np.ndarray:
    n_modes, filling = orbitals.shape
    jordan_wigner = JordanWigner(n_modes)
    creation = [jordan_wigner.annihilation(mode).getH() for mode in range(n_modes)]
    statevector = np.zeros(2**n_modes, dtype=np.complex128)
    statevector[0] = 1.0
    for orbital in range(filling):
        operator = sum(orbitals[mode, orbital] * creation[mode] for mode in range(n_modes))
        statevector = operator @ statevector
    return statevector / np.linalg.norm(statevector)


def _fitted_model(n_nodes: int) -> GammaMeanField:
    adjacency = DenseMaxCutInstance(n_nodes, 0).adjacency
    model = GammaMeanField(n_iterations=15, n_restarts=1, random_state=0)
    model.fit(adjacency)
    return model


class TestGammaMeanFieldAnalyticChi1:
    @pytest.mark.parametrize("n_nodes", ORACLE_SIZES)
    def test_energy_matches_statevector_oracle(self, n_nodes):
        model = _fitted_model(n_nodes)
        occupied = model._orbital_matrix[:, : model.filling_].numpy()
        statevector = _slater_statevector(occupied)
        jordan_wigner = JordanWigner(n_nodes)
        adjacency = model.adjacency_.numpy()
        expected = 0.0
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                pauli = jordan_wigner.pauli_string({i: "Z", j: "Z"})
                expected += adjacency[i, j] * float(np.real(statevector.conj() @ (pauli @ statevector)))
        np.testing.assert_allclose(float(model()), expected, atol=ENERGY_TOLERANCE)

    @pytest.mark.parametrize("n_nodes", ORACLE_SIZES)
    def test_magnetisation_matches_statevector_oracle(self, n_nodes):
        model = _fitted_model(n_nodes)
        occupied = model._orbital_matrix[:, : model.filling_]
        statevector = _slater_statevector(occupied.numpy())
        jordan_wigner = JordanWigner(n_nodes)
        expected = np.array(
            [
                float(np.real(statevector.conj() @ (jordan_wigner.pauli_string({i: "Z"}) @ statevector)))
                for i in range(n_nodes)
            ]
        )
        analytic = (1.0 - 2.0 * (occupied**2).sum(dim=1)).numpy()
        np.testing.assert_allclose(analytic, expected, atol=ABSOLUTE_TOLERANCE)

    @pytest.mark.parametrize("n_nodes", ORACLE_SIZES)
    def test_correlation_matrix_matches_statevector_oracle(self, n_nodes):
        model = _fitted_model(n_nodes)
        statevector = _slater_statevector(model._orbital_matrix[:, : model.filling_].numpy())
        jordan_wigner = JordanWigner(n_nodes)
        expected = np.eye(n_nodes)
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                pauli = jordan_wigner.pauli_string({i: "Z", j: "Z"})
                expected[i, j] = expected[j, i] = float(np.real(statevector.conj() @ (pauli @ statevector)))
        np.testing.assert_allclose(model.correlation_matrix().numpy(), expected, atol=ABSOLUTE_TOLERANCE)

    @pytest.mark.parametrize("n_nodes", ORACLE_SIZES)
    def test_correlation_matrix_is_a_valid_vector_program_input(self, n_nodes):
        matrix = _fitted_model(n_nodes).correlation_matrix()
        np.testing.assert_allclose(matrix.numpy(), matrix.numpy().T, atol=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(np.diagonal(matrix.numpy()), np.ones(n_nodes), atol=ABSOLUTE_TOLERANCE)
        assert float(torch.linalg.eigvalsh(matrix).min()) > -ABSOLUTE_TOLERANCE

