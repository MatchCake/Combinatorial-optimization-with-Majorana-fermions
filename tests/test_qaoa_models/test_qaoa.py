from itertools import product
from typing import Generator, List

import numpy as np
import pennylane as qml
import pytest
import torch

from majorana_optimization.qaoa_models import QAOA
from tests.configs import ABSOLUTE_TOLERANCE, ENERGY_TOLERANCE, LOOSE_TOLERANCE

FD_STEP = 1e-6


def _path_adjacency(n_nodes: int, seed: int) -> np.ndarray:
    """Weighted path-graph adjacency matrix with reproducible edge weights.

    :param n_nodes: Number of nodes.
    :param seed: Seed of the ``np.random.RandomState`` drawing the edge weights.
    :return: The symmetric ``(n_nodes, n_nodes)`` adjacency matrix.
    :rtype: np.ndarray
    """
    rng = np.random.RandomState(seed)
    weights = rng.uniform(0.5, 1.5, size=n_nodes - 1)
    adjacency = np.zeros((n_nodes, n_nodes))
    for i, weight in enumerate(weights):
        adjacency[i, i + 1] = adjacency[i + 1, i] = weight
    return adjacency


def _seeded_model(adjacency: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> QAOA:
    """A single-layer QAOA model with fixed (seeded) angles installed after ``_set_parameters``.

    :param adjacency: The dense weighted adjacency matrix.
    :param gamma: Cost angles ``(n_layers,)``.
    :param beta: Mixer angles ``(n_layers,)``.
    :return: The parametrized (unfitted) model.
    :rtype: QAOA
    """
    model = QAOA(n_layers=len(gamma), random_state=0)
    model._set_parameters(adjacency)
    model.gamma_ = torch.nn.Parameter(torch.tensor(gamma, dtype=torch.float64))
    model.beta_ = torch.nn.Parameter(torch.tensor(beta, dtype=torch.float64))
    return model


def _oracle_energy(adjacency: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> float:
    """Independent ``default.qubit`` statevector oracle for the vendored QAOA ansatz.

    :param adjacency: The dense weighted adjacency matrix.
    :param gamma: Cost angles ``(n_layers,)``.
    :param beta: Mixer angles ``(n_layers,)``.
    :return: The exact statevector energy.
    :rtype: float
    """
    n_nodes = adjacency.shape[0]
    edges = [(i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes) if adjacency[i, j] != 0.0]
    device = qml.device("default.qubit", wires=n_nodes)

    @qml.qnode(device)
    def circuit() -> qml.measurements.ExpectationMP:
        for wire in range(n_nodes):
            qml.Hadamard(wires=wire)
        for layer in range(len(gamma)):
            for i, j in edges:
                qml.IsingZZ(gamma[layer] * adjacency[i, j], wires=(i, j))
            for wire in range(n_nodes):
                qml.RX(2 * beta[layer], wires=wire)
        observable = sum(adjacency[i, j] * (qml.Z(i) @ qml.Z(j)) for i, j in edges)
        return qml.expval(observable)

    return float(circuit())


def _brute_force_max_cut(adjacency: np.ndarray) -> float:
    """Exact maximum cut over the ``2^{n-1}`` sign assignments.

    :param adjacency: The dense symmetric weighted adjacency matrix.
    :return: The maximum cut weight.
    :rtype: float
    """
    n_nodes = adjacency.shape[0]
    best = 0.0
    for signs in product((1.0, -1.0), repeat=n_nodes - 1):
        sides = np.array((1.0,) + signs)
        best = max(best, 0.25 * float(adjacency.sum() - sides @ adjacency @ sides))
    return best


def _magnetisations(model: QAOA) -> List[float]:
    """The single-site expectations ``<Z_i>`` of a parametrized model's state.

    :param model: The parametrized (not necessarily fitted) model.
    :return: One expectation per wire.
    :rtype: List[float]
    """
    device = qml.device("default.qubit", wires=model.n_qubits)

    @qml.qnode(device)
    def circuit():
        _ = list(model._core_circuit_gen())
        return [qml.expval(qml.Z(wire)) for wire in range(model.n_qubits)]

    with torch.no_grad():
        return [float(value) for value in circuit()]


class TestQaoa:
    """Statevector oracle, gradient, and dtype tests of the vendored QAOA baseline
    (:class:`~majorana_optimization.qaoa_models.models.qaoa.QAOA`, Farhi, Goldstone & Gutmann, arXiv:1411.4028).
    """

    @pytest.fixture(autouse=True)
    def _double_precision_default(self) -> Generator[None, None, None]:
        """Run every test under a ``float64`` torch default dtype."""
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        yield
        torch.set_default_dtype(previous)

    def test_forward_matches_default_qubit_oracle(self) -> None:
        adjacency = _path_adjacency(4, 0)
        rng = np.random.RandomState(42)
        gamma = rng.uniform(0.1, 1.0, size=1)
        beta = rng.uniform(0.1, 1.0, size=1)
        model = _seeded_model(adjacency, gamma, beta)
        with torch.no_grad():
            energy = float(model())
        np.testing.assert_allclose(energy, _oracle_energy(adjacency, gamma, beta), atol=ENERGY_TOLERANCE)

    def test_gamma_gradient_matches_finite_difference(self) -> None:
        adjacency = _path_adjacency(4, 0)
        rng = np.random.RandomState(42)
        gamma = rng.uniform(0.1, 1.0, size=1)
        beta = rng.uniform(0.1, 1.0, size=1)
        model = _seeded_model(adjacency, gamma, beta)
        energy = model()
        energy.backward()
        autograd_gradient = float(model.gamma_.grad[0])
        with torch.no_grad():
            model.gamma_.data[0] += FD_STEP
            energy_plus = float(model())
            model.gamma_.data[0] -= 2 * FD_STEP
            energy_minus = float(model())
            model.gamma_.data[0] += FD_STEP
        finite_difference = (energy_plus - energy_minus) / (2 * FD_STEP)
        np.testing.assert_allclose(autograd_gradient, finite_difference, atol=LOOSE_TOLERANCE)

    def test_single_site_magnetisation_vanishes_identically(self) -> None:
        rng = np.random.RandomState(5)
        adjacency = _path_adjacency(6, 1)
        for n_layers in (1, 3):
            model = _seeded_model(adjacency, rng.uniform(0.1, 2.0, size=n_layers), rng.uniform(0.1, 2.0, size=n_layers))
            np.testing.assert_allclose(_magnetisations(model), np.zeros(6), atol=ABSOLUTE_TOLERANCE)

    def test_unknown_readout_is_rejected_at_construction(self) -> None:
        with pytest.raises(ValueError, match="unknown readout"):
            QAOA(n_layers=1, readout="magnetisation")
        assert QAOA(n_layers=1).readout == "sampling"
        assert QAOA(n_layers=1, readout="rounding").readout == "rounding"

    def test_correlation_matrix_reproduces_the_variational_energy(self) -> None:
        adjacency = _path_adjacency(5, 2)
        rng = np.random.RandomState(13)
        model = _seeded_model(adjacency, rng.uniform(0.1, 2.0, size=2), rng.uniform(0.1, 2.0, size=2))
        correlations = model.correlation_matrix()
        np.testing.assert_allclose(np.diagonal(correlations.numpy()), np.ones(5), atol=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(correlations.numpy(), correlations.numpy().T, atol=ABSOLUTE_TOLERANCE)
        assert np.linalg.eigvalsh(correlations.numpy()).min() > -ABSOLUTE_TOLERANCE
        with torch.no_grad():
            energy = float(model())
        reconstructed = float(np.triu(adjacency, k=1).ravel() @ np.triu(correlations.numpy(), k=1).ravel())
        np.testing.assert_allclose(energy, reconstructed, atol=ENERGY_TOLERANCE)

    def test_rounded_cut_never_exceeds_the_brute_force_optimum(self) -> None:
        rng = np.random.RandomState(21)
        for n_nodes in (4, 6, 8):
            adjacency = _path_adjacency(n_nodes, n_nodes)
            model = QAOA(n_layers=2, random_state=0, readout="rounding", n_round_hyperplanes=32)
            model._set_parameters(adjacency)
            model.gamma_ = torch.nn.Parameter(torch.tensor(rng.uniform(0.1, 2.0, size=2)))
            model.beta_ = torch.nn.Parameter(torch.tensor(rng.uniform(0.1, 2.0, size=2)))
            cut = model.get_sampled_max_cut_size()
            assert cut <= _brute_force_max_cut(adjacency) + ABSOLUTE_TOLERANCE
            assert cut > 0.0

    def test_sampling_readout_is_the_raw_best_of_shots(self) -> None:
        adjacency = _path_adjacency(6, 3)
        rng = np.random.RandomState(31)
        gamma, beta = rng.uniform(0.1, 2.0, size=2), rng.uniform(0.1, 2.0, size=2)
        model = _seeded_model(adjacency, gamma, beta)
        model.n_shots = 64
        torch.manual_seed(0)
        through_readout = model.get_sampled_max_cut_size()
        assert model.readout == "sampling"
        np.testing.assert_allclose(through_readout, float(np.max(model.sampled_cut_sizes)), atol=ABSOLUTE_TOLERANCE)
        assert through_readout <= _brute_force_max_cut(adjacency) + ABSOLUTE_TOLERANCE

    def test_the_refined_cut_is_recorded_beside_the_sampled_one_never_instead_of_it(self) -> None:
        rng = np.random.RandomState(7)
        strictly_better = 0
        for seed in range(4):
            adjacency = _path_adjacency(10, seed)
            gamma, beta = rng.uniform(0.1, 2.0, size=2), rng.uniform(0.1, 2.0, size=2)
            model = _seeded_model(adjacency, gamma, beta)
            model.n_shots = 4
            torch.manual_seed(seed)
            raw = model.get_sampled_max_cut_size()
            best_shot = float(np.max(model.sampled_cut_sizes))
            refined = model.get_refined_max_cut_size()
            assert raw == pytest.approx(best_shot, abs=ABSOLUTE_TOLERANCE)
            assert refined >= raw - ABSOLUTE_TOLERANCE
            assert refined <= _brute_force_max_cut(adjacency) + ABSOLUTE_TOLERANCE
            strictly_better += refined > raw + ABSOLUTE_TOLERANCE
        assert (
            strictly_better > 0
        ), "the refined accessor never beat the raw one: the refined accessor must improve on the raw one"

    def test_default_dtype_is_float64_after_set_parameters(self) -> None:
        adjacency = _path_adjacency(4, 0)
        model = QAOA(n_layers=1, random_state=0)
        model._set_parameters(adjacency)
        assert model.R_DTYPE == torch.float64
        assert model.gamma_.dtype == torch.float64
        assert model.beta_.dtype == torch.float64
        assert model.adj_matrix_.dtype == torch.float64
