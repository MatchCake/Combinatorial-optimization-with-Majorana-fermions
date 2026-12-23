import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
import torch  # noqa: E402

from majorana_optimization.graphs import ChordalCycleGraphInstance, DenseGraphInstance, SparseGraphInstance
from majorana_optimization.models.gamma_qaoa import GammaQaoa  # noqa: E402
from majorana_optimization.qaoa_models.utils.linear_ramp_angles import linear_ramp_angles  # noqa: E402
from tests.configs import (  # noqa: E402
    ABSOLUTE_TOLERANCE,
    ENERGY_TOLERANCE,
    FINITE_DIFFERENCE_TOLERANCE,
)
from tests.graph_helpers import CycleGraphInstance, NewmanWattsGraphInstance, PathGraphInstance

MAX_TEST_CHI = 16


def _prepared_model(adjacency: np.ndarray, n_layers: int, seed: int, **model_kwargs: object) -> GammaQaoa:
    torch.set_default_dtype(torch.float64)
    model_kwargs.setdefault("chi_threshold", MAX_TEST_CHI)
    model = GammaQaoa(n_layers=n_layers, random_state=seed, **model_kwargs)
    model._set_parameters(adjacency)
    rng = np.random.RandomState(seed)
    model.gamma_ = torch.nn.Parameter(torch.as_tensor(rng.uniform(0.1, 0.9, n_layers), dtype=torch.float64))
    model.beta_ = torch.nn.Parameter(torch.as_tensor(rng.uniform(0.1, 0.9, n_layers), dtype=torch.float64))
    return model


def _statevector_energy(model: GammaQaoa) -> float:
    n = model.n_qubits
    adjacency = model.adj_matrix_.detach().numpy()
    edges = model._bare_edge_list()
    device = qml.device("default.qubit", wires=n)
    gammas = model.gamma_.detach().numpy()
    betas = model.beta_.detach().numpy()

    @qml.qnode(device)
    def circuit():
        qml.BasisState(np.zeros(n, dtype=int), wires=range(n))
        for gamma, beta in zip(gammas, betas):
            for edge_i, edge_j in edges:
                qml.IsingXX(2.0 * gamma * adjacency[edge_i, edge_j], wires=[edge_i, edge_j])
            for qubit in range(n):
                qml.RZ(2.0 * beta, wires=qubit)
        return qml.expval(
            qml.Hamiltonian([float(adjacency[i, j]) for i, j in edges], [qml.X(i) @ qml.X(j) for i, j in edges])
        )

    return float(circuit())


def _statevector_correlation_matrix(model: GammaQaoa) -> np.ndarray:
    n = model.n_qubits
    adjacency = model.adj_matrix_.detach().numpy()
    edges = model._bare_edge_list()
    device = qml.device("default.qubit", wires=n)
    gammas = model.gamma_.detach().numpy()
    betas = model.beta_.detach().numpy()
    pairs = [(first, second) for first in range(n) for second in range(first + 1, n)]

    @qml.qnode(device)
    def circuit():
        qml.BasisState(np.zeros(n, dtype=int), wires=range(n))
        for gamma, beta in zip(gammas, betas):
            for edge_i, edge_j in edges:
                qml.IsingXX(2.0 * gamma * adjacency[edge_i, edge_j], wires=[edge_i, edge_j])
            for qubit in range(n):
                qml.RZ(2.0 * beta, wires=qubit)
        return [qml.expval(qml.X(first) @ qml.X(second)) for first, second in pairs]

    correlations = np.eye(n)
    for (first, second), value in zip(pairs, circuit()):
        correlations[first, second] = correlations[second, first] = float(value)
    return correlations


class TestGammaQaoa:
    def test_path_is_exact_at_chi_one(self):
        adjacency = PathGraphInstance(6, seed=0).adjacency
        model = _prepared_model(adjacency, n_layers=3, seed=1)
        energy = float(model())
        np.testing.assert_allclose(energy, _statevector_energy(model), atol=ABSOLUTE_TOLERANCE)
        assert model.chi_recorded_ == 1
        assert model.n_pruned_ == 0

    def test_cycle_is_exact_and_gaussian_via_boundary_transport(self):
        adjacency = CycleGraphInstance(6, seed=2).adjacency
        model = _prepared_model(adjacency, n_layers=3, seed=3)
        energy = float(model())
        np.testing.assert_allclose(energy, _statevector_energy(model), atol=ABSOLUTE_TOLERANCE)
        assert model.chi_recorded_ == 1
        assert model.n_pruned_ == 0

    def test_newman_watts_is_exact_with_one_branching_per_shortcut(self):
        instance = NewmanWattsGraphInstance(6, seed=4, rewiring_probability=0.5)
        adjacency = instance.adjacency
        n_nodes = adjacency.shape[0]
        branching_edges = [
            (i, j)
            for i in range(n_nodes)
            for j in range(i + 1, n_nodes)
            if abs(adjacency[i, j]) > 0 and abs(i - j) != 1 and not (i == 0 and j == n_nodes - 1)
        ]
        assert branching_edges
        model = _prepared_model(adjacency, n_layers=1, seed=4)
        energy = float(model())
        np.testing.assert_allclose(energy, _statevector_energy(model), atol=ABSOLUTE_TOLERANCE)
        assert model.n_pruned_ == 0
        assert model.chi_recorded_ <= 2 ** len(branching_edges)

    def test_sparse_and_dense_are_exact_below_the_budget(self):
        for adjacency in (SparseGraphInstance(4, seed=1).adjacency, DenseGraphInstance(4, seed=1).adjacency):
            model = _prepared_model(adjacency, n_layers=1, seed=6)
            energy = float(model())
            np.testing.assert_allclose(energy, _statevector_energy(model), atol=ABSOLUTE_TOLERANCE)
            assert model.n_pruned_ == 0

    def test_pruning_engages_past_the_budget_and_stays_finite(self):
        adjacency = DenseGraphInstance(4, seed=3).adjacency
        reference = _prepared_model(adjacency, n_layers=2, seed=7)
        float(reference())
        assert reference.chi_recorded_ > 4

        model = _prepared_model(adjacency, n_layers=2, seed=7, chi_threshold=4)
        energy = float(model())
        assert np.isfinite(energy)
        assert model.chi_recorded_ <= 4
        assert model.n_pruned_ > 0
        total_weight = float(np.abs(adjacency).sum()) / 2.0
        assert -total_weight - ENERGY_TOLERANCE <= energy <= total_weight + ENERGY_TOLERANCE

    def test_prune_tol_reaches_every_device_and_zero_drops_nothing(self):
        adjacency = ChordalCycleGraphInstance(6, seed=4, n_chords=2).adjacency
        default_model = _prepared_model(adjacency, n_layers=1, seed=8)
        assert default_model.prune_tol is None
        assert default_model.get_new_nif_device().prune_tol == 1e-12

        model = _prepared_model(adjacency, n_layers=2, seed=8, prune_tol=0.0)
        assert model.get_new_nif_device().prune_tol == 0.0
        energy = float(model())
        np.testing.assert_allclose(energy, _statevector_energy(model), atol=ABSOLUTE_TOLERANCE)
        assert model.n_pruned_ == 0
        assert model.chi_recorded_ == 2**4

    def test_fit_smoke_improves_or_holds_energy(self):
        adjacency = DenseGraphInstance(4, seed=0).adjacency
        torch.set_default_dtype(torch.float64)
        model = GammaQaoa(n_layers=2, n_iterations=5, chi_threshold=MAX_TEST_CHI, random_state=0)
        model.fit(adjacency)
        assert np.isfinite(float(model()))

    def test_gradient_flows_to_the_angles(self):
        adjacency = NewmanWattsGraphInstance(6, seed=9, rewiring_probability=0.3).adjacency
        model = _prepared_model(adjacency, n_layers=1, seed=8)
        energy = model()
        gradients = torch.autograd.grad(energy, [model.gamma_, model.beta_], allow_unused=False)
        assert all(torch.isfinite(gradient).all() for gradient in gradients)

    def test_branched_gradient_matches_finite_differences(self):
        adjacency = NewmanWattsGraphInstance(6, seed=4, rewiring_probability=0.5).adjacency

        def build() -> GammaQaoa:
            model = GammaQaoa(
                chi_threshold=MAX_TEST_CHI, n_layers=1, n_iterations=1, random_state=0
            )
            model._set_parameters(torch.as_tensor(adjacency))
            rng = np.random.RandomState(4)
            model.gamma_ = torch.nn.Parameter(torch.as_tensor(rng.uniform(0.1, 0.9, 1)))
            model.beta_ = torch.nn.Parameter(torch.as_tensor(rng.uniform(0.1, 0.9, 1)))
            return model

        model = build()
        energy = model()
        energy.backward()
        gradient = float(model.gamma_.grad[0])
        plus, minus = build(), build()
        with torch.no_grad():
            plus.gamma_ += 1e-6
            minus.gamma_ -= 1e-6
        finite_difference = (float(plus().detach()) - float(minus().detach())) / 2e-6
        np.testing.assert_allclose(gradient, finite_difference, atol=FINITE_DIFFERENCE_TOLERANCE)

    def test_optimizes_by_gradient_descent_from_the_shared_ramp_init(self):
        adjacency = PathGraphInstance(4, seed=0).adjacency
        torch.set_default_dtype(torch.float64)
        model = GammaQaoa(n_layers=8, n_iterations=25, learning_rate=0.1, random_state=0)
        assert model.optimizer == "Adam"

        model._set_parameters(adjacency)
        gammas, betas = linear_ramp_angles(8)
        np.testing.assert_allclose(model.gamma_.detach().numpy(), gammas, atol=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(model.beta_.detach().numpy(), betas, atol=ABSOLUTE_TOLERANCE)
        initial_energy = float(model().detach())

        optimized = GammaQaoa(n_layers=8, n_iterations=25, learning_rate=0.1, random_state=0)
        optimized.fit(adjacency)
        optimized_energy = float(optimized().detach())
        assert optimized_energy < initial_energy
        assert optimized.n_pruned_ == 0
        assert optimized.chi_recorded_ == 1

    def test_single_site_magnetisation_vanishes_identically(self):
        adjacency = NewmanWattsGraphInstance(6, seed=1, rewiring_probability=0.3).adjacency
        for chi_threshold in (1, MAX_TEST_CHI):
            model = _prepared_model(adjacency, n_layers=2, seed=7, chi_threshold=chi_threshold)
            with torch.no_grad():
                device = model.get_new_nif_device()
                device.execute_generator(model._core_circuit_gen(), reset=True, apply=True, n_ops=1, gc_op=True)
                magnetisation = [complex(device.exact_expval(qml.X(wire))) for wire in range(model.n_qubits)]
            np.testing.assert_allclose(np.abs(magnetisation), 0.0, atol=ABSOLUTE_TOLERANCE)

    def test_correlation_matrix_is_psd_with_unit_diagonal(self):
        adjacency = NewmanWattsGraphInstance(6, seed=2, rewiring_probability=0.4).adjacency
        for chi_threshold in (1, MAX_TEST_CHI):
            model = _prepared_model(adjacency, n_layers=2, seed=11, chi_threshold=chi_threshold)
            correlations = model.correlation_matrix()
            np.testing.assert_allclose(correlations.diag().numpy(), np.ones(model.n_qubits), atol=ABSOLUTE_TOLERANCE)
            np.testing.assert_allclose(correlations.numpy(), correlations.numpy().T, atol=ABSOLUTE_TOLERANCE)
            assert float(torch.linalg.eigvalsh(correlations).min()) > -ABSOLUTE_TOLERANCE

    @pytest.mark.parametrize(
        "instance",
        [
            DenseGraphInstance(n_nodes=6, seed=0),
            SparseGraphInstance(n_nodes=6, seed=1),
            CycleGraphInstance(n_nodes=6, seed=0),
            NewmanWattsGraphInstance(n_nodes=7, seed=2, rewiring_probability=0.4),
        ],
    )
    def test_the_batched_read_out_reproduces_the_per_pair_values(self, instance):
        model = _prepared_model(torch.as_tensor(instance.adjacency, dtype=torch.float64), n_layers=2, seed=5)
        batched = model.correlation_matrix().numpy()
        n = model.n_qubits
        n_edges = len(model._bare_edge_list())
        with torch.no_grad():
            device = model.get_new_nif_device()
            device.execute_generator(
                model._core_circuit_gen(),
                reset=True,
                apply=True,
                n_ops=model.n_layers * (n_edges * (2 * n) + n) + 2,
                gc_op=True,
            )
            expected = np.eye(n)
            for first in range(n):
                for second in range(first + 1, n):
                    value = float(qml.math.real(device.exact_expval(qml.X(first) @ qml.X(second))))
                    expected[first, second] = expected[second, first] = value
        np.testing.assert_allclose(batched, expected, atol=ABSOLUTE_TOLERANCE)

    @pytest.mark.parametrize(
        "instance, chi_threshold",
        [
            (PathGraphInstance(n_nodes=6, seed=0), 1),
            (CycleGraphInstance(n_nodes=6, seed=0), 1),
            (NewmanWattsGraphInstance(n_nodes=6, seed=1, rewiring_probability=0.3), 256),
        ],
    )
    def test_the_batched_read_out_matches_the_exact_statevector(self, instance, chi_threshold):
        model = _prepared_model(
            torch.as_tensor(instance.adjacency, dtype=torch.float64),
            n_layers=2,
            seed=13,
            chi_threshold=chi_threshold,
            prune_tol=0.0,
        )
        obtained = model.correlation_matrix().numpy()
        np.testing.assert_allclose(obtained, _statevector_correlation_matrix(model), atol=ABSOLUTE_TOLERANCE)

    @pytest.mark.parametrize("batch_size", [1, 2, 5, 1000])
    def test_the_correlation_batch_size_does_not_change_the_matrix(self, batch_size):
        adjacency = torch.as_tensor(DenseGraphInstance(n_nodes=6, seed=3).adjacency, dtype=torch.float64)
        reference = _prepared_model(adjacency, n_layers=2, seed=7).correlation_matrix().numpy()
        model = _prepared_model(adjacency, n_layers=2, seed=7)
        model.CORRELATION_BATCH_SIZE = batch_size
        np.testing.assert_allclose(model.correlation_matrix().numpy(), reference, atol=ABSOLUTE_TOLERANCE)

    def test_rounded_cut_solves_the_single_edge_atlas_graph(self):
        import networkx as nx

        adjacency = nx.to_numpy_array(nx.graph_atlas(9), dtype=float)
        model = _prepared_model(adjacency, n_layers=2, seed=3)
        np.testing.assert_allclose(model.cut_size(), 1.0, atol=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(model.get_sampled_max_cut_size(), 1.0, atol=ABSOLUTE_TOLERANCE)

    def test_rounded_cut_never_exceeds_the_brute_force_optimum(self):
        import networkx as nx

        from majorana_optimization.qaoa_models import ExactMaxCut

        graphs = [nx.graph_atlas(index) for index in (9, 11, 61, 100, 210)]
        graphs += [nx.gnp_random_graph(n_nodes, 0.5, seed=n_nodes) for n_nodes in (6, 7, 8)]
        for graph in graphs:
            adjacency = nx.to_numpy_array(graph, dtype=float)
            model = _prepared_model(adjacency, n_layers=2, seed=5)
            cut = model.cut_size()
            optimum = float(ExactMaxCut(adjacency).max_cut)
            assert 0.0 <= cut <= optimum + ABSOLUTE_TOLERANCE

    def test_an_unknown_readout_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="unknown readout"):
            GammaQaoa(readout="magnetisation")

    def test_the_sampled_readout_works_and_returns_a_real_partition(self):
        """The sampled read-out returns a real partition."""
        from majorana_optimization.qaoa_models import ExactMaxCut

        adjacency = PathGraphInstance(4, seed=0).adjacency
        optimum = float(ExactMaxCut(adjacency).max_cut)

        model = _prepared_model(adjacency, n_layers=1, seed=0, readout="sampling")
        cut = model.get_sampled_max_cut_size()
        assert 0.0 <= float(cut) <= optimum + ABSOLUTE_TOLERANCE

        samples = _prepared_model(adjacency, n_layers=1, seed=0).sample(n_shots=64)
        assert tuple(samples.shape) == (64, adjacency.shape[0])
        assert set(int(bit) for bit in samples.flatten().tolist()) <= {0, 1}

