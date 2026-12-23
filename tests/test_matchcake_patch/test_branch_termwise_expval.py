import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
import torch  # noqa: E402

from majorana_optimization.graphs import DenseGraphInstance, SparseGraphInstance
from majorana_optimization.matchcake_patch import (  # noqa: E402
    branch_hamiltonian_expval,
    branch_termwise_expvals,
)
from majorana_optimization.models import GammaQaoa  # noqa: E402
from tests.configs import ABSOLUTE_TOLERANCE  # noqa: E402
from tests.graph_helpers import CycleGraphInstance

GRAPHS = {"dense": DenseGraphInstance, "sparse": SparseGraphInstance, "cycle": CycleGraphInstance}


def _branch_state(graph, n_nodes, n_layers, chi_threshold, seed=0):
    """A device whose circuit has run, so its branch state is a realistic multi-branch one."""
    instance = GRAPHS[graph](n_nodes=n_nodes, seed=seed)
    model = GammaQaoa(
        chi_threshold=chi_threshold,
        n_layers=n_layers,
        n_iterations=1,
        n_shots=8,
        readout="rounding",
        random_state=seed,
    )
    model._set_parameters(torch.as_tensor(instance.adjacency, dtype=torch.float64))
    device = model.get_new_nif_device()
    with torch.no_grad():
        device.execute_generator(model._core_circuit_gen(), observable=None, output_type=None, reset=False, n_ops=1)
    return device


def _observables():
    """A list mixing support sizes, a Pauli sum and an identity, so the term merge is exercised."""
    return [
        qml.prod(qml.X(0), qml.X(1)),
        qml.prod(qml.X(0), qml.X(3)),
        qml.prod(qml.Z(1), qml.Z(2)),
        qml.sum(qml.prod(qml.Z(0), qml.Z(1)), qml.prod(qml.X(0), qml.X(2))),
        qml.Identity(0),
    ]


class TestBranchTermwiseExpvals:
    """The per-observable healthy-pair assembly, against the one-observable function it batches."""

    @pytest.mark.parametrize(
        "graph, n_nodes, n_layers, chi", [("dense", 5, 2, 4), ("sparse", 6, 2, 4), ("dense", 6, 2, 8)]
    )
    def test_every_entry_matches_the_single_observable_assembly(self, graph, n_nodes, n_layers, chi):
        device = _branch_state(graph, n_nodes, n_layers, chi)
        branch = device.branch_state
        mask = branch.string_pair_mask
        observables = _observables()
        with torch.no_grad():
            expected = [
                float(
                    qml.math.toarray(
                        branch_hamiltonian_expval(
                            branch.cov,
                            branch.weights,
                            observable,
                            list(device.wires),
                            marker=branch.marker,
                            pair_mask=mask,
                        )
                    )
                )
                for observable in observables
            ]
            obtained = branch_termwise_expvals(
                branch.cov,
                branch.weights,
                observables,
                list(device.wires),
                marker=branch.marker,
                pair_mask=mask,
            )
        np.testing.assert_allclose(
            np.asarray(qml.math.toarray(obtained), dtype=float), np.asarray(expected), atol=ABSOLUTE_TOLERANCE
        )

    def test_an_unmasked_state_is_handled(self):
        device = _branch_state("dense", 5, 3, 8)
        branch = device.branch_state
        observables = _observables()
        with torch.no_grad():
            expected = [
                float(
                    qml.math.toarray(
                        branch_hamiltonian_expval(
                            branch.cov, branch.weights, observable, list(device.wires), marker=branch.marker
                        )
                    )
                )
                for observable in observables
            ]
            obtained = branch_termwise_expvals(
                branch.cov, branch.weights, observables, list(device.wires), marker=branch.marker
            )
        np.testing.assert_allclose(
            np.asarray(qml.math.toarray(obtained), dtype=float), np.asarray(expected), atol=ABSOLUTE_TOLERANCE
        )

    @pytest.mark.parametrize("chunk_size", [1, 2, 7, 10**6])
    def test_the_values_do_not_depend_on_the_chunk_size(self, chunk_size):
        device = _branch_state("dense", 5, 2, 4)
        branch = device.branch_state
        mask = branch.string_pair_mask
        observables = _observables()
        with torch.no_grad():
            reference = branch_termwise_expvals(
                branch.cov,
                branch.weights,
                observables,
                list(device.wires),
                marker=branch.marker,
                pair_mask=mask,
                chunk_size=10**6,
            )
            obtained = branch_termwise_expvals(
                branch.cov,
                branch.weights,
                observables,
                list(device.wires),
                marker=branch.marker,
                pair_mask=mask,
                chunk_size=chunk_size,
            )
        np.testing.assert_allclose(
            np.asarray(qml.math.toarray(obtained), dtype=float),
            np.asarray(qml.math.toarray(reference), dtype=float),
            atol=ABSOLUTE_TOLERANCE,
        )

    def test_a_non_positive_chunk_size_raises(self):
        device = _branch_state("dense", 5, 2, 4)
        branch = device.branch_state
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            branch_termwise_expvals(
                branch.cov, branch.weights, _observables(), list(device.wires), marker=branch.marker, chunk_size=0
            )

    def test_a_fully_masked_state_contributes_nothing(self):
        device = _branch_state("dense", 5, 2, 4)
        branch = device.branch_state
        chi = branch.chi
        with torch.no_grad():
            values = branch_termwise_expvals(
                branch.cov,
                branch.weights,
                _observables(),
                list(device.wires),
                marker=branch.marker,
                pair_mask=np.ones((chi, chi), dtype=bool),
            )
        np.testing.assert_allclose(np.asarray(qml.math.toarray(values), dtype=float), 0.0, atol=ABSOLUTE_TOLERANCE)

    def test_an_empty_observable_list_returns_an_empty_vector(self):
        device = _branch_state("dense", 5, 2, 4)
        branch = device.branch_state
        with torch.no_grad():
            values = branch_termwise_expvals(branch.cov, branch.weights, [], list(device.wires), marker=branch.marker)
        assert tuple(values.shape) == (0,)

    def test_the_order_of_the_observables_is_the_order_of_the_values(self):
        device = _branch_state("dense", 6, 2, 8)
        branch = device.branch_state
        mask = branch.string_pair_mask
        observables = _observables()
        with torch.no_grad():
            forward = branch_termwise_expvals(
                branch.cov, branch.weights, observables, list(device.wires), marker=branch.marker, pair_mask=mask
            )
            backward = branch_termwise_expvals(
                branch.cov,
                branch.weights,
                list(reversed(observables)),
                list(device.wires),
                marker=branch.marker,
                pair_mask=mask,
            )
        np.testing.assert_allclose(
            np.asarray(qml.math.toarray(forward), dtype=float),
            np.asarray(qml.math.toarray(backward), dtype=float)[::-1],
            atol=ABSOLUTE_TOLERANCE,
        )
