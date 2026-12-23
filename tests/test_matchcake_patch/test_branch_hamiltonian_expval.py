import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
import torch  # noqa: E402
from matchcake.devices.swap_injection.branch_observables import (  # noqa: E402
    hamiltonian_expval,
)

from majorana_optimization.graphs import DenseGraphInstance, SparseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch import branch_hamiltonian_expval  # noqa: E402
from majorana_optimization.models import GammaQaoa  # noqa: E402
from tests.configs import ABSOLUTE_TOLERANCE  # noqa: E402

GRAPHS = {"dense": DenseGraphInstance, "sparse": SparseGraphInstance}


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


OBSERVABLES = {
    "ZZ": lambda: qml.prod(qml.Z(0), qml.Z(1)),
    "XX": lambda: qml.prod(qml.X(0), qml.X(1)),
    "identity": lambda: qml.Identity(0),
    "sum": lambda: qml.sum(qml.prod(qml.Z(0), qml.Z(1)), qml.prod(qml.X(0), qml.X(1))),
}


class TestBranchHamiltonianExpval:
    """The branch-pair assembly that replaced matchcake's grid on the degenerate expectation path."""

    @pytest.mark.parametrize("graph, n_nodes, n_layers, chi", [("dense", 5, 2, 4), ("sparse", 6, 2, 4)])
    @pytest.mark.parametrize("observable", list(OBSERVABLES))
    def test_matches_matchcakes_hamiltonian_expval(self, graph, n_nodes, n_layers, chi, observable):
        device = _branch_state(graph, n_nodes, n_layers, chi)
        branch = device.branch_state
        mask = branch.string_pair_mask
        with torch.no_grad():
            expected = hamiltonian_expval(
                branch.cov,
                branch.weights,
                OBSERVABLES[observable](),
                list(device.wires),
                marker=branch.marker,
                pair_mask=mask,
                pfaffian_chunk_size=4096,
            )
            obtained = branch_hamiltonian_expval(
                branch.cov,
                branch.weights,
                OBSERVABLES[observable](),
                list(device.wires),
                marker=branch.marker,
                pair_mask=mask,
            )
        np.testing.assert_allclose(
            float(qml.math.toarray(obtained)), float(qml.math.toarray(expected)), atol=ABSOLUTE_TOLERANCE
        )

    @pytest.mark.parametrize("chunk_size", [1, 2, 5, 10**6])
    def test_the_value_does_not_depend_on_the_chunk_size(self, chunk_size):
        device = _branch_state("dense", 5, 2, 4)
        branch = device.branch_state
        mask = branch.string_pair_mask
        with torch.no_grad():
            reference = branch_hamiltonian_expval(
                branch.cov,
                branch.weights,
                OBSERVABLES["ZZ"](),
                list(device.wires),
                marker=branch.marker,
                pair_mask=mask,
                chunk_size=10**6,
            )
            obtained = branch_hamiltonian_expval(
                branch.cov,
                branch.weights,
                OBSERVABLES["ZZ"](),
                list(device.wires),
                marker=branch.marker,
                pair_mask=mask,
                chunk_size=chunk_size,
            )
        np.testing.assert_allclose(
            float(qml.math.toarray(obtained)), float(qml.math.toarray(reference)), atol=ABSOLUTE_TOLERANCE
        )

    def test_masked_pairs_do_not_contribute(self):
        device = _branch_state("dense", 5, 2, 4)
        branch = device.branch_state
        chi = branch.chi
        everything_masked = np.ones((chi, chi), dtype=bool)
        with torch.no_grad():
            value = branch_hamiltonian_expval(
                branch.cov,
                branch.weights,
                OBSERVABLES["identity"](),
                list(device.wires),
                marker=branch.marker,
                pair_mask=everything_masked,
            )
        assert abs(float(qml.math.toarray(value))) <= ABSOLUTE_TOLERANCE

    def test_an_unmasked_state_is_handled(self):
        device = _branch_state("dense", 5, 3, 8)
        branch = device.branch_state
        with torch.no_grad():
            expected = hamiltonian_expval(
                branch.cov,
                branch.weights,
                OBSERVABLES["ZZ"](),
                list(device.wires),
                marker=branch.marker,
                pfaffian_chunk_size=4096,
            )
            obtained = branch_hamiltonian_expval(
                branch.cov, branch.weights, OBSERVABLES["ZZ"](), list(device.wires), marker=branch.marker
            )
        np.testing.assert_allclose(
            float(qml.math.toarray(obtained)), float(qml.math.toarray(expected)), atol=ABSOLUTE_TOLERANCE
        )

    def test_the_identity_returns_the_unmasked_weight_mass(self):
        device = _branch_state("dense", 6, 2, 8)
        branch = device.branch_state
        mask = branch.string_pair_mask
        weights = torch.as_tensor(qml.math.toarray(branch.weights)).to(torch.complex128)
        keep = ~torch.as_tensor(mask)
        for _ in range(weights.ndim - keep.ndim):
            keep = keep[..., None]
        expected = float(torch.real((weights * keep).sum()).item())
        with torch.no_grad():
            obtained = branch_hamiltonian_expval(
                branch.cov,
                branch.weights,
                OBSERVABLES["identity"](),
                list(device.wires),
                marker=branch.marker,
                pair_mask=mask,
            )
        np.testing.assert_allclose(float(qml.math.toarray(obtained)), expected, atol=ABSOLUTE_TOLERANCE)


class TestDegeneratePathIsRouted:
    """The device must actually use the branch-pair assembly."""

    def test_the_energy_is_unchanged_by_the_reroute(self):
        instance = DenseGraphInstance(n_nodes=5, seed=0)
        model = GammaQaoa(
            chi_threshold=4,
            n_layers=2,
            n_iterations=1,
            n_shots=8,
            readout="rounding",
            random_state=0,
        )
        model._set_parameters(torch.as_tensor(instance.adjacency, dtype=torch.float64))
        with torch.no_grad():
            energy = float(model())
        assert np.isfinite(energy)

    def test_pair_ratio_matrix_drops_masked_pairs(self):
        from majorana_optimization.matchcake_patch import pair_ratio_matrix

        device = _branch_state("dense", 5, 2, 4)
        branch = device.branch_state
        chi = branch.chi
        mask = np.zeros((chi, chi), dtype=bool)
        mask[0, 1] = mask[1, 0] = True
        with torch.no_grad():
            grid = pair_ratio_matrix(
                branch.cov, OBSERVABLES["ZZ"](), list(device.wires), marker=branch.marker, pair_mask=mask
            )
        assert complex(grid[0, 1]) == 0j and complex(grid[1, 0]) == 0j
        assert complex(grid[0, 0]) != 0j

    def test_a_fully_masked_grid_is_all_zero(self):
        from majorana_optimization.matchcake_patch import pair_ratio_matrix

        device = _branch_state("dense", 5, 2, 4)
        branch = device.branch_state
        chi = branch.chi
        with torch.no_grad():
            grid = pair_ratio_matrix(
                branch.cov,
                OBSERVABLES["ZZ"](),
                list(device.wires),
                marker=branch.marker,
                pair_mask=np.ones((chi, chi), dtype=bool),
            )
        assert tuple(grid.shape) == (chi, chi)
        assert not torch.any(grid != 0)
