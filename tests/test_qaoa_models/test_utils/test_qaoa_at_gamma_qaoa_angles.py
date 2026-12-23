import itertools
from typing import Tuple

import numpy as np
import pennylane as qml
import pytest
import torch

from majorana_optimization.graphs import GRAPH_REGISTRY
from majorana_optimization.maxcut import CorrelationRounding
from majorana_optimization.models import GammaQaoa, GammaQaoaFswap
from majorana_optimization.qaoa_models import QAOA
from majorana_optimization.qaoa_models.utils.qaoa_at_gamma_qaoa_angles import QaoaAtGammaQaoaAngles
from tests.configs import ABSOLUTE_TOLERANCE, LOOSE_TOLERANCE

N_NODES = 8
N_LAYERS = 2


def _cycle_adjacency(n_nodes: int, seed: int) -> np.ndarray:
    """A weighted cycle, the graph on which the gammaQAOA simulation is provably exact (``chi = 1``).

    :param n_nodes: number of nodes.
    :param seed: seed of the edge weights.
    :return: the symmetric adjacency matrix.
    :rtype: np.ndarray
    """
    rng = np.random.RandomState(seed)
    adjacency = np.zeros((n_nodes, n_nodes))
    for node in range(n_nodes):
        weight = rng.uniform(0.5, 1.5)
        adjacency[node, (node + 1) % n_nodes] = weight
        adjacency[(node + 1) % n_nodes, node] = weight
    return adjacency


def _angles(seed: int, n_layers: int = N_LAYERS) -> Tuple[np.ndarray, np.ndarray]:
    """Reproducible gammaQAOA-convention angles.

    :param seed: seed of the draw.
    :param n_layers: the depth.
    :return: the ``(gamma, beta)`` pair.
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    rng = np.random.RandomState(seed)
    return rng.uniform(0.0, np.pi, size=n_layers), rng.uniform(0.0, np.pi, size=n_layers)


class TestQaoaAtGammaQaoaAngles:
    """The exact statevector QAOA evaluated at a gammaQAOA model's own angles."""

    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize("model_class", [GammaQaoa, GammaQaoaFswap])
    def test_matches_the_branched_energy_on_a_cycle(self, seed: int, model_class: type) -> None:
        """On a cycle the gammaQAOA simulation is exact, so both accounts of the state must agree."""
        adjacency = _cycle_adjacency(N_NODES, seed)
        gamma, beta = _angles(seed)
        model = model_class(chi_threshold=1, n_layers=N_LAYERS, n_iterations=1, prune_tol=0.0)
        model._set_parameters(torch.as_tensor(adjacency, dtype=torch.float64))
        with torch.no_grad():
            model.gamma_.copy_(torch.as_tensor(gamma, dtype=torch.float64))
            model.beta_.copy_(torch.as_tensor(beta, dtype=torch.float64))
            branched = float(model())
        evaluated = QaoaAtGammaQaoaAngles(adjacency, N_LAYERS, random_state=seed).energy(gamma, beta)
        np.testing.assert_allclose(evaluated, branched, atol=ABSOLUTE_TOLERANCE)

    def test_inverts_the_transfer_convention(self) -> None:
        """The QAOA angle is twice the gammaQAOA angle, the inverse of the transfer."""
        adjacency = _cycle_adjacency(N_NODES, 3)
        gamma, beta = _angles(3)
        reference = QAOA(n_layers=N_LAYERS, n_iterations=1, n_shots=None, random_state=0)
        reference._set_parameters(torch.as_tensor(adjacency, dtype=torch.float64))
        with torch.no_grad():
            reference.gamma_.copy_(torch.as_tensor(gamma * QaoaAtGammaQaoaAngles.GAMMA_RATIO, dtype=torch.float64))
            reference.beta_.copy_(torch.as_tensor(beta, dtype=torch.float64))
            expected = float(reference())
        evaluated = QaoaAtGammaQaoaAngles(adjacency, N_LAYERS, random_state=0).energy(gamma, beta)
        np.testing.assert_allclose(evaluated, expected, atol=LOOSE_TOLERANCE)

    def test_evaluates_in_double_precision(self) -> None:
        """The evaluation is exact where a torch-parameterized forward of the same circuit is not."""
        adjacency = _cycle_adjacency(N_NODES, 4)
        gamma, beta = _angles(4)
        model = GammaQaoa(chi_threshold=1, n_layers=N_LAYERS, n_iterations=1, prune_tol=0.0)
        model._set_parameters(torch.as_tensor(adjacency, dtype=torch.float64))
        with torch.no_grad():
            model.gamma_.copy_(torch.as_tensor(gamma, dtype=torch.float64))
            model.beta_.copy_(torch.as_tensor(beta, dtype=torch.float64))
            exact = float(model())
        evaluated = QaoaAtGammaQaoaAngles(adjacency, N_LAYERS, random_state=4).energy(gamma, beta)
        assert abs(evaluated - exact) < ABSOLUTE_TOLERANCE

    def test_cut_is_a_valid_cut_of_the_instance(self) -> None:
        """The rounded read-out returns a real cut weight of the graph, bounded by its total weight."""
        adjacency = _cycle_adjacency(N_NODES, 5)
        gamma, beta = _angles(5)
        evaluator = QaoaAtGammaQaoaAngles(adjacency, N_LAYERS, random_state=5, n_round_hyperplanes=16)
        cut = evaluator.cut(gamma, beta)
        assert 0.0 <= cut <= 0.5 * float(adjacency.sum())

    def test_rejects_an_angle_count_that_is_not_the_depth(self) -> None:
        """A wrong-length angle vector is refused rather than silently truncated to the depth."""
        adjacency = _cycle_adjacency(N_NODES, 6)
        gamma, beta = _angles(6, n_layers=N_LAYERS + 1)
        with pytest.raises(ValueError, match="angles per parameter"):
            QaoaAtGammaQaoaAngles(adjacency, N_LAYERS, random_state=6).energy(gamma, beta)

    def test_uses_the_registered_graph_instances(self) -> None:
        """A chordal cycle at zero chords is a plain cycle, so the exactness control holds there too."""
        instance = GRAPH_REGISTRY["chordal_cycle"](N_NODES, 7, n_chords=0)
        gamma, beta = _angles(7)
        model = GammaQaoa(chi_threshold=1, n_layers=N_LAYERS, n_iterations=1, prune_tol=0.0)
        model._set_parameters(torch.as_tensor(instance.adjacency, dtype=torch.float64))
        with torch.no_grad():
            model.gamma_.copy_(torch.as_tensor(gamma, dtype=torch.float64))
            model.beta_.copy_(torch.as_tensor(beta, dtype=torch.float64))
            branched = float(model())
        evaluated = QaoaAtGammaQaoaAngles(instance.adjacency, N_LAYERS, random_state=7).energy(gamma, beta)
        np.testing.assert_allclose(evaluated, branched, atol=ABSOLUTE_TOLERANCE)

    def test_cuts_returns_the_raw_cut_below_the_refined_one(self) -> None:
        """Both regimes come back from one call, ordered as 1-opt can only order them."""
        adjacency = _cycle_adjacency(N_NODES, 8)
        gamma, beta = _angles(8)
        evaluator = QaoaAtGammaQaoaAngles(adjacency, N_LAYERS, random_state=8, n_round_hyperplanes=16)
        raw, refined = evaluator.cuts(gamma, beta)
        assert 0.0 <= raw <= refined + ABSOLUTE_TOLERANCE
        assert refined <= 0.5 * float(adjacency.sum())

    def test_cut_is_the_refined_half_of_cuts(self) -> None:
        """:meth:`QaoaAtGammaQaoaAngles.cut` did not change meaning when the raw regime was added."""
        adjacency = _cycle_adjacency(N_NODES, 9)
        gamma, beta = _angles(9)
        evaluator = QaoaAtGammaQaoaAngles(adjacency, N_LAYERS, random_state=9, n_round_hyperplanes=16)
        np.testing.assert_allclose(evaluator.cut(gamma, beta), evaluator.cuts(gamma, beta)[1], atol=0.0)

    def test_both_regimes_come_from_one_rounding(self) -> None:
        """The raw cut is the refined winner scored before its flips, not a second independent rounding."""
        adjacency = _cycle_adjacency(N_NODES, 10)
        gamma, beta = _angles(10)
        evaluator = QaoaAtGammaQaoaAngles(adjacency, N_LAYERS, random_state=10, n_round_hyperplanes=16)
        raw, _ = evaluator.cuts(gamma, beta)
        model = evaluator._numpy_model(gamma, beta)
        qdevice = qml.device("lightning.qubit", wires=model.n_qubits)
        values = qml.QNode(model._correlations_circuit, qdevice)()
        values = values if isinstance(values, (list, tuple)) else (values,)
        correlations = torch.eye(model.n_qubits, dtype=torch.float64)
        for (first, second), value in zip(itertools.combinations(range(model.n_qubits), 2), values):
            correlations[first, second] = float(value)
            correlations[second, first] = float(value)
        unrefined = CorrelationRounding(n_hyperplanes=16, random_state=10, one_opt=False)
        expected = unrefined.cut_size(correlations, torch.as_tensor(adjacency, dtype=torch.float64))
        np.testing.assert_allclose(raw, expected, atol=ABSOLUTE_TOLERANCE)
