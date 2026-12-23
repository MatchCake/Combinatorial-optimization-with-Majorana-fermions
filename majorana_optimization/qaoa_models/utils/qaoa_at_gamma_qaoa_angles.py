import itertools
from typing import Sequence, Tuple

import numpy as np
import pennylane as qml
import torch

from ...maxcut import CorrelationRounding
from ..models.qaoa import QAOA


class QaoaAtGammaQaoaAngles:
    """The exact statevector QAOA evaluated at the angles a gammaQAOA model was optimized to.

    :param adjacency: the instance's weighted adjacency matrix.
    :param n_layers: the QAOA depth ``p`` the angles were optimized at.
    :param random_state: seed of the rounding hyperplanes, so a read-out here matches the gammaQAOA job's.
    :param n_round_hyperplanes: hyperplane budget of :meth:`cut`.
    """

    GAMMA_RATIO: float = 2.0
    DEFAULT_N_ROUND_HYPERPLANES: int = 256

    def __init__(
        self,
        adjacency: np.ndarray,
        n_layers: int,
        random_state: int = 0,
        n_round_hyperplanes: int = DEFAULT_N_ROUND_HYPERPLANES,
    ) -> None:
        """:param adjacency: the instance's weighted adjacency matrix."""
        self.adjacency = np.asarray(adjacency, dtype=np.float64)
        self.n_layers = int(n_layers)
        self.random_state = int(random_state)
        self.n_round_hyperplanes = int(n_round_hyperplanes)

    def energy(self, gamma: Sequence[float], beta: Sequence[float]) -> float:
        """The exact ``<H_C>`` of the QAOA state prepared by a gammaQAOA model's angles.

        :param gamma: the gammaQAOA model's cost angles, in its convention (see :attr:`GAMMA_RATIO`).
        :param beta: the gammaQAOA model's mixer angles.
        :return: the exact QAOA energy at those angles.
        :rtype: float
        """
        model = self._numpy_model(gamma, beta)
        qdevice = qml.device("lightning.qubit", wires=model.n_qubits)
        return float(qml.QNode(model._expval_circuit, qdevice)())

    def cut(self, gamma: Sequence[float], beta: Sequence[float]) -> float:
        """The 1-opt refined rounded MaxCut weight read out of that same exact QAOA state.

        :param gamma: the gammaQAOA model's cost angles, in its convention.
        :param beta: the gammaQAOA model's mixer angles.
        :return: the best rounded cut weight, after 1-opt.
        :rtype: float
        """
        return self.cuts(gamma, beta)[1]

    def cuts(self, gamma: Sequence[float], beta: Sequence[float]) -> Tuple[float, float]:
        """Both read-out regimes of that same exact QAOA state, from one rounding.

        :param gamma: the gammaQAOA model's cost angles, in its convention.
        :param beta: the gammaQAOA model's mixer angles.
        :return: ``(raw, refined)`` best rounded cut weights, the first before 1-opt touched the winner.
        :rtype: Tuple[float, float]
        """
        model = self._numpy_model(gamma, beta)
        qdevice = qml.device("lightning.qubit", wires=model.n_qubits)
        values = qml.QNode(model._correlations_circuit, qdevice)()
        values = values if isinstance(values, (list, tuple)) else (values,)
        correlations = torch.eye(model.n_qubits, dtype=torch.float64)
        for (first, second), value in zip(itertools.combinations(range(model.n_qubits), 2), values):
            correlations[first, second] = float(value)
            correlations[second, first] = float(value)
        rounding = CorrelationRounding(
            n_hyperplanes=self.n_round_hyperplanes,
            random_state=self.random_state,
        )
        refined = float(rounding.cut_size(correlations, torch.as_tensor(self.adjacency, dtype=torch.float64)))
        return float(rounding.cut_raw_), refined

    def _numpy_model(self, gamma: Sequence[float], beta: Sequence[float]) -> QAOA:
        """A fresh QAOA whose gate parameters are numpy, so ``lightning.qubit`` stays in double precision.

        :param gamma: the gammaQAOA model's cost angles, in its convention.
        :param beta: the gammaQAOA model's mixer angles.
        :return: the parameterized model, ready for one QNode execution.
        :rtype: QAOA
        """
        gamma_values = np.asarray(gamma, dtype=np.float64).reshape(-1)
        beta_values = np.asarray(beta, dtype=np.float64).reshape(-1)
        if gamma_values.size != self.n_layers or beta_values.size != self.n_layers:
            raise ValueError(
                f"expected {self.n_layers} angles per parameter, got {gamma_values.size} gamma "
                f"and {beta_values.size} beta"
            )
        model = QAOA(
            n_layers=self.n_layers,
            n_iterations=1,
            n_shots=None,
            n_round_hyperplanes=self.n_round_hyperplanes,
            readout="rounding",
            random_state=self.random_state,
        )
        model._set_parameters(torch.as_tensor(self.adjacency, dtype=torch.float64))
        del model.gamma_, model.beta_
        model.adj_matrix_ = self.adjacency
        model.gamma_ = gamma_values * self.GAMMA_RATIO
        model.beta_ = beta_values
        return model
