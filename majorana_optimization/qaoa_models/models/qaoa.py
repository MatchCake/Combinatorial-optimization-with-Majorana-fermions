import itertools
from typing import Optional

import numpy as np
import pennylane as qml
import torch
from matchcake.typing import TensorLike
from matchcake.utils.torch_utils import to_numpy, to_tensor

from ...maxcut.correlation_rounding import CorrelationRounding
from ..utils.linear_ramp_angles import linear_ramp_angles
from .torch_maxcut import TorchMaxcutModel


class QAOA(TorchMaxcutModel):
    READOUTS = ("sampling", "rounding")
    MODEL_NAME = "QAOA"
    DEFAULT_N_LAYERS = 30
    DEFAULT_N_ROUND_HYPERPLANES = CorrelationRounding.DEFAULT_N_HYPERPLANES

    def __init__(
        self,
        n_layers: int = DEFAULT_N_LAYERS,
        n_shots: int = TorchMaxcutModel.DEFAULT_N_SHOTS,
        random_state: int = TorchMaxcutModel.DEFAULT_RANDOM_STATE,
        optimizer: str = TorchMaxcutModel.DEFAULT_OPTIMIZER,
        learning_rate: float = TorchMaxcutModel.DEFAULT_LEARNING_RATE,
        n_iterations: int = TorchMaxcutModel.DEFAULT_N_ITERATIONS,
        readout: str = "sampling",
        n_round_hyperplanes: int = DEFAULT_N_ROUND_HYPERPLANES,
        angle_jitter: float = 0.0,
        **kwargs,
    ):
        """:param n_layers: QAOA depth ``p``.
        :param n_shots: shots of the ``"sampling"`` read-out.
        :param random_state: seed of both the sampler and the rounding hyperplanes.
        :param optimizer: optimizer name forwarded to :class:`TorchMaxcutModel`.
        :param learning_rate: learning rate forwarded to :class:`TorchMaxcutModel`.
        :param n_iterations: optimization budget forwarded to :class:`TorchMaxcutModel`.
        :param readout: how the MaxCut partition is read out of the fitted state.
        :param n_round_hyperplanes: random hyperplanes drawn by the rounding read-out, on top of the deterministic
            leading-eigenvector candidate.
        :param angle_jitter: standard deviation of seeded Gaussian noise added to the linear-ramp initial angles.
        :param kwargs: forwarded to :class:`TorchMaxcutModel`.
        :raises ValueError: if ``readout`` is not one of :attr:`READOUTS`.
        """
        super().__init__(
            n_shots=n_shots,
            random_state=random_state,
            optimizer=optimizer,
            learning_rate=learning_rate,
            n_iterations=n_iterations,
            **kwargs,
        )
        if readout not in self.READOUTS:
            raise ValueError(f"unknown readout {readout!r}; expected one of {self.READOUTS}")
        self.n_layers = n_layers
        self.readout = str(readout)
        self.n_round_hyperplanes = int(n_round_hyperplanes)
        self.angle_jitter = float(angle_jitter)
        self.cut_size_: Optional[float] = None
        self.gamma_: Optional[torch.nn.Parameter] = None
        self.beta_: Optional[torch.nn.Parameter] = None

    def forward(self, **kwargs):
        self.to(dtype=self.R_DTYPE, device=self.device)
        qdevice = qml.device("lightning.qubit", wires=self.n_qubits)
        qnode = qml.QNode(self._expval_circuit, qdevice)
        return qnode().to(self.R_DTYPE)

    def sample(self, **kwargs) -> torch.Tensor:
        """Draw shots from the fitted state.

        :param kwargs: ``n_shots`` overrides the model's shot count; ``seed_offset`` shifts the device seed, which is
            so that every batch of a batched draw differs.
        :return: the samples as an ``(n_shots, n_qubits)`` tensor.
        :rtype: torch.Tensor
        """
        n_shots = int(kwargs.get("n_shots", self.n_shots))
        seed = int(self.random_state) + int(kwargs.get("seed_offset", 0))
        self.to(dtype=self.R_DTYPE, device=self.device)
        with torch.no_grad():
            qdevice = qml.device("lightning.qubit", wires=self.n_qubits, seed=seed)
            qnode = qml.set_shots(qml.QNode(self._samples_circuit, qdevice), shots=n_shots)
            samples = qnode()
        self._samples = to_numpy(samples, dtype=int)
        return samples

    def get_sampled_max_cut_size(self, **kwargs) -> float:
        """The model's best cut, through the configured read-out path.

        :param kwargs: forwarded to :meth:`cut_size` or to the inherited sampler.
        :return: the best cut weight.
        :rtype: float
        """
        if self.readout not in self.READOUTS:
            raise ValueError(f"unknown readout {self.readout!r}; expected one of {self.READOUTS}")
        if self.readout == "rounding":
            return self.cut_size(**kwargs)
        self.cut_raw_ = None
        self.n_1opt_flips_ = None
        return float(super().get_sampled_max_cut_size(**kwargs))

    def cut_size(self, **kwargs) -> float:
        """The best hyperplane rounding of the two-point correlation matrix ``M_ij = <Z_i Z_j>``.

        :param kwargs: forwarded to :meth:`correlation_matrix`.
        :return: the best rounded cut weight.
        :rtype: float
        :raises ValueError: if any edge weight is negative, where the Goemans-Williamson guarantee fails.
        """
        rounding = CorrelationRounding(
            n_hyperplanes=self.n_round_hyperplanes,
            random_state=int(self.random_state),
            rounding_checkpoints=getattr(self, "rounding_checkpoints", None),
        )
        self.cut_size_ = rounding.cut_size(self.correlation_matrix(**kwargs), self.adj_matrix_)
        self.rounded_partition_ = [int((1.0 - float(spin)) / 2.0) for spin in rounding.partition_]
        self.cut_at_budget_ = dict(rounding.cut_at_budget_)
        self.cut_1opt_at_budget_ = dict(rounding.cut_1opt_at_budget_)
        self.cut_raw_ = rounding.cut_raw_
        self.n_1opt_flips_ = rounding.n_1opt_flips_
        return self.cut_size_

    def correlation_matrix(self, **kwargs) -> torch.Tensor:
        """The two-point matrix ``M_ij = <Z_i Z_j>`` of the current state.

        :param kwargs: ignored (accepted for read-out signature parity with the gammaQAOA models).
        :return: the symmetric ``(n_qubits, n_qubits)`` correlation matrix, detached.
        :rtype: torch.Tensor
        """
        self.to(dtype=self.R_DTYPE, device=self.device)
        with torch.no_grad():
            qdevice = qml.device("lightning.qubit", wires=self.n_qubits)
            values = qml.QNode(self._correlations_circuit, qdevice)()
        values = values if isinstance(values, (list, tuple)) else (values,)
        correlations = torch.eye(self.n_qubits, dtype=torch.float64, device=self.device)
        for (first, second), value in zip(itertools.combinations(range(self.n_qubits), 2), values):
            correlations[first, second] = float(value)
            correlations[second, first] = float(value)
        return correlations

    def _correlations_circuit(self):
        _ = list(self._core_circuit_gen())
        return [
            qml.expval(qml.Z(first) @ qml.Z(second))
            for first, second in itertools.combinations(range(self.n_qubits), 2)
        ]

    def _expval_circuit(self):
        _ = list(self._core_circuit_gen())
        return qml.expval(self.observable)

    def _samples_circuit(self):
        _ = list(self._core_circuit_gen())
        return qml.sample(wires=self.wires)

    def _core_circuit_gen(self):
        yield qml.BasisState(self.initial_state, wires=self.wires)
        for i in range(self.n_qubits):
            yield qml.Hadamard(wires=i)
        for i in range(self.n_layers):
            yield from itertools.chain(self._cost_circuit_gen(i), self._mixer_circuit_gen(i))
        return

    def _mixer_circuit_gen(self, layer_idx: int):
        """The mixer layer ``layer_idx``."""
        beta = self.beta_[layer_idx]  # type: ignore
        for i in range(self.n_qubits):
            yield qml.RX(2 * beta, wires=i)
        return

    def _cost_circuit_gen(self, layer_idx: int):
        r"""The cost layer ``layer_idx``.

        .. math:: \prod_{p} \prod_{(i,j) \in E} R_{Z_{i}Z_{j}}(\gamma_p) R_{Z_{i}Z_{j}} = \exp{i\gamma_p Z_i \otimes
        Z_j}
        """
        gamma = self.gamma_[layer_idx]  # type: ignore
        for wires in zip(*np.triu_indices(self.n_qubits, k=1)):
            yield qml.IsingZZ(gamma * self.adj_matrix_[wires], wires=wires)  # type: ignore
        qml.Barrier()
        return

    def _set_parameters(self, x: TensorLike, **kwargs):
        super()._set_parameters(x, **kwargs)
        gammas, betas = linear_ramp_angles(self.n_layers)
        if self.angle_jitter > 0.0:
            rng = np.random.RandomState(self.random_state)
            gammas = gammas + rng.normal(0.0, self.angle_jitter, size=gammas.shape)
            betas = betas + rng.normal(0.0, self.angle_jitter, size=betas.shape)
        self.gamma_ = torch.nn.Parameter(to_tensor(gammas, dtype=self.R_DTYPE))
        self.beta_ = torch.nn.Parameter(to_tensor(betas, dtype=self.R_DTYPE))
        return self
