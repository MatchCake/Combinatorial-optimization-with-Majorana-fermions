from functools import cached_property
from typing import Any, Optional

import numpy as np
import pennylane as qml
import torch
from matchcake.typing import TensorLike
from matchcake.utils.torch_utils import to_numpy, to_tensor
from scipy.optimize import OptimizeResult


class TorchMaxcutModel(torch.nn.Module):
    DEFAULT_LEARNING_RATE = 1e-3
    DEFAULT_N_SHOTS = 8
    DEFAULT_OPTIMIZER = "Adam"
    DEFAULT_RANDOM_STATE = 0
    DEFAULT_N_ITERATIONS = 100
    DEFAULT_EARLY_STOPPING_PATIENCE = 10
    DEFAULT_EARLY_STOPPING_EPSILON = 1e-5

    def __init__(
        self,
        n_shots: int = DEFAULT_N_SHOTS,
        random_state: int = DEFAULT_RANDOM_STATE,
        optimizer: str = DEFAULT_OPTIMIZER,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        n_iterations: int = DEFAULT_N_ITERATIONS,
        early_stopping_patience: int = DEFAULT_EARLY_STOPPING_PATIENCE,
        early_stopping_epsilon: float = DEFAULT_EARLY_STOPPING_EPSILON,
        **kwargs,
    ):
        super().__init__()
        self.n_shots = n_shots
        self.random_state = random_state
        self.R_DTYPE = kwargs.pop("r_dtype", torch.float64)
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_epsilon = early_stopping_epsilon

        self.adj_matrix_: Optional[torch.Tensor] = None
        self.opt_: Optional[OptimizeResult] = None
        self._samples: Optional[np.ndarray] = None
        self.device_tracker_param = torch.nn.Parameter(torch.empty(0), requires_grad=False)

    def forward(self, **kwargs) -> Any:
        raise NotImplementedError

    def fit(self, x: TensorLike, *args, **kwargs) -> "TorchMaxcutModel":
        assert x.ndim == 2, f"x.ndim should be 2 (number of nodes, number of nodes)"
        assert x.shape[0] == x.shape[1], f"x.ndim should be 2 (number of nodes, number of nodes)"
        self._set_parameters(x, **kwargs)
        self.opt_ = OptimizeResult()
        self.opt_.fun = np.inf  # type: ignore
        self.opt_.history = []  # type: ignore
        self.to(dtype=self.R_DTYPE, device=self.device)
        best_params = to_numpy(torch.nn.utils.parameters_to_vector(self.parameters()))
        best_energy = np.inf
        optimizer = getattr(torch.optim, self.optimizer)(self.parameters(), lr=self.learning_rate)
        for i in range(self.n_iterations):
            self.train()
            optimizer.zero_grad()
            self.zero_grad()
            energy = self()
            self.opt_.fun = energy.item()  # type: ignore
            self.opt_.history.append(self.opt_.fun)  # type: ignore
            if np.isclose(self.opt_.fun, np.min(self.opt_.history)):
                best_params = to_numpy(torch.nn.utils.parameters_to_vector(self.parameters()))
                best_energy = self.opt_.fun
            if self._check_early_stopping():
                break
            energy.backward()
            optimizer.step()
            self.opt_.nit = i + 1  # type: ignore
        torch.nn.utils.vector_to_parameters(
            to_tensor(best_params, dtype=self.R_DTYPE, device=self.device), self.parameters()
        )
        self.opt_.fun = best_energy  # type: ignore
        self.eval()
        self.freeze()
        return self

    def get_sampled_max_cut_size(self, **kwargs) -> float:
        """The best cut over the shot bitstrings, with no post-processing.

        :param kwargs: forwarded to :meth:`sample`.
        :return: the best sampled cut weight.
        :rtype: float
        """
        if self._samples is None:
            self.sample(**kwargs)
        return np.max(self.sampled_cut_sizes)  # type: ignore

    def get_refined_max_cut_size(self, **kwargs) -> float:
        """The best sampled cut after 1-opt refinement to a locally optimal assignment.

        :param kwargs: forwarded to :meth:`sample`.
        :return: the refined best cut weight, never below :meth:`get_sampled_max_cut_size`.
        :rtype: float
        """
        from ...maxcut.one_opt_refinement import OneOptRefinement

        if self._samples is None:
            self.sample(**kwargs)
        weights = to_numpy(self.adj_matrix_).astype(float)
        best = np.asarray(self._samples)[int(np.argmax(self.sampled_cut_sizes))]  # type: ignore
        spins = 1.0 - 2.0 * np.asarray(best, dtype=float)
        _, energy, _ = OneOptRefinement().refine(weights, spins)
        return 0.5 * (0.5 * float(weights.sum()) - energy)

    def freeze(self):
        """Freezes the model by setting it to evaluation mode and disabling gradient computations.

        :return: The model instance with evaluation mode enabled and gradient computations disabled.
        :rtype: self
        """
        self.eval()
        self.requires_grad_(False)
        return self

    def get_cuts_from_bitstring(self, bitstring: TensorLike):
        """Compute the cut values of a graph for given bitstring representations.

        :param bitstring: A sequence of integers, with each integer representing the partition assignment of a graph
            node.
        :type bitstring: TensorLike
        :return: A NumPy array representing the cut values for each input bitstring.
        :rtype: numpy.ndarray
        """
        bitstring_tensor = to_numpy(bitstring, dtype=int).reshape((-1, self.n_nodes))
        mask_tensor = np.bitwise_xor(bitstring_tensor[..., :, None], bitstring_tensor[..., None, :])
        cuts = np.einsum("...ij,ij->...", mask_tensor, to_numpy(self.adj_matrix_)) / 2
        if len(qml.math.shape(bitstring)) == 1:
            return cuts.item()
        return cuts

    def _set_parameters(self, x: TensorLike, **kwargs):
        self.adj_matrix_ = to_tensor(x, dtype=torch.float64, device=self.device)
        return self

    def _check_early_stopping(self) -> bool:
        conditions = [
            len(self.opt_.history) > self.early_stopping_patience,  # type: ignore
            np.all(np.abs(np.diff(self.opt_.history[-self.early_stopping_patience :])) <= self.early_stopping_epsilon),  # type: ignore
        ]
        return all(conditions)

    @cached_property
    def observable(self):
        return qml.Hamiltonian(
            coeffs=[self.adj_matrix_[wires] for wires in zip(*np.triu_indices(self.n_qubits, k=1))],
            observables=[qml.Z(i) @ qml.Z(j) for i, j in zip(*np.triu_indices(self.n_qubits, k=1))],
        )

    @property
    def sampled_cut_sizes(self) -> Optional[np.ndarray]:
        if self._samples is None:
            return None
        return to_numpy(self.get_cuts_from_bitstring(self._samples))

    @property
    def n_qubits(self):
        return self.adj_matrix_.shape[0]

    @property
    def n_nodes(self):
        return self.n_qubits

    @property
    def wires(self):
        return list(range(self.n_qubits))

    @property
    def initial_state(self):
        return np.zeros(self.n_qubits, dtype=int)

    @property
    def device(self):
        """Provides the current device of the model parameters.

        :return: The device on which the model's parameters reside.
        :rtype: torch.device
        """
        return self.device_tracker_param.device
