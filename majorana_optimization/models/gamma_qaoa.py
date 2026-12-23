from typing import Generator, List, Optional

import numpy as np
import pennylane as qml
import torch

from ..matchcake_patch import LongRangeRxx, SwapAugmentedFermionicDevicePatch
from ..maxcut.correlation_rounding import CorrelationRounding
from ..qaoa_models.models.matchgate_qaoa import MatchgateQaoaMaxcutModel
from ..qaoa_models.utils.boundary_transport import boundary_ising_transport_ops
from ..qaoa_models.utils.linear_ramp_angles import linear_ramp_angles


class GammaQaoa(MatchgateQaoaMaxcutModel):
    """gammaQAOA-truncation: exact simulation of QAOA as a sum of Gaussian branches, truncated to a Gaussian-rank budget."""

    MODEL_NAME = "gammaQAOA-truncation"
    DEFAULT_CHI_THRESHOLD = 4096
    READOUTS = ("rounding", "sampling")
    DEFAULT_N_ROUND_HYPERPLANES = 256
    PFAFFIAN_CHUNK_SIZE = 4096
    CORRELATION_BATCH_SIZE = 32
    DEFAULT_OPTIMIZER = "Adam"

    def __init__(
        self,
        chi_threshold: int = DEFAULT_CHI_THRESHOLD,
        angle_jitter: float = 0.0,
        readout: str = "rounding",
        n_round_hyperplanes: int = DEFAULT_N_ROUND_HYPERPLANES,
        prune_tol: Optional[float] = None,
        **kwargs,
    ) -> None:
        """:param chi_threshold: maximum number of Gaussian branches kept after each branching event.
        :param angle_jitter: standard deviation of seeded Gaussian noise added to the linear-ramp initial angles.
        :param readout: how the MaxCut partition is read out of the fitted state.
        :param n_round_hyperplanes: random hyperplanes drawn by the rounding read-out, on top of the deterministic
            leading-eigenvector candidate.
        :param prune_tol: relative dead-branch tolerance of every device this model builds; ``None`` (the default)
            leaves the device's own default.
        :param kwargs: forwarded to :class:`MatchgateQaoaMaxcutModel` (``n_layers``, ``n_iterations``, ...).
        :raises ValueError: if ``readout`` is not one of :attr:`READOUTS`.
        """
        kwargs.setdefault("optimizer", self.DEFAULT_OPTIMIZER)
        super().__init__(**kwargs)
        if readout not in self.READOUTS:
            raise ValueError(f"unknown readout {readout!r}; expected one of {self.READOUTS}")
        self.chi_threshold = int(chi_threshold)
        self.angle_jitter = float(angle_jitter)
        self.readout = str(readout)
        self.n_round_hyperplanes = int(n_round_hyperplanes)
        self.prune_tol: Optional[float] = None if prune_tol is None else float(prune_tol)
        self.cut_size_: Optional[float] = None
        self.chi_recorded_: int = 1
        self.n_pruned_: int = 0

    def _saved_tensor_placement(self) -> object:
        """Where autograd keeps the forward's saved tensors: on the host for a CUDA model, unless told otherwise.

        :return: a context manager.
        :rtype: object
        """
        import contextlib
        import os

        from .saved_tensor_offload import SavedTensorOffload

        setting = os.environ.get("MAJORANA_OFFLOAD_SAVED_TENSORS", "").strip().lower()
        if setting in ("0", "false", "no", "off"):
            return contextlib.nullcontext()
        if setting in ("1", "true", "yes", "on"):
            return SavedTensorOffload(0)
        device = self._model_device()
        if getattr(device, "type", "cpu") != "cuda":
            return contextlib.nullcontext()
        try:
            fraction = float(os.environ.get("MAJORANA_OFFLOAD_GPU_FRACTION", "0.5"))
        except ValueError:
            fraction = float("nan")
        if not 0.0 <= fraction <= 1.0:
            import warnings

            warnings.warn(
                f"MAJORANA_OFFLOAD_GPU_FRACTION={os.environ.get('MAJORANA_OFFLOAD_GPU_FRACTION')!r} unusable; using 0.5"
            )
            fraction = 0.5
        return SavedTensorOffload.for_device(device, fraction)

    def forward(self, **kwargs) -> torch.Tensor:
        """Evaluate the variational energy on the device and record the rank diagnostics.

        :return: the cost expectation ``<sum_ij w_ij X_i X_j>`` as a differentiable scalar.
        :rtype: torch.Tensor
        """
        device = self.get_new_nif_device()
        n_edges = len(self._bare_edge_list())
        with self._saved_tensor_placement():
            device.execute_generator(
                self._core_circuit_gen(device=device),
                reset=True,
                apply=True,
                n_ops=self.n_layers * (n_edges * (2 * self.n_qubits) + self.n_qubits) + 2,
                gc_op=True,
            )
            energy = qml.math.real(device.exact_expval(self._bare_cost_observable()))
        self.chi_recorded_ = int(device.chi_recorded_)
        self.n_pruned_ = int(device.n_pruned_)
        return energy if isinstance(energy, torch.Tensor) else torch.as_tensor(energy, dtype=self.R_DTYPE)

    def _model_device(self) -> Optional[torch.device]:
        """The torch device this model's tensors live on, or ``None`` when that is the CPU.

        :return: the model's CUDA device, or ``None`` on CPU.
        :rtype: Optional[torch.device]
        """
        for tensor in list(self.parameters()) + list(self.buffers()):
            if isinstance(tensor, torch.Tensor) and tensor.device.type != "cpu":
                return tensor.device
        return None

    def get_new_nif_device(self, **kwargs) -> SwapAugmentedFermionicDevicePatch:
        """The device carrying the model's Gaussian-rank budget.

        :param kwargs: forwarded device options (``shots``).
        :return: a fresh patched branch device.
        :rtype: SwapAugmentedFermionicDevicePatch
        """
        kwargs.setdefault("show_progress", False)
        kwargs.setdefault("pfaffian_chunk_size", self.PFAFFIAN_CHUNK_SIZE)
        if self.prune_tol is not None:
            kwargs.setdefault("prune_tol", self.prune_tol)
        kwargs.setdefault("torch_device", self._model_device())
        return SwapAugmentedFermionicDevicePatch(
            wires=self.wires,
            r_dtype=torch.float64,
            c_dtype=torch.complex128,
            chi_threshold=self.chi_threshold,
            **kwargs,
        )

    def cut_size(self, **kwargs) -> float:
        """The best hyperplane rounding of the two-point correlation matrix ``M_ij = <X_i X_j>``.

        :return: the best rounded cut weight.
        :rtype: float
        :raises ValueError: if any edge weight is negative, where the Goemans-Williamson guarantee ``E[cut] = sum_ij
            w_ij arccos(M_ij) / pi >= 0.87856 <cut>`` fails.
        """
        rounding = CorrelationRounding(
            n_hyperplanes=self.n_round_hyperplanes,
            random_state=int(self.random_state),
            rounding_checkpoints=getattr(self, "rounding_checkpoints", None),
        )
        self.cut_size_ = rounding.cut_size(self.correlation_matrix(**kwargs), self.adj_matrix_)
        circuit_bits = torch.as_tensor(
            [[int((1.0 - float(spin)) / 2.0) for spin in rounding.partition_]], dtype=torch.int64
        )
        self.rounded_partition_ = [int(bit) for bit in circuit_bits[0]]
        self.cut_at_budget_ = dict(rounding.cut_at_budget_)
        self.cut_1opt_at_budget_ = dict(rounding.cut_1opt_at_budget_)
        self.cut_raw_ = rounding.cut_raw_
        self.n_1opt_flips_ = rounding.n_1opt_flips_
        return self.cut_size_

    def correlation_matrix(self, **kwargs) -> torch.Tensor:
        """The two-point matrix ``M_ij = <X_i X_j>`` of the current state, in the circuit frame.

        :return: the symmetric ``(n_qubits, n_qubits)`` correlation matrix, detached.
        :rtype: torch.Tensor
        """
        pending = [(first, second) for first in range(self.n_qubits) for second in range(first + 1, self.n_qubits)]
        correlations = torch.eye(self.n_qubits, dtype=torch.float64, device=self.adj_matrix_.device)
        n_edges = len(self._bare_edge_list())
        self._prepare_replay()
        with torch.no_grad():
            device = self.get_new_nif_device()
            device.execute_generator(
                self._core_circuit_gen(),
                reset=True,
                apply=True,
                n_ops=self.n_layers * (n_edges * (2 * self.n_qubits) + self.n_qubits) + 2,
                gc_op=True,
            )
            for start in range(0, len(pending), self.CORRELATION_BATCH_SIZE):
                batch = pending[start : start + self.CORRELATION_BATCH_SIZE]
                values = device.exact_expvals([qml.X(first) @ qml.X(second) for first, second in batch])
                for (first, second), value in zip(batch, [float(entry) for entry in qml.math.real(values)]):
                    correlations[first, second] = value
                    correlations[second, first] = value
        return 0.5 * (correlations + correlations.T)

    STATEVECTOR_MAX_QUBITS: int = 24

    def sampling_statevector(self) -> np.ndarray:
        """The model's own state as a dense statevector, reconstructed from its surviving branch.

        :return: the normalised statevector of the model's own state.
        :rtype: np.ndarray
        :raises NotImplementedError: if the register is too large, or if more than one branch survives.
        """
        from matchcake.operations import SptmCompZX

        from ..matchcake_patch import LongRangeRxx as _LongRangeRxx
        from ..qaoa_models.utils.boundary_transport import fswap_transport_ops

        n_qubits = int(self.n_qubits)
        if n_qubits > self.STATEVECTOR_MAX_QUBITS:
            raise NotImplementedError(
                f"{self.MODEL_NAME} samples through an exact statevector, which is 2^{n_qubits} "
                f"amplitudes here and past the {self.STATEVECTOR_MAX_QUBITS}-qubit cap. Only this "
                "read-out is limited this way; use readout='rounding' (cut_size), which has no ceiling."
            )
        device = self.get_new_nif_device()
        with torch.no_grad():
            device.execute_generator(
                self._core_circuit_gen(device=device),
                reset=True,
                apply=True,
                n_ops=self.n_layers * (len(self._bare_edge_list()) * (2 * n_qubits) + n_qubits) + 2,
                gc_op=True,
            )
            state = device.branch_state
            histories = list(getattr(state, "histories", []) or [])
        if len(histories) != 1:
            raise NotImplementedError(
                f"{self.MODEL_NAME} statevector sampling is implemented for a single surviving branch "
                f"(chi = 1); this state has chi = {len(histories)}. The chi > 1 state is a weighted "
                "superposition of that many branch circuits and needs the branch weights summed in, which "
                "is not implemented. Use chi_threshold=1, or readout='rounding'."
            )
        decisions = list(histories[0])

        self._prepare_replay()
        with torch.no_grad():
            raw_ops = list(self._core_circuit_gen(device=None))
        ops = []
        for op in raw_ops:
            if isinstance(op, SptmCompZX):
                lower_wire, upper_wire = op.wires.tolist()
                first, last = min(lower_wire, upper_wire), max(lower_wire, upper_wire) + 1
                ops.extend(fswap_transport_ops(first, last, reverse=lower_wire > upper_wire))
            else:
                ops.append(op)
        simulator = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(simulator)
        def circuit():
            qml.BasisState(np.zeros(n_qubits, dtype=int), wires=range(n_qubits))
            cursor = 0
            for op in ops:
                if isinstance(op, _LongRangeRxx):
                    if cursor >= len(decisions):
                        raise RuntimeError(
                            "more branching events in the replayed stream than recorded decisions: the "
                            "op stream and branch_state.histories have gone out of step"
                        )
                    if decisions[cursor] == 1:
                        qml.PauliX(wires=op.wires[0])
                        qml.PauliX(wires=op.wires[1])
                    cursor += 1
                else:
                    qml.apply(op)
            return qml.state()

        vector = np.asarray(circuit(), dtype=np.complex128)
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            raise RuntimeError("the replayed branch circuit produced a zero state")
        return vector / norm

    def sample(self, **kwargs) -> torch.Tensor:
        """Sample the MaxCut partition by rotating the model's own state into the X basis.

        :param kwargs: ``n_shots`` overrides the model's shot count.
        :return: the samples as an ``(n_shots, n_qubits)`` integer tensor.
        :rtype: torch.Tensor
        :raises NotImplementedError: if the register is too large, or more than one branch survives.
        """
        n_qubits = int(self.n_qubits)
        n_shots = int(kwargs.get("n_shots", self.n_shots))
        seed = int(self.random_state) + int(kwargs.get("seed_offset", 0))
        vector = self.sampling_statevector()

        simulator = qml.device("default.qubit", wires=n_qubits, seed=seed)

        @qml.set_shots(shots=n_shots)
        @qml.qnode(simulator)
        def rotated():
            qml.StatePrep(vector, wires=range(n_qubits))
            for qubit in range(n_qubits):
                qml.Hadamard(wires=qubit)
            return qml.sample()

        samples = np.atleast_2d(np.asarray(rotated(), dtype=int)).reshape(n_shots, n_qubits)
        self._samples = samples
        return torch.as_tensor(samples, dtype=torch.int64)

    def get_sampled_max_cut_size(self, **kwargs) -> float:
        """The model's best cut, through the configured read-out path.

        :param kwargs: forwarded to :meth:`sample` and :meth:`cut_size`.
        :return: the best cut weight.
        :rtype: float
        """
        if self.readout == "sampling":
            self.sample(**kwargs)
        return self.cut_size(**kwargs)

    def _prepare_replay(self) -> None:
        """Reset any per-pass replay state before re-running the circuit on a fresh device."""

    def _set_parameters(self, x: "torch.Tensor", **kwargs) -> "GammaQaoa":
        """Install the problem and the linear-ramp initial angles shared with the QAOA baseline.

        :param x: the problem adjacency matrix.
        :param kwargs: forwarded execution options.
        :return: ``self``.
        :rtype: GammaQaoa
        """
        super()._set_parameters(x, **kwargs)
        gammas, betas = linear_ramp_angles(self.n_layers)
        if self.angle_jitter > 0.0:
            rng = np.random.RandomState(self.random_state)
            gammas = gammas + rng.normal(0.0, self.angle_jitter, size=gammas.shape)
            betas = betas + rng.normal(0.0, self.angle_jitter, size=betas.shape)
        self.gamma_ = torch.nn.Parameter(torch.as_tensor(gammas, dtype=self.R_DTYPE, device=self.device))
        self.beta_ = torch.nn.Parameter(torch.as_tensor(betas, dtype=self.R_DTYPE, device=self.device))
        self.n_nonfinite_grad_ = 0

        def _guard(gradient: torch.Tensor) -> torch.Tensor:
            if not bool(torch.isfinite(gradient).all()):
                self.n_nonfinite_grad_ += 1
            return torch.nan_to_num(gradient, nan=0.0, posinf=0.0, neginf=0.0)

        for parameter in (self.gamma_, self.beta_):
            parameter.register_hook(_guard)
        return self

    def _bare_edge_list(self) -> List[List[int]]:
        """The non-zero edges of the circuit-frame adjacency, as upper-triangle index pairs.

        :return: the edge list.
        :rtype: List[List[int]]
        """
        circuit_adjacency = self.adj_matrix_
        triu = torch.triu_indices(self.n_qubits, self.n_qubits, offset=1, device=circuit_adjacency.device)
        values = circuit_adjacency[triu[0], triu[1]]
        mask = ~torch.isclose(values, torch.zeros_like(values), atol=1e-12)
        return triu.T[mask].tolist()

    def _bare_cost_observable(self) -> "qml.Hamiltonian":
        """The bare rotated cost ``sum_ij w_ij X_i X_j`` in the circuit frame (no Jordan-Wigner strings).

        :return: the observable.
        :rtype: qml.Hamiltonian
        """
        circuit_adjacency = self.adj_matrix_
        edges = self._bare_edge_list()
        coefficients = [float(circuit_adjacency[edge_i, edge_j]) for edge_i, edge_j in edges]
        observables = [qml.X(edge_i) @ qml.X(edge_j) for edge_i, edge_j in edges]
        return qml.Hamiltonian(coefficients, observables)

    def _cost_ops_for_edge(
        self, edge_i: int, edge_j: int, angle: torch.Tensor, device: Optional[object] = None
    ) -> List[object]:
        """The op realization of one cost gate ``exp(-i angle/2 X_i X_j)`` under the transport protocol.

        :param edge_i: first circuit-frame node.
        :param edge_j: second circuit-frame node.
        :param angle: the rotation angle (``2 gamma w_ij``).
        :param device: the executing device, whose rank gammaQAOA-fSWAP reads.
        :return: the ops.
        :rtype: List[object]
        """
        from matchcake.operations import Rxx

        first, last = min(edge_i, edge_j), max(edge_i, edge_j)
        if last - first == 1:
            return [Rxx(angle, wires=[first, last])]
        if first == 0 and last == self.n_qubits - 1:
            return boundary_ising_transport_ops(("X", "X"), angle, self.n_qubits)
        return [LongRangeRxx(angle, wires=[first, last])]

    def _core_circuit_gen(self, device: Optional[object] = None) -> Generator:
        """The rotated-frame QAOA op stream.

        :param device: the executing device, forwarded to the per-edge realization hook.
        :return: the op generator.
        :rtype: Generator
        """
        from ..qaoa_models.utils.rz_mixer import RzMixer

        circuit_adjacency = self.adj_matrix_
        edges = self._bare_edge_list()
        yield qml.BasisState(np.zeros(self.n_qubits, dtype=int), wires=self.wires)
        for layer in range(self.n_layers):
            for edge_i, edge_j in edges:
                angle = 2.0 * self.gamma_[layer] * circuit_adjacency[edge_i, edge_j]
                yield from self._cost_ops_for_edge(edge_i, edge_j, angle, device=device)
            yield RzMixer(2.0 * self.beta_[layer], wires=self.wires)
        return
