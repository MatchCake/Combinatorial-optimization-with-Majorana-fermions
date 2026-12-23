import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ..host_page_lock import HostPageLock
from ..maxcut.adjacency_blocks import AdjacencyBlocks
from ..maxcut.correlation_rounding import CorrelationRounding
from ..maxcut.fused_symmetric_wick import FusedSymmetricWick
from ..maxcut.gradient_norm_stop import GradientNormStop
from ..maxcut.host_streamed_adjacency_blocks import HostStreamedAdjacencyBlocks
from ..maxcut.mean_field_max_cut import MeanFieldMaxCut
from ..maxcut.one_opt_refinement import OneOptRefinement
from ..maxcut.rounding_budget import RoundingBudget
from ..maxcut.rounding_trace import RoundingTrace
from ..orbital_sptm import (
    orthonormal_orbitals,
)
from ..thin_qr_retraction import ThinQrRetraction
from ..torch_device import resolve_device, seeded_randn_leading_columns, to_device


class GammaMeanField(torch.nn.Module):
    """gammaMF: the mean field over Slater determinants for MaxCut, with the Wick energy and a hyperplane-rounding read-out.

    :param n_iterations: Gradient steps per restart of the mean-field optimisation.
    :param n_restarts: Independent random restarts; the lowest-energy Gaussian is kept.
    :param learning_rate: Adam learning rate.
    :param n_round_hyperplanes: The MaxCut read-out budget: random hyperplanes rounded against the ``<Z_i Z_j>`` vector
        embedding.
    :param gradient_tolerance: Relative gradient-norm stopping criterion; ``n_iterations`` remains the hard cap.
    :param lean_memory: The memory-lean mean field, for sizes the dense one cannot hold on one GPU.
    :param random_state: Seed for the restarts and the rounding.
    """

    DEFAULT_RANDOM_STATE: int = 0
    LEAN_MEMORY_MIN_NODES: int = 40000
    CORRELATION_PANEL_ELEMENTS: int = 1 << 22

    @staticmethod
    def _zz_energy(
        adjacency: Union[torch.Tensor, AdjacencyBlocks], orbital_matrix: torch.Tensor, filling: int
    ) -> torch.Tensor:
        """Analytic mean-field ``<H_ZZ>`` for the Slater determinant of the first ``k`` orbitals (Wick).

        :param adjacency: Dense weighted adjacency matrix, or a block provider for it (lean mode).
        :param orbital_matrix: Orthonormal orbitals ``QR(X).Q``, ``N x N`` or the ``N x k`` occupied block alone -- the
            trailing slice is then the identity, because ``QR`` is column-sequential and ``QR(X)[:, :k] = QR(X[:,
            :k])``.
        :param filling: Number of occupied orbitals ``k``.
        :return: The mean-field cut energy.
        :rtype: torch.Tensor
        """
        if isinstance(adjacency, AdjacencyBlocks):
            occupied = orbital_matrix if orbital_matrix.shape[1] == filling else orbital_matrix[:, :filling]
            return FusedSymmetricWick.energy(adjacency, occupied, inplace_backward=True)
        return MeanFieldMaxCut.wick_energy(adjacency, orbital_matrix[:, :filling])

    @staticmethod
    def _bank_orbitals(
        bank: Optional[torch.Tensor], orbital_matrix: torch.Tensor, exact_lock: bool = False
    ) -> torch.Tensor:
        """Copy the best orbitals visited so far into host memory, reusing one buffer for the whole solve.

        :param bank: The buffer returned by the previous call, or ``None`` to allocate one.
        :param orbital_matrix: The orbitals to record, on any device.
        :param exact_lock: Lock a new bank for GPU orbitals at its exact size, rather than through torch's power-of-two
            pinned allocator.
        :return: The bank, holding a copy of ``orbital_matrix`` in the same layout, in host memory.
        :rtype: torch.Tensor
        """
        layout = torch.empty_like(orbital_matrix, device="meta").stride()
        if (
            bank is None
            or bank.shape != orbital_matrix.shape
            or bank.dtype != orbital_matrix.dtype
            or bank.stride() != layout
        ):
            bank = GammaMeanField._new_bank(orbital_matrix, orbital_matrix.device.type == "cuda", exact_lock)
        bank.copy_(orbital_matrix.detach())
        return bank

    @staticmethod
    def _new_bank(template: torch.Tensor, pinned: bool, exact_lock: bool) -> torch.Tensor:
        """An uninitialised host buffer shaped, typed and laid out like ``template``, for :meth:`_bank_orbitals`.

        :param template: The tensor whose shape, dtype and strides the bank takes, on any device including ``meta``.
        :param pinned: Page-lock the bank, because the orbitals it will receive come from a GPU.
        :param exact_lock: Lock it in place at its exact size
            (:class:`~majorana_optimization.host_page_lock.HostPageLock`) rather than through torch's power-of-two
            pinned allocator; zero-filled when it does.
        :return: The bank, in host memory.
        :rtype: torch.Tensor
        """
        if pinned and exact_lock:
            return HostPageLock.zeros_like(template)
        try:
            return torch.empty_like(template, device="cpu", pin_memory=pinned)
        except RuntimeError:
            return torch.empty_like(template, device="cpu")

    def __init__(
        self,
        n_iterations: int = 400,
        n_restarts: int = 3,
        learning_rate: float = 0.05,
        n_round_hyperplanes: int = 256,
        gradient_tolerance: float = 1e-4,
        rounding_checkpoints: Optional[Sequence[int]] = None,
        lean_memory: Optional[bool] = None,
        random_state: int = DEFAULT_RANDOM_STATE,
        torch_device: Optional[object] = None,
    ) -> None:
        super().__init__()
        self.n_iterations = n_iterations
        self.n_restarts = n_restarts
        self.learning_rate = learning_rate
        self.n_round_hyperplanes = n_round_hyperplanes
        self.gradient_tolerance = gradient_tolerance
        self.rounding_budget = RoundingBudget(n_round_hyperplanes)
        self.rounding_checkpoints = list(rounding_checkpoints or ())
        self.cut_at_budget_: Dict[int, float] = {}
        self.cut_1opt_at_budget_: Dict[int, float] = {}
        self.loss_history_: Dict[int, List[float]] = {}
        self.random_state = random_state
        self.torch_device = resolve_device(torch_device)
        self.lean_memory = lean_memory
        self.lean_memory_: Optional[bool] = None
        self._adjacency_blocks: Optional[AdjacencyBlocks] = None
        self._gradient_sink: Optional[torch.Tensor] = None
        self.r_dtype = torch.float64
        self.adjacency_: Optional[torch.Tensor] = None
        self.n_qubits_: Optional[int] = None
        self.filling_: Optional[int] = None
        self.energy_: Optional[float] = None
        self.cut_size_: Optional[float] = None
        self.cut_size_1opt_: Optional[float] = None
        self.cut_raw_: Optional[float] = None
        self.rounded_partition_: Optional[List[int]] = None
        self.n_1opt_flips_: Optional[int] = None
        self.n_roundings_spent_: Optional[int] = None
        self.n_gradient_steps_: Optional[int] = None
        self.rounding_marginal_: Optional[float] = None
        self._orbital_matrix: Optional[torch.Tensor] = None

    def forward(self) -> torch.Tensor:
        """Energy ``<H>`` of the current orbitals, from Wick's theorem, differentiable.

        :return: The real energy ``<H>``.
        :rtype: torch.Tensor
        """
        if self.lean_memory_:
            orbitals = to_device(self._orbital_matrix, self.torch_device)
            return self._zz_energy(self._adjacency_blocks, orbitals, self.filling_).to(self.r_dtype)
        return MeanFieldMaxCut.wick_energy(self.adjacency_, self._orbital_matrix[:, : self.filling_]).to(self.r_dtype)

    def fit(
        self,
        adjacency: np.ndarray,
        filling: Optional[int] = None,
    ) -> "GammaMeanField":
        """Optimise the orbitals for the MaxCut cost of ``adjacency`` and read a cut out by rounding.

        :param adjacency: The symmetric weighted adjacency of the MaxCut instance.
        :param filling: Number of occupied orbitals; defaults to half-filling ``n_nodes // 2``.
        :return: The fitted model.
        :rtype: GammaMeanField
        """
        n_qubits = int(np.asarray(adjacency).shape[0])
        self.n_qubits_ = n_qubits
        self.lean_memory_ = self._resolve_lean_memory(n_qubits)
        self.adjacency_ = to_device(
            torch.as_tensor(np.asarray(adjacency), dtype=self.r_dtype),
            None if self.lean_memory_ else self.torch_device,
        )
        self._adjacency_blocks = self._build_adjacency_blocks() if self.lean_memory_ else None
        self.filling_ = filling if filling is not None else max(1, n_qubits // 2)
        self._orbital_matrix = self._solve_meanfield()
        with torch.no_grad():
            mean_field_energy = float(self())
        energy = mean_field_energy
        self.energy_ = energy
        self._read_out_cut()
        return self

    def energy(self) -> float:
        """The fitted energy ``<H>``.

        :return: The energy.
        :rtype: float
        """
        return float(self.energy_)

    def correlation_matrix(self) -> torch.Tensor:
        """The two-point correlation matrix ``M_ij = <Z_i Z_j>`` of the fitted Gaussian state.

        :return: The ``(n_qubits, n_qubits)`` correlation matrix.
        :rtype: torch.Tensor
        """
        occupied = to_device(self._orbital_matrix[:, : self.filling_], self.torch_device)
        correlations = occupied @ occupied.T
        del occupied
        magnetisation = 1.0 - 2.0 * torch.diagonal(correlations)
        correlations.pow_(2).mul_(-4.0)
        panel = max(1, self.CORRELATION_PANEL_ELEMENTS // int(self.n_qubits_))
        for start in range(0, int(self.n_qubits_), panel):
            stop = start + panel
            correlations[start:stop].add_(torch.outer(magnetisation[start:stop], magnetisation))
        correlations.add_(0.0)
        diagonal = torch.diagonal(correlations)
        diagonal.sub_(diagonal).add_(1.0)
        return correlations

    def cut_size(self) -> float:
        """The size of the best cut found by the rounding read-out.

        :return: The best cut weight, before 1-opt refinement.
        :rtype: float
        """
        return float(self.cut_size_)

    def cut_size_1opt(self) -> float:
        """The best cut after the shared 1-opt refinement.

        :return: The refined cut weight, never below :meth:`cut_size`.
        :rtype: float
        """
        return float(self.cut_size_1opt_)

    PROGRESS_LOG_SECONDS: float = 120.0

    SAMPLE_MAX_PATTERNS: int = 4_000_000

    def sample(self, **kwargs) -> torch.Tensor:
        """Sample the MaxCut partition from the fitted Gaussian state, exactly and without a statevector.

        :param kwargs: ``n_shots`` (default 1024) and ``seed_offset``, the batch index.
        :return: the samples as an ``(n_shots, n_qubits)`` integer tensor of 0/1 occupations.
        :rtype: torch.Tensor
        :raises NotImplementedError: if the occupation table would exceed :attr:`SAMPLE_MAX_PATTERNS`.
        """

        n_qubits, filling = int(self.n_qubits_), int(self.filling_)
        n_shots = int(kwargs.get("n_shots", 1024))
        patterns, probabilities = self._occupation_distribution(n_qubits, filling)
        generator = np.random.default_rng([int(self.random_state), int(kwargs.get("seed_offset", 0))])
        drawn = generator.choice(len(patterns), size=n_shots, p=probabilities)
        bits = np.zeros((n_shots, n_qubits), dtype=np.int64)
        rows = np.repeat(np.arange(n_shots), filling)
        bits[rows, patterns[drawn].reshape(-1)] = 1
        samples = torch.as_tensor(bits, dtype=torch.int64)
        self._samples = samples
        return samples

    def _occupation_distribution(self, n_qubits: int, filling: int) -> Tuple[np.ndarray, np.ndarray]:
        """The exact ``(patterns, probabilities)`` table of the fitted determinant, built once per fit.

        :param n_qubits: the number of modes.
        :param filling: the number of occupied orbitals.
        :return: the ``(C(N, k), k)`` pattern array and its probability vector.
        :rtype: Tuple[numpy.ndarray, numpy.ndarray]
        :raises NotImplementedError: if the table would exceed :attr:`SAMPLE_MAX_PATTERNS`.
        """
        import itertools
        import math

        cached = getattr(self, "_occupation_table", None)
        if cached is not None and cached[0] == (n_qubits, filling):
            return cached[1], cached[2]
        n_patterns = math.comb(n_qubits, filling)
        if n_patterns > self.SAMPLE_MAX_PATTERNS:
            raise NotImplementedError(
                f"an exact occupation table for N = {n_qubits} at filling {filling} is C({n_qubits}, "
                f"{filling}) = {n_patterns} patterns, past the {self.SAMPLE_MAX_PATTERNS} this builds"
            )
        occupied = self._orbital_matrix[:, :filling]
        density = (occupied @ occupied.T).detach().cpu().numpy()
        patterns = np.array(list(itertools.combinations(range(n_qubits), filling)), dtype=np.int64)
        minors = density[patterns[:, :, None], patterns[:, None, :]]
        probabilities = np.linalg.det(minors)
        total = float(probabilities.sum())
        if not np.isfinite(total) or total <= 0.0:
            raise NotImplementedError(f"the occupation distribution did not normalise (sum = {total})")
        probabilities = np.clip(probabilities, 0.0, None)
        probabilities = probabilities / probabilities.sum()
        self._occupation_table = ((n_qubits, filling), patterns, probabilities)
        return patterns, probabilities

    def get_cuts_from_bitstring(self, bitstring) -> torch.Tensor:
        """The cut weight of each sampled partition.

        :param bitstring: an ``(n_shots, n_qubits)`` array of 0/1 partition assignments.
        :return: the ``(n_shots,)`` cut weights.
        :rtype: torch.Tensor
        """
        bits = torch.as_tensor(np.asarray(bitstring), dtype=torch.float64).reshape(-1, int(self.n_qubits_))
        weights = self.adjacency_.detach().cpu().to(torch.float64)
        return ((bits @ weights) * (1.0 - bits)).sum(dim=1)

    @property
    def chi(self) -> int:
        """The Gaussian rank of gammaMF.

        :return: 1.
        :rtype: int
        """
        return 1

    @property
    def chi_recorded_(self) -> int:
        """The rank under the name the experiments record it by.

        :return: :attr:`chi`.
        :rtype: int
        """
        return self.chi

    def effective_rank(self) -> int:
        """The Gaussian rank of the fitted state.

        :return: 1.
        :rtype: int
        """
        return 1

    def _resolve_lean_memory(self, n_qubits: int) -> bool:
        """Whether this fit takes the memory-lean path: the constructor's choice, or automatic above the threshold.

        :param n_qubits: Number of modes ``N``.
        :return: ``True`` for the lean path.
        :rtype: bool
        """
        if self.lean_memory is None:
            return int(n_qubits) > self.LEAN_MEMORY_MIN_NODES
        return bool(self.lean_memory)

    def _build_adjacency_blocks(self) -> AdjacencyBlocks:
        """The lean mode's view of ``W``: streamed from the host to a GPU, resident anywhere else.

        :return: A block provider over :attr:`adjacency_`.
        :rtype: AdjacencyBlocks
        """
        if self.torch_device is not None and self.torch_device.type == "cuda":
            return HostStreamedAdjacencyBlocks(self.adjacency_, self.torch_device)
        return AdjacencyBlocks(to_device(self.adjacency_, self.torch_device))

    def _parameter_device(self) -> Optional[torch.device]:
        """Where the orbital parameter and Adam's state live: the host in lean mode, the model's device otherwise.

        :return: ``None`` for the host, else the model's device.
        :rtype: Optional[torch.device]
        """
        return None if self.lean_memory_ else self.torch_device

    def _orbital_parameter_width(self) -> int:
        """How many columns the orbital parameter carries: the occupied block alone, or the full basis.

        :return: ``filling_``.
        :rtype: int
        """
        return int(self.filling_)

    def _solve_meanfield(self) -> torch.Tensor:
        """Find the orbital matrix that minimises the Wick energy of the MaxCut cost.

        :return: The ``N x k`` orbital matrix of the lowest-energy restart.
        :rtype: torch.Tensor
        """
        n_qubits = self.n_qubits_
        width = self._orbital_parameter_width()
        self.loss_history_ = {}
        best_energy, best_orbital_matrix = np.inf, None
        for restart in range(self.n_restarts):
            initial = seeded_randn_leading_columns(
                n_qubits, n_qubits, width, seed=int(self.random_state) * 1000 + restart, dtype=self.r_dtype
            )
            initial.mul_(0.1)
            orbital_param = torch.nn.Parameter(to_device(initial, self._parameter_device()))
            lock_host = (
                self.lean_memory_
                and self.torch_device is not None
                and self.torch_device.type == "cuda"
                and orbital_param.device.type == "cpu"
            )
            if lock_host:  # pragma: no cover -- needs a CUDA device
                HostPageLock.lock(orbital_param)
            self._gradient_sink = torch.zeros_like(orbital_param.detach()) if self.lean_memory_ else None
            if lock_host and self._gradient_sink is not None:  # pragma: no cover -- needs a CUDA device
                HostPageLock.lock(self._gradient_sink)
            optimizer = torch.optim.Adam(
                [orbital_param], lr=self.learning_rate, fused=True if self.lean_memory_ else None
            )
            stop = GradientNormStop(self.gradient_tolerance)
            trajectory: List[float] = []
            restart_started = time.perf_counter()
            last_log = restart_started
            for step in range(self.n_iterations):
                optimizer.zero_grad()
                energy, orbital_matrix = self._meanfield_energy_and_orbitals(orbital_param)
                value = float(energy.detach())
                trajectory.append(value)
                if value < best_energy:
                    best_energy = value
                    best_orbital_matrix = self._bank_orbitals(
                        best_orbital_matrix, orbital_matrix, exact_lock=bool(self.lean_memory_)
                    )
                del orbital_matrix
                now = time.perf_counter()
                if now - last_log >= self.PROGRESS_LOG_SECONDS:
                    done = step + 1
                    rate = done / max(now - restart_started, 1e-9)
                    remaining = (self.n_iterations - done) / rate if rate > 0 else float("nan")
                    print(
                        f"[gammaMF] N={n_qubits} restart {restart + 1}/{self.n_restarts} "
                        f"step {done}/{self.n_iterations} energy={value:.6f} best={best_energy:.6f} "
                        f"{rate:.2f} it/s elapsed={(now - restart_started) / 60:.1f}min "
                        f"eta={remaining / 60:.1f}min",
                        flush=True,
                    )
                    last_log = now
                energy.backward()
                if self._gradient_sink is not None:
                    orbital_param.grad = self._gradient_sink
                if stop.should_stop(float(orbital_param.grad.norm())):
                    break
                optimizer.step()
            self.n_gradient_steps_ = stop.n_steps
            self.loss_history_[restart] = trajectory
            orbital_param.grad = None
            self._gradient_sink = None
            with torch.no_grad():
                energy, orbital_matrix = self._meanfield_energy_and_orbitals(orbital_param)
                value = float(energy)
                if value < best_energy:
                    best_energy = value
                    best_orbital_matrix = self._bank_orbitals(
                        best_orbital_matrix, orbital_matrix, exact_lock=bool(self.lean_memory_)
                    )
                del orbital_matrix
        if self.lean_memory_:
            return best_orbital_matrix
        return to_device(best_orbital_matrix, self.torch_device)

    def _meanfield_energy_and_orbitals(self, orbital_param: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gaussian energy for the orbital parameter, and the orthonormal orbitals it was computed from.

        :param orbital_param: The real ``N x k`` orbital parameter ``X``.
        :return: ``(energy, orbital_matrix)``: the Gaussian energy ``<H>`` and ``QR(X).Q``.
        :rtype: Tuple[torch.Tensor, torch.Tensor]
        """
        if self.lean_memory_:
            orbital_matrix = ThinQrRetraction.orbitals(orbital_param, self.torch_device, self._gradient_sink)
            return self._zz_energy(self._adjacency_blocks, orbital_matrix, self.filling_), orbital_matrix
        orbital_matrix = orthonormal_orbitals(orbital_param)
        return self._zz_energy(self.adjacency_, orbital_matrix, self.filling_), orbital_matrix

    def _read_out_cut(self) -> None:
        """Populate ``cut_size_`` with the best hyperplane rounding of ``<Z_i Z_j>``."""
        adjacency = self.adjacency_.to(dtype=torch.float64)
        vectors = CorrelationRounding.embedding_vectors_consuming([self.correlation_matrix().to(dtype=torch.float64)])
        generator = torch.Generator().manual_seed(int(self.random_state))
        total_weight = 0.5 * float(self.adjacency_.sum())

        streamed = isinstance(self._adjacency_blocks, HostStreamedAdjacencyBlocks)

        def adjacency_times(right: torch.Tensor) -> torch.Tensor:
            return self._adjacency_blocks.matmul(right, FusedSymmetricWick.DEFAULT_CUDA_BLOCK_SIZE)

        def score(sides: torch.Tensor) -> float:
            if streamed:
                return 0.5 * float(sides @ adjacency_times(sides))
            return 0.5 * float(sides @ adjacency @ sides)

        sequential = self.rounding_budget.n_roundings <= CorrelationRounding.SEQUENTIAL_MAX_BUDGET
        batch_size = 1 if sequential else max(1, int(CorrelationRounding.DEFAULT_BATCH_SIZE))

        trace: Optional[RoundingTrace] = None

        def evaluate(n_new: int) -> Tuple[Optional[torch.Tensor], float]:
            """Best of ``n_new`` fresh random hyperplanes ``sign(V r)`` against the shared embedding."""
            best_sides, best_energy = None, float("inf")
            remaining = max(0, n_new)
            while remaining > 0:
                chunk = min(batch_size, remaining)
                hyperplanes = torch.randn(int(self.n_qubits_), chunk, generator=generator, dtype=torch.float64)
                if isinstance(vectors, torch.Tensor) and hyperplanes.device != vectors.device:
                    hyperplanes = hyperplanes.to(vectors.device)
                projections = vectors @ hyperplanes
                sides_batch = CorrelationRounding.signs(projections)
                weighted = adjacency_times(sides_batch) if streamed else adjacency @ sides_batch
                energies = 0.5 * (sides_batch * weighted).sum(dim=0)
                del weighted
                if trace is not None:
                    trace.observe(energies.detach().cpu().numpy(), sides=sides_batch.detach().cpu().numpy())
                index = int(torch.argmin(energies))
                if float(energies[index]) < best_energy:
                    best_energy = float(energies[index])
                    best_sides = sides_batch[:, index].clone()
                remaining -= chunk
            return best_sides, best_energy

        deterministic = CorrelationRounding.signs(vectors[:, -1])
        best_sides, best_energy = deterministic, score(deterministic)
        trace = RoundingTrace(
            self.rounding_checkpoints,
            initial_energy=best_energy,
            initial_sides=deterministic.detach().cpu().numpy(),
        )
        drawn, drawn_energy, self.n_roundings_spent_, self.rounding_marginal_ = self.rounding_budget.run(evaluate)
        if drawn is not None and drawn_energy < best_energy:
            best_sides, best_energy = drawn, drawn_energy
        self.cut_at_budget_ = trace.cuts(total_weight)
        self.cut_1opt_at_budget_ = trace.refined_cuts(adjacency.detach().cpu().numpy(), total_weight)
        self.cut_size_ = 0.5 * (total_weight - best_energy)
        weights = self.adjacency_.detach().cpu().numpy()
        refined_sides, refined_energy, n_flips = OneOptRefinement().refine(weights, best_sides.detach().cpu().numpy())
        self.cut_size_1opt_ = 0.5 * (total_weight - refined_energy)
        self.n_1opt_flips_ = int(n_flips)
        self.rounded_partition_ = [int((1.0 - float(spin)) / 2.0) for spin in refined_sides]
        self.cut_raw_ = float(self.cut_size_)

    @property
    def n_qubits(self) -> int:
        """The number of qubits / fermionic modes.

        :return: ``n_qubits``.
        :rtype: int
        """
        return self.n_qubits_

    @property
    def wires(self) -> List[int]:
        """The wire labels ``[0, ..., n_qubits - 1]``.

        :return: The wire list.
        :rtype: List[int]
        """
        return list(range(self.n_qubits_))
