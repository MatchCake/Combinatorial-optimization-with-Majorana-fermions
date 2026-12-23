import time
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .hyperplane_rounding_state import HyperplaneRoundingState
from .max_cut_solution import MaxCutSolution
from .one_opt_refinement import OneOptRefinement
from .rounding_budget import RoundingBudget
from .rounding_trace import RoundingTrace


class GoemansWilliamsonMixing:
    """Goemans-Williamson MaxCut with a low-rank SDP solver (the Mixing method) and a configurable rounding budget.

    :param n_roundings: The number of hyperplanes to round.
    :param batch_size: Hyperplanes evaluated per batched matrix product.
    :param max_sweeps: Maximum Gauss-Seidel sweeps.
    :param tolerance: Convergence tolerance on the mean per-row update.
    :param random_state: Seed for the SDP initialisation and the rounding.
    :param rounding_checkpoints: The draw counts at which the running best is recorded (see
        :class:`~majorana_optimization.maxcut.RoundingTrace`); none by default.
    :param device: ``None`` for the NumPy engine; a torch device (``"cuda"``) for the blocked torch engine.
    """

    PROGRESS_LOG_SECONDS: float = 120.0
    SDP_BLOCK_ROWS: int = 256

    def __init__(
        self,
        n_roundings: int = 10_000_000,
        batch_size: int = 2000,
        max_sweeps: int = 1000,
        tolerance: float = 1e-5,
        random_state: int = 0,
        rounding_checkpoints: Optional[Sequence[int]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.n_roundings = n_roundings
        self.batch_size = batch_size
        self.max_sweeps = max_sweeps
        self.tolerance = tolerance
        self.random_state = random_state
        self.budget = RoundingBudget(n_roundings)
        self.rounding_checkpoints = list(rounding_checkpoints or ())
        self.device = None if device is None else torch.device(device)
        self.cut_at_budget_: Dict[int, float] = {}
        self.cut_1opt_at_budget_: Dict[int, float] = {}
        self._phase_started = 0.0
        self._last_log = 0.0

    def solve(self, adjacency: np.ndarray) -> MaxCutSolution:
        """Solve the SDP, round to the best cut, then refine it by 1-opt.

        :param adjacency: Dense symmetric weighted adjacency ``W``.
        :return: The GW solution, carrying the raw and the refined cut, the SDP bound and the budget spent.
        :rtype: MaxCutSolution
        """
        start = time.perf_counter()
        n_nodes = adjacency.shape[0]
        weights = self._on_engine(adjacency)
        trace = RoundingTrace(self.rounding_checkpoints)
        rng = np.random.RandomState(self.random_state)
        embedding, sweeps = self._solve_sdp(weights)
        total_weight = 0.5 * float(adjacency.sum())
        spins, energy, spent, marginal = self._best_rounding(weights, embedding, trace=trace, rng=rng)
        self.cut_at_budget_ = trace.cuts(total_weight)
        refinement_weights = adjacency if self.device is None else np.asarray(adjacency).T
        self.cut_1opt_at_budget_ = trace.refined_cuts(refinement_weights, total_weight)
        refined_spins, refined_energy, n_flips = OneOptRefinement().refine(refinement_weights, spins)
        sdp_bound = self._sdp_bound(weights, embedding)
        diagnostics: Dict[str, float] = {
            "sdp_bound_per_node": sdp_bound / n_nodes,
            "sdp_sweeps": float(sweeps),
            "sdp_converged": float(sweeps < self.max_sweeps),
            "n_roundings_spent": float(spent),
            "rounding_marginal": marginal,
        }
        return MaxCutSolution(
            method="GW",
            n_nodes=int(n_nodes),
            seed=int(self.random_state),
            energy_per_node=energy / n_nodes,
            eps_per_node=energy / n_nodes,
            cut_size=0.5 * (total_weight - energy),
            wall_time=time.perf_counter() - start,
            eps_per_node_1opt=refined_energy / n_nodes,
            cut_size_1opt=0.5 * (total_weight - refined_energy),
            n_1opt_flips=n_flips,
            diagnostics=diagnostics,
        )

    def _solve_sdp(self, adjacency: Any) -> Tuple[Any, int]:
        """Low-rank MaxCut SDP by the Mixing method.

        :param adjacency: Dense symmetric weighted adjacency ``W``: a NumPy array, or for the torch engine either that
            or a tensor already on the device.
        :return: The unit-row embedding ``V`` of shape ``(N, k)`` -- a NumPy array, or a tensor on the device for the
            torch engine -- and the number of sweeps run.
        :rtype: Tuple[object, int]
        """
        if self.device is not None:
            return self._solve_sdp_blocked(adjacency)
        n_nodes = adjacency.shape[0]
        embedding, sweep = self._initial_embedding(n_nodes, self._rank(n_nodes)), 0
        self._phase_started = self._last_log = time.perf_counter()
        for sweep in range(1, self.max_sweeps + 1):
            delta = 0.0
            for i in range(n_nodes):
                gradient = adjacency[i] @ embedding
                norm = np.sqrt(gradient @ gradient)
                if norm > 1e-12:
                    updated = -gradient / norm
                    delta += float(np.sqrt(((updated - embedding[i]) ** 2).sum()))
                    embedding[i] = updated
            if delta / n_nodes < self.tolerance:
                break
            self._after_sweep(sweep, delta / n_nodes, embedding)
        return embedding, sweep

    def _solve_sdp_blocked(self, adjacency: Any) -> Tuple[torch.Tensor, int]:
        """The Mixing method's sweep on the torch engine, one block of rows per matrix product.

        :param adjacency: the weighted adjacency, on the host or already on the device.
        :return: the embedding on the device, and the number of sweeps run.
        :rtype: Tuple[torch.Tensor, int]
        """
        weights = self._on_engine(adjacency)
        n_nodes = int(weights.shape[0])
        rank = self._rank(n_nodes)
        initial, sweep = self._initial_embedding(n_nodes, rank), 0
        embedding = torch.tensor(initial, dtype=torch.float64, device=self.device)
        block = max(1, int(self.SDP_BLOCK_ROWS))
        self._phase_started = self._last_log = time.perf_counter()
        for sweep in range(1, self.max_sweeps + 1):
            delta = torch.zeros((), dtype=torch.float64, device=self.device)
            for start in range(0, n_nodes, block):
                stop = min(start + block, n_nodes)
                fields = weights[start:stop] @ embedding
                local = weights[start:stop, start:stop]
                changes = torch.zeros((stop - start, rank), dtype=torch.float64, device=self.device)
                for offset in range(stop - start):
                    row = start + offset
                    gradient = torch.addmv(fields[offset], changes.T, local[offset])
                    norm = torch.linalg.vector_norm(gradient)
                    current = embedding[row]
                    updated = torch.where(norm > 1e-12, gradient / -norm, current)
                    change = updated - current
                    delta += torch.linalg.vector_norm(change)
                    changes[offset] = change
                    embedding[row] = updated
            mean_update = float(delta) / n_nodes
            if mean_update < self.tolerance:
                break
            self._after_sweep(sweep, mean_update, embedding)
        return embedding, sweep

    def _initial_embedding(self, n_nodes: int, rank: int) -> np.ndarray:
        """Where the SDP starts: the seeded random start.

        :param n_nodes: the instance size.
        :param rank: the SDP rank.
        :return: the embedding on the host.
        :rtype: numpy.ndarray
        """
        rng = np.random.RandomState(self.random_state)
        embedding = rng.randn(n_nodes, rank)
        embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
        return embedding

    def _after_sweep(self, sweep: int, mean_update: float, embedding: Any) -> None:
        """Report the progress of the SDP when the log interval has elapsed.

        :param sweep: the sweep just completed.
        :param mean_update: the sweep's mean per-row update, the quantity the tolerance stops on.
        :param embedding: the embedding after the sweep.
        """
        now = time.perf_counter()
        n_nodes = int(embedding.shape[0])
        if now - self._last_log >= self.PROGRESS_LOG_SECONDS:
            elapsed = now - self._phase_started
            per_sweep = elapsed / max(sweep, 1)
            self._log(
                f"N={n_nodes} sdp sweep {sweep}/{self.max_sweeps} mean_update={mean_update:.3e} "
                f"{per_sweep:.2f} s/sweep elapsed={elapsed / 60:.1f}min "
                f"eta={(self.max_sweeps - sweep) * per_sweep / 60:.1f}min"
            )
            self._last_log = now

    def _best_rounding(
        self,
        adjacency: Any,
        embedding: Any,
        trace: RoundingTrace,
        rng: np.random.RandomState,
    ) -> Tuple[np.ndarray, float, int, float]:
        """The best hyperplane rounding of the SDP embedding, under the configured budget.

        :param adjacency: Dense symmetric weighted adjacency ``W``, on the engine.
        :param embedding: The unit-row SDP embedding ``V`` of shape ``(N, k)``, on the engine.
        :param trace: The budget trace to fold every batch into.
        :param rng: The hyperplane generator.
        :return: ``(spins, energy, n_roundings_spent, last_relative_gain)``.
        :rtype: Tuple[numpy.ndarray, float, int, float]
        """
        n_nodes, rank = int(embedding.shape[0]), int(embedding.shape[1])
        target = self.budget.n_roundings
        halfway = (target // 2 // self.batch_size) * self.batch_size
        state = HyperplaneRoundingState(stage=halfway if halfway > 0 else target)
        self._phase_started = self._last_log = time.perf_counter()
        while not state.finished:
            while state.drawn < state.stage:
                batch = min(self.batch_size, state.stage - state.drawn)
                energies, sides = self._score_batch(adjacency, embedding, rng.standard_normal((rank, batch)))
                trace.observe(energies, sides=sides)
                index = int(np.argmin(energies))
                if float(energies[index]) < state.best_energy:
                    state.best_energy = float(energies[index])
                    state.best_spins = self._host_column(sides, index)
                del energies, sides
                state.drawn += batch
                self._after_batch(state, embedding, target)
            if np.isfinite(state.previous_energy):
                state.marginal = abs(state.best_energy - state.previous_energy) / max(abs(state.previous_energy), 1e-30)
            state.spent = state.stage
            if state.spent >= target:
                state.finished = True
            else:
                state.stage = target
            state.previous_energy = state.best_energy
        if state.best_spins is None:
            raise RuntimeError(f"the rounding ended after {state.drawn} draws without a single assignment")
        return state.best_spins, float(state.best_energy), state.spent, float(state.marginal)

    def _after_batch(self, state: HyperplaneRoundingState, embedding: Any, target: int) -> None:
        """Report the progress of the rounding when the log interval has elapsed.

        :param state: the rounding, after the batch.
        :param embedding: the SDP embedding.
        :param target: the budget.
        """
        now = time.perf_counter()
        if now - self._last_log >= self.PROGRESS_LOG_SECONDS:
            elapsed = now - self._phase_started
            rate = state.drawn / max(elapsed, 1e-9)
            eta = (target - state.drawn) / rate if rate > 0 else float("nan")
            self._log(
                f"N={int(embedding.shape[0])} rounding {state.drawn}/{target} "
                f"best_energy_per_node={state.best_energy / int(embedding.shape[0]):.6f} {rate:.0f} draws/s "
                f"elapsed={elapsed / 60:.1f}min eta={eta / 60:.1f}min"
            )
            self._last_log = now

    def _score_batch(self, adjacency: Any, embedding: Any, hyperplanes: np.ndarray) -> Tuple[np.ndarray, Any]:
        """The energy of every hyperplane's assignment in one batch, and the assignments themselves.

        :param adjacency: ``W``, on the engine.
        :param embedding: ``V``, on the engine.
        :param hyperplanes: the batch's normal vectors as ``(k, batch)``, drawn on the host.
        :return: ``(energies, sides)``: the energies on the host in draw order, the ``(N, batch)`` assignments on the
            engine.
        :rtype: Tuple[numpy.ndarray, object]
        """
        if self.device is None:
            sides = np.sign(embedding @ hyperplanes)
            return 0.5 * (sides * (adjacency @ sides)).sum(axis=0), sides
        planes = torch.as_tensor(hyperplanes, dtype=torch.float64).to(self.device)
        sides = (embedding @ planes).sign_()
        scores = (adjacency @ sides).mul_(sides)
        return (0.5 * scores.sum(dim=0)).cpu().numpy(), sides

    def _host_column(self, sides: Any, index: int) -> np.ndarray:
        """One assignment of a batch, copied to the host.

        :param sides: the batch's ``(N, batch)`` assignments.
        :param index: which one.
        :return: its own copy, so it outlives the batch.
        :rtype: numpy.ndarray
        """
        if isinstance(sides, torch.Tensor):
            return sides[:, index].detach().cpu().numpy().copy()
        return sides[:, index].copy()

    def _sdp_bound(self, adjacency: Any, embedding: Any) -> float:
        """``0.5 tr(V^T W V)``, on the engine that holds both.

        :param adjacency: ``W``.
        :param embedding: ``V``.
        :return: the SDP objective.
        :rtype: float
        """
        if self.device is None:
            return 0.5 * float(np.trace(embedding.T @ (adjacency @ embedding)))
        return 0.5 * float(torch.sum(embedding * (adjacency @ embedding)))

    def _on_engine(self, array: Any) -> Any:
        """``array`` where this engine computes: untouched for NumPy, a float64 tensor on the device for torch.

        :param array: a NumPy array, or a tensor.
        :return: the engine's view of it.
        :rtype: object
        """
        if self.device is None:
            return array
        if isinstance(array, torch.Tensor):
            return array.to(device=self.device, dtype=torch.float64)
        return torch.as_tensor(np.asarray(array, dtype=np.float64)).to(self.device)

    def _rank(self, n_nodes: int) -> int:
        """The SDP rank: the Pataki/Barvinok bound ``ceil(sqrt(2 N)) + 1``.

        :param n_nodes: the instance size.
        :return: the rank.
        :rtype: int
        """
        return int(np.ceil(np.sqrt(2 * n_nodes))) + 1

    def _log(self, message: str) -> None:
        """One progress line on stdout.

        :param message: the line, without its prefix.
        """
        print(f"[gw] {message}", flush=True)
