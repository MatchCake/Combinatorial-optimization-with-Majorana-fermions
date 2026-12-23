from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
import torch
from matchcake import SwapAugmentedFermionicDevice
from matchcake.devices.swap_injection.branch_state import SwapBranchState
from matchcake.devices.swap_injection.majorana_term_groups import MajoranaTermGroups
from matchcake.utils.math import convert_and_cast_like
from matchcake.utils.torch_utils import to_tensor

from .branch_hamiltonian_expval import branch_hamiltonian_expval
from .branch_termwise_expval import branch_termwise_expvals
from .branching_weight_update import BranchingWeightUpdate
from .chunked_swap_branch_state import ChunkedSwapBranchState
from .long_range_rxx import LongRangeRxx
from .monomial_string_engine import MonomialStringEngine
from .pair_ratio import pair_ratio_matrix
from .robust_transition_cov import RobustTransitionCovariance


class SwapAugmentedFermionicDevicePatch(SwapAugmentedFermionicDevice):
    """matchcake's swap-augmented fermionic device extended with the long-range rotation and the rank budget used by the gammaQAOA models."""

    PRUNE_CRITERIA = ("diagonal", "row")
    DEFAULT_PRUNE_CRITERION = "diagonal"
    JOINT_STATE_NORM = True

    @staticmethod
    def _surviving_cross_pairs(keep: List[int], chi: int) -> np.ndarray:
        """The parent pairs whose pair ratio a surviving cross-weight reads.

        :param keep: the surviving child indices in ``range(2 chi)``.
        :param chi: the number of parent branches.
        :return: boolean ``(chi, chi)`` mask, ``True`` where the ratio must be evaluated.
        :rtype: np.ndarray
        """
        unchanged = [index for index in keep if index < chi]
        flipped = [index - chi for index in keep if index >= chi]
        needed = np.zeros((chi, chi), dtype=bool)
        needed[np.ix_(unchanged, flipped)] = True
        needed[np.ix_(flipped, unchanged)] = True
        return needed

    @staticmethod
    def _child_histories(histories: List[Tuple[int, ...]], keep: List[int]) -> List[Tuple[int, ...]]:
        """The histories of the surviving children of a branching event.

        :param histories: the parents' histories.
        :param keep: the surviving child indices in ``range(2 chi)``.
        :return: the survivors' histories, in the order of ``keep``.
        :rtype: List[Tuple[int, ...]]
        """
        chi = len(histories)
        return [histories[index] + (0,) if index < chi else histories[index - chi] + (1,) for index in keep]

    def __init__(self, wires: Optional[object] = None, *, shots: Optional[int] = None, **kwargs) -> None:
        """:param wires: the device wires (as in the parent device).
        :param shots: optional shot count (as in the parent device).
        :param kwargs: forwarded to the parent device; the patch consumes ``chi_threshold`` (maximum number of Gaussian
            branches kept after each branching event, ``None`` for unbounded), ``prune_tol`` (dead-branch weight
            tolerance forwarded to the branching updates) and ``prune_criterion`` (see :data:`PRUNE_CRITERIA`).
        :raises ValueError: if ``prune_criterion`` is not one of :data:`PRUNE_CRITERIA`.
        """
        self.torch_device = kwargs.pop("torch_device", None)
        self.chi_threshold: Optional[int] = kwargs.pop("chi_threshold", None)
        self.prune_tol: float = kwargs.pop("prune_tol", 1e-12)
        self.prune_criterion: str = kwargs.pop("prune_criterion", self.DEFAULT_PRUNE_CRITERION)
        if self.prune_criterion not in self.PRUNE_CRITERIA:
            raise ValueError(f"unknown prune_criterion {self.prune_criterion!r}; expected one of {self.PRUNE_CRITERIA}")
        self._state_norm_cache = None
        self.chi_recorded_: int = 1
        self.n_pruned_: int = 0
        self._mixed_events: List = []
        super().__init__(wires, shots=shots, **kwargs)

    def apply_generator(self, op_iterator: Iterable, **kwargs) -> "SwapAugmentedFermionicDevicePatch":
        """Route the op stream, intercepting :class:`LongRangeRxx` and enforcing the ``chi_threshold`` budget.

        :param op_iterator: the operation stream.
        :param kwargs: forwarded to the parent device (``n_ops`` is dropped: it counts the whole stream, not a segment).
        :return: ``self``.
        :rtype: SwapAugmentedFermionicDevicePatch
        """
        segment_kwargs = {key: value for key, value in kwargs.items() if key != "n_ops"}
        buffered_ops: List = []

        def run_segment() -> None:
            if buffered_ops:
                super(SwapAugmentedFermionicDevicePatch, self).apply_generator(
                    iter(list(buffered_ops)), **segment_kwargs
                )
                buffered_ops.clear()

        for op in op_iterator:
            if isinstance(op, LongRangeRxx):
                run_segment()
                self._flush_sptm_to_branches()
                self._apply_long_range_rxx(op)
                self._enforce_chi_threshold()
                self._record_chi()
            elif isinstance(op, (qml.SWAP, qml.CZ)):
                buffered_ops.append(op)
                run_segment()
                self._enforce_chi_threshold()
                self._record_chi()
            else:
                buffered_ops.append(op)
        run_segment()
        self._enforce_chi_threshold()
        return self

    def prune_to(self, chi_max: int) -> "SwapAugmentedFermionicDevicePatch":
        """Keep the ``chi_max`` strongest branches (by ``|W_aa|``), leaving the state unnormalized.

        :param chi_max: the maximum number of branches to keep.
        :return: ``self``.
        :rtype: SwapAugmentedFermionicDevicePatch
        """
        self._flush_sptm_to_branches()
        state = self._branch_state
        if state is None or state.chi <= chi_max:
            return self
        diagonal = torch.stack([torch.abs(to_tensor(state.weights[a, a])).max() for a in range(state.chi)])
        diagonal = diagonal.detach()
        keep = torch.argsort(diagonal, descending=True)[:chi_max].sort().values.tolist()
        self.n_pruned_ += state.chi - len(keep)
        state.cov = state.cov[keep]
        state.weights = state.weights[keep][:, keep]
        state.histories = [state.histories[index] for index in keep]
        if state._pair_overlap_sq is not None:
            state._pair_overlap_sq = state._pair_overlap_sq[np.ix_(keep, keep)]
        state._pair_needs_string = state._pair_needs_string[np.ix_(keep, keep)]
        self._state_norm_cache = None
        return self

    def reset(self) -> None:
        """Reset the device state and the patch's branching counters.

        :return: None
        """
        super().reset()
        self.chi_recorded_ = 1
        self.n_pruned_ = 0
        self._mixed_events = []
        self._state_norm_cache = None

    def _apply_cz_event(self, j: int, k: int) -> None:
        """Record the CZ into the mixed event list alongside the parent's bookkeeping.

        :param j: first qubit index.
        :param k: second qubit index.
        :return: None
        """
        self._mixed_events.append(("cz", j, k, self._sptm_prefix))
        super()._apply_cz_event(j, k)
        self._state_norm_cache = None

    def _prefer_full_engine(self, pair_mask: np.ndarray) -> bool:
        """Whether to evaluate through the full event-tree engine; never after a budget prune.

        :param pair_mask: the masked-pair matrix.
        :return: whether the full engine is preferred.
        :rtype: bool
        """
        if self.n_pruned_ > 0:
            return False
        if any(event[0] == "monomial" for event in self._mixed_events):
            return False
        return super()._prefer_full_engine(pair_mask)

    def exact_expval(self, observable: qml.operation.Operator) -> object:
        """The expectation value, normalized by the state norm whenever the budget pruned a branch.

        :param observable: the observable to measure.
        :return: the normalized expectation value.
        """
        if self.n_pruned_ and self._state_norm_cache is None:
            joint = self._unnormalized_expval_with_norm(observable)
            if joint is not None:
                value, norm = joint
                self._state_norm_cache = qml.math.real(norm)
                return value / convert_and_cast_like(self._state_norm_cache, value)
        value = self._unnormalized_expval(observable)
        if not self.n_pruned_:
            return value
        return value / convert_and_cast_like(self.state_norm, value)

    def _unnormalized_expval(self, observable: qml.operation.Operator) -> object:
        """The parent's expectation dispatch, with its non-degenerate branch moved to the branch-pair assembly.

        :param observable: the observable to measure.
        :return: the expectation value, not divided by the state norm.
        """
        with RobustTransitionCovariance.installed():
            if self._is_branch_routed(observable) and not self.branch_state.degenerate:
                branch = self.branch_state
                return branch_hamiltonian_expval(
                    branch.cov, branch.weights, observable, list(self.wires), marker=branch.marker
                )
            return super().exact_expval(observable)

    def _unnormalized_expval_with_norm(self, observable: qml.operation.Operator) -> Optional[Tuple[object, object]]:
        """The unnormalized expectation value and the state norm together, where both take the masked route.

        :param observable: the observable to measure.
        :return: ``(<O>, <I>)``, both unnormalized, or ``None`` where the two would not both take the masked route
            (disabled, a non-degenerate state, an observable routed elsewhere, or the full engine).
        :rtype: Optional[Tuple[object, object]]
        """
        if not self.JOINT_STATE_NORM:
            return None
        identity = qml.Identity(self.wires[0])
        branch = self.branch_state
        if not branch.degenerate or not (self._is_branch_routed(observable) and self._is_branch_routed(identity)):
            return None
        pair_mask = branch.string_pair_mask
        if self._prefer_full_engine(pair_mask):
            return None
        with RobustTransitionCovariance.installed():
            healthy = [
                branch_hamiltonian_expval(
                    branch.cov, branch.weights, target, list(self.wires), marker=branch.marker, pair_mask=pair_mask
                )
                for target in (observable, identity)
            ]
            masked = self.string_engine.branch_pair_termwise_expvals(
                [observable, identity], list(self.wires), branch.histories, pair_mask
            )
        return healthy[0] + masked[0], healthy[1] + masked[1]

    def exact_expvals(self, observables: Sequence[qml.operation.Operator]) -> torch.Tensor:
        """The expectation values of several observables on one state, evaluated in a single pass.

        :param observables: the observables to measure, in order.
        :return: real ``(len(observables), ...)`` tensor of expectation values.
        :rtype: torch.Tensor
        """
        observable_list = list(observables)
        if not observable_list:
            return torch.zeros(0, dtype=self.R_DTYPE)
        if not all(self._is_branch_routed(observable) for observable in observable_list):
            return torch.stack(
                [to_tensor(qml.math.real(self.exact_expval(observable))) for observable in observable_list]
            )
        branch = self.branch_state
        with RobustTransitionCovariance.installed():
            if branch.degenerate:
                values = self._degenerate_termwise_expvals(observable_list)
            else:
                values = branch_termwise_expvals(
                    branch.cov,
                    branch.weights,
                    observable_list,
                    list(self.wires),
                    marker=branch.marker,
                )
        if not self.n_pruned_:
            return values
        return values / convert_and_cast_like(self.state_norm, values)

    def _degenerate_expval(self, observable: qml.operation.Operator) -> object:
        """Hybrid expectation on a masked branch state, with the pruned branches rescaled.

        :param observable: the observable to measure.
        :return: the expectation value.
        """
        branch = self.branch_state
        pair_mask = branch.string_pair_mask
        if self._prefer_full_engine(pair_mask):
            return self.string_engine.hamiltonian_expval(observable, list(self.wires))
        healthy = branch_hamiltonian_expval(
            branch.cov,
            branch.weights,
            observable,
            list(self.wires),
            marker=branch.marker,
            pair_mask=pair_mask,
        )
        masked = self.string_engine.branch_pair_hamiltonian_expval(
            observable, list(self.wires), branch.histories, pair_mask
        )
        return healthy + masked

    def _is_branch_routed(self, observable: qml.operation.Operator) -> bool:
        """Whether the parent's :meth:`exact_expval` would evaluate this observable on the branch tensor.

        :param observable: the observable to test.
        :return: whether the branch-tensor path applies.
        :rtype: bool
        """
        from matchcake.observables.batch_hamiltonian import BatchHamiltonian
        from matchcake.observables.batch_projector import BatchProjector
        from pennylane.ops.qubit.observables import BasisStateProjector

        if isinstance(observable, (BatchHamiltonian, BasisStateProjector, BatchProjector)):
            return False
        return bool(self.m_pfaffian_expval_strategy.can_execute(self.state_prep_op, observable))

    def _degenerate_termwise_expvals(self, observables: List[qml.operation.Operator]) -> torch.Tensor:
        """The hybrid degenerate expectation of several observables, resolved per observable.

        :param observables: the observables to measure, in order.
        :return: real ``(len(observables), ...)`` tensor of unnormalized expectation values.
        :rtype: torch.Tensor
        """
        branch = self.branch_state
        pair_mask = branch.string_pair_mask
        if self._prefer_full_engine(pair_mask):
            return torch.stack(
                [
                    to_tensor(qml.math.real(self.string_engine.hamiltonian_expval(observable, list(self.wires))))
                    for observable in observables
                ]
            )
        healthy = branch_termwise_expvals(
            branch.cov,
            branch.weights,
            observables,
            list(self.wires),
            marker=branch.marker,
            pair_mask=pair_mask,
        )
        masked = self.string_engine.branch_pair_termwise_expvals(
            observables, list(self.wires), branch.histories, pair_mask
        )
        return healthy + masked

    def _ensure_branch_state(self) -> None:
        """Build the branch state as a :class:`ChunkedSwapBranchState`, adopting the parent's own.

        :return: None
        """
        if self._branch_state is not None:
            return
        super()._ensure_branch_state()
        if self._branch_state is not None and not isinstance(self._branch_state, ChunkedSwapBranchState):
            self._branch_state = ChunkedSwapBranchState.adopt(self._branch_state)
        self._relocate_branch_state()

    def _relocate_branch_state(self) -> None:
        """Move the branch state's two tensors onto ``torch_device``, once, before the first branching event.

        :return: None
        """
        if self.torch_device is None or self._branch_state is None:
            return
        state = self._branch_state
        for name in ("cov", "weights"):
            value = getattr(state, name, None)
            if isinstance(value, torch.Tensor) and value.device != self.torch_device:
                setattr(state, name, value.to(self.torch_device))
        lifted = getattr(self, "_lifted_input_cov", None)
        if isinstance(lifted, torch.Tensor) and lifted.device != self.torch_device:
            self._lifted_input_cov = lifted.to(self.torch_device)

    def _enforce_chi_threshold(self) -> None:
        """Prune down to ``chi_threshold`` branches when the budget is set and exceeded.

        :return: None
        """
        if self.chi_threshold is None or self._branch_state is None:
            return
        self.prune_to(self.chi_threshold)

    def _record_chi(self) -> None:
        """Track the largest surviving Gaussian rank in ``chi_recorded_``.

        :return: None
        """
        if self._branch_state is not None:
            self.chi_recorded_ = max(self.chi_recorded_, int(self._branch_state.chi))

    @property
    def string_engine(self) -> MonomialStringEngine:
        """The overlap-free evaluator, extended with the monomial-rotation events.

        :return: the mixed-event string engine.
        :rtype: MonomialStringEngine
        """
        self._flush_sptm_to_branches()
        if self._string_engine is None:
            from matchcake.devices.swap_injection.lift import lift_sptm

            lifted_input = self._lifted_input_cov
            if self._sptm_prefix is None:
                lifted_covariance = lifted_input
            else:
                lifted_total = lift_sptm(self._sptm_prefix)
                lifted_transposed = qml.math.swapaxes(lifted_total, -1, -2)
                lifted_covariance = qml.math.einsum("...ij,jk->...ik", lifted_transposed, lifted_input)
                lifted_covariance = qml.math.einsum("...ij,...jk->...ik", lifted_covariance, lifted_total)
            state = self._branch_state
            if (
                isinstance(lifted_covariance, torch.Tensor)
                and state is not None
                and isinstance(state.cov, torch.Tensor)
                and lifted_covariance.device != state.cov.device
            ):
                lifted_covariance = lifted_covariance.to(state.cov.device)
            self._string_engine = MonomialStringEngine(
                lifted_covariance, self._mixed_events, sptm_total=self._sptm_prefix
            )
        self._string_engine.branch_histories = self._branch_state.histories
        return self._string_engine

    def _apply_long_range_rxx(self, op: LongRangeRxx) -> None:
        """Apply ``exp(-i theta/2 X_i X_j)`` as a single branching event.

        :param op: the long-range rotation.
        :return: None
        :raises NotImplementedError: if the branch state is degenerate (see :meth:`prune_to`).
        :raises ValueError: if the target observable does not parse into a single even Majorana monomial.
        """
        state = self._branch_state
        if state is None:
            raise RuntimeError("LongRangeRxx before any state preparation: the branch state is uninitialized.")
        wire_i, wire_j = (int(w) for w in op.wires)
        observable = qml.prod(qml.X(wire_i), qml.X(wire_j))
        term_groups = MajoranaTermGroups.from_observable(observable, list(self.wires), state.marker)
        if term_groups.identity_weight != 0 or len(term_groups.groups) != 1 or term_groups.groups[0][1].shape[0] != 1:
            raise ValueError(f"X_{wire_i} X_{wire_j} did not parse into a single Majorana monomial.")
        support = term_groups.groups[0][1][0].tolist()
        if len(support) % 2 != 0:
            raise ValueError(f"X_{wire_i} X_{wire_j} parsed into an odd monomial (support {support}).")
        first, last = min(wire_i, wire_j), max(wire_i, wire_j)
        expected_support = list(range(2 * first + 1, 2 * last + 1))
        if sorted(support) != expected_support:
            raise ValueError(
                f"X_{wire_i} X_{wire_j} support {sorted(support)} != the ascending Jordan-Wigner window "
                f"{expected_support}; the monomial coefficient below assumes the window form."
            )

        state_device = state.weights.device if isinstance(state.weights, torch.Tensor) else None
        theta = (
            op.theta if isinstance(op.theta, torch.Tensor) else torch.as_tensor(float(op.theta), dtype=torch.float64)
        )
        if state_device is not None and theta.device != state_device:
            theta = theta.to(state_device)
        alpha = torch.cos(theta / 2.0).to(torch.complex128)
        beta = (-1j * torch.sin(theta / 2.0)).to(torch.complex128)
        kappa = (-1j) ** (last - first)

        chi = state.chi
        parent_mask = state.string_pair_mask
        if self._apply_long_range_rxx_at_unit_budget(state, parent_mask, alpha, beta, kappa, support, expected_support):
            return
        preselection = self._preselect_surviving_children(state, alpha, beta)
        ratio_mask = parent_mask
        if preselection is not None:
            ratio_mask = parent_mask | ~self._surviving_cross_pairs(preselection[0], chi)
        ratio = pair_ratio_matrix(state.cov, observable, list(self.wires), marker=state.marker, pair_mask=ratio_mask)
        ratio = convert_and_cast_like(ratio, state.weights)

        support_index = torch.as_tensor(support, dtype=torch.long, device=state_device)

        weights = state.weights
        if not isinstance(weights, torch.Tensor):
            weights = torch.as_tensor(qml.math.toarray(weights), dtype=torch.complex128)
            ratio = torch.as_tensor(qml.math.toarray(ratio), dtype=torch.complex128)
        for _ in range(qml.math.ndim(ratio) - qml.math.ndim(weights)):
            weights = weights[..., None]
        factors = (alpha * alpha.conj(), alpha.conj() * beta, alpha * beta.conj(), beta * beta.conj())

        if preselection is not None:
            keep, n_budget_pruned = preselection
            unchanged = [index for index in keep if index < chi]
            flipped = [index - chi for index in keep if index >= chi]
            reflected = to_tensor(state.cov[flipped]).clone()
            reflected[..., support_index, :] = -reflected[..., support_index, :]
            reflected[..., :, support_index] = -reflected[..., :, support_index]
            reflected = convert_and_cast_like(reflected, state.cov)
            self._record_monomial_event(expected_support, alpha, beta * kappa)
            state.cov = qml.math.concatenate([state.cov[unchanged], reflected], axis=0)
            state.weights = BranchingWeightUpdate.apply(
                weights,
                ratio,
                *factors,
                torch.as_tensor(unchanged, dtype=torch.long, device=weights.device),
                torch.as_tensor(flipped, dtype=torch.long, device=weights.device),
            )
            state.histories = self._child_histories(state.histories, keep)
            parents = np.asarray(keep, dtype=np.int64) % chi
            state._pair_needs_string = parent_mask[np.ix_(parents, parents)]
            self.n_pruned_ += n_budget_pruned
            state._refresh_pair_overlaps()
            self._state_norm_cache = None
            return

        parents_index = torch.arange(chi, dtype=torch.long, device=weights.device)
        new_weights = BranchingWeightUpdate.apply(weights, ratio, *factors, parents_index, parents_index)
        reflected = to_tensor(state.cov).clone()
        reflected[..., support_index, :] = -reflected[..., support_index, :]
        reflected[..., :, support_index] = -reflected[..., :, support_index]
        reflected = convert_and_cast_like(reflected, state.cov)
        new_cov = qml.math.concatenate([state.cov, reflected], axis=0)

        self._record_monomial_event(expected_support, alpha, beta * kappa)

        if self.prune_criterion == "row":
            scores = qml.math.sum(qml.math.abs(new_weights), axis=1)
        else:
            scores = qml.math.stack([qml.math.abs(new_weights[a, a]) for a in range(2 * chi)])
        if isinstance(scores, torch.Tensor):
            scores = scores.detach()
        magnitudes = [float(qml.math.max(scores[a])) for a in range(2 * chi)]
        cutoff = self.prune_tol * max(magnitudes)
        keep = [a for a in range(2 * chi) if magnitudes[a] >= cutoff]
        state.cov = new_cov[keep]
        state.weights = new_weights[keep][:, keep]
        state.histories = self._child_histories(state.histories, keep)
        parents = np.asarray(keep, dtype=np.int64) % chi
        state._pair_needs_string = parent_mask[np.ix_(parents, parents)]
        state._refresh_pair_overlaps()
        self._state_norm_cache = None

    def _record_monomial_event(self, support: List[int], alpha: torch.Tensor, beta_string: torch.Tensor) -> None:
        """Record a monomial rotation for the overlap-free engine and invalidate the built engine.

        :param support: the Majorana modes of the monomial, as the ascending Jordan-Wigner window.
        :param alpha: the type-0 (unchanged) branch coefficient ``cos(theta/2)``.
        :param beta_string: the type-1 (reflected) branch coefficient, string phase included.
        :return: None
        """
        self._mixed_events.append(("monomial", support, alpha, beta_string, self._sptm_prefix))
        self._string_engine = None

    def _apply_long_range_rxx_at_unit_budget(
        self,
        state: SwapBranchState,
        parent_mask: np.ndarray,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        kappa: complex,
        support: List[int],
        expected_support: List[int],
    ) -> bool:
        """Apply the rotation as the single surviving branch when the rank budget is one, or decline.

        :param state: the rank-one branch state, mutated in place on success.
        :param parent_mask: the masked-pair matrix read before the event.
        :param alpha: the type-0 branch coefficient ``cos(theta/2)``; a non-scalar one declines.
        :param beta: the type-1 branch coefficient ``-i sin(theta/2)``.
        :param kappa: the Jordan-Wigner string phase of the monomial.
        :param support: the Majorana modes reflected by the monomial, in parse order.
        :param expected_support: the same modes as the ascending Jordan-Wigner window, which is the form the recorded
            event carries.
        :return: whether the event was applied here; ``False`` leaves the state untouched for the general path.
        :rtype: bool
        """
        if self.chi_threshold != 1 or state.chi != 1:
            return False
        if self.prune_criterion == "row" and self.prune_tol != 0.0:
            return False
        if qml.math.ndim(alpha) != 0:
            return False

        batch_shape = tuple(qml.math.shape(state.cov))[1:-2]
        weights = state.weights
        if not isinstance(weights, torch.Tensor):
            weights = torch.as_tensor(qml.math.toarray(weights), dtype=torch.complex128)
        for _ in range(2 + len(batch_shape) - qml.math.ndim(weights)):
            weights = weights[..., None]
        weights_block = weights * torch.ones((1, 1, *batch_shape), dtype=weights.dtype, device=weights.device)
        alpha_factor = alpha * alpha.conj()
        beta_factor = beta * beta.conj()

        diagonal = torch.stack(
            [
                torch.abs(to_tensor(alpha_factor * weights_block[0:1, 0:1])).max(),
                torch.abs(to_tensor(beta_factor * weights_block[0:1, 0:1])).max(),
            ]
        ).detach()
        magnitudes = [float(diagonal[0]), float(diagonal[1])]
        cutoff = self.prune_tol * max(magnitudes)
        keep = [a for a in range(2) if magnitudes[a] >= cutoff]
        if not keep:
            return False
        if len(keep) == 1:
            survivor = keep[0]
        else:
            survivor = int(torch.argsort(diagonal, descending=True)[:1].sort().values.tolist()[0])
            self.n_pruned_ += 1

        self._record_monomial_event(expected_support, alpha, beta * kappa)
        if survivor == 0:
            state.weights = alpha_factor * weights_block
        else:
            reflected = to_tensor(state.cov).clone()
            support_index = torch.as_tensor(
                support, dtype=torch.long, device=reflected.device if isinstance(reflected, torch.Tensor) else None
            )
            reflected[..., support_index, :] = -reflected[..., support_index, :]
            reflected[..., :, support_index] = -reflected[..., :, support_index]
            state.cov = convert_and_cast_like(reflected, state.cov)
            state.weights = beta_factor * weights_block
        state.histories = [history + (survivor,) for history in state.histories]
        state._pair_needs_string = np.tile(parent_mask, (2, 2))[np.ix_([survivor], [survivor])]
        state._refresh_pair_overlaps()
        self._state_norm_cache = None
        return True

    def _preselect_surviving_children(
        self, state: SwapBranchState, alpha: torch.Tensor, beta: torch.Tensor
    ) -> Optional[Tuple[List[int], int]]:
        """Decide which children of a branching event survive the budget, before any child is built.

        :param state: the branch state before the event.
        :param alpha: the type-0 branch coefficient ``cos(theta/2)``.
        :param beta: the type-1 branch coefficient ``-i sin(theta/2)``.
        :return: the surviving child indices in ``range(2 chi)``, ascending, with the number of children the budget
            removes, or ``None`` to leave the event to the general path.
        :rtype: Optional[Tuple[List[int], int]]
        """
        if self.chi_threshold is None or self.chi_threshold < 1:
            return None
        if self.prune_criterion == "row" and self.prune_tol != 0.0:
            return None
        if qml.math.ndim(alpha) != 0:
            return None
        chi = state.chi
        if chi == 0:
            return None
        batch_shape = tuple(qml.math.shape(state.cov))[1:-2]
        weights = state.weights
        if not isinstance(weights, torch.Tensor):
            weights = torch.as_tensor(qml.math.toarray(weights), dtype=torch.complex128)
        for _ in range(2 + len(batch_shape) - qml.math.ndim(weights)):
            weights = weights[..., None]
        ones = torch.ones(batch_shape, dtype=weights.dtype, device=weights.device)
        diagonal = torch.diagonal(weights, dim1=0, dim2=1).movedim(-1, 0) * ones
        children = torch.cat([(alpha * alpha.conj()) * diagonal, (beta * beta.conj()) * diagonal], dim=0)
        scores = torch.abs(children).reshape(2 * chi, -1).amax(dim=1).detach()
        if self.prune_criterion == "row":
            cleared = torch.arange(2 * chi, device=scores.device)
        else:
            cutoff = self.prune_tol * float(scores.max())
            cleared = torch.nonzero(scores >= cutoff).flatten()
        n_cleared = int(cleared.numel())
        if not n_cleared or n_cleared <= self.chi_threshold:
            return None
        ranks = torch.argsort(scores[cleared], descending=True)[: self.chi_threshold].sort().values
        keep = cleared[ranks].tolist()
        return keep, n_cleared - len(keep)

    @property
    def state_norm(self) -> object:
        """``<psi|psi>`` of the (possibly pruned, possibly unnormalized) branch state.

        :return: the real state norm.
        """
        if self._state_norm_cache is None:
            self._state_norm_cache = qml.math.real(self._unnormalized_expval(qml.Identity(self.wires[0])))
        return self._state_norm_cache

    @property
    def covariance_matrix(self) -> object:
        """The single-Gaussian covariance of the parent property; refuses to stand in for a branched state.

        :return: the covariance matrix, valid only while the SPTM accumulator still holds the whole evolution and no
            branching event is recorded.
        :raises ValueError: if the accumulator was flushed into the branch state, or a branching event was recorded (in
            either case the state is not this Gaussian).
        """
        branched = self._branch_state is not None and self._branch_state.chi > 1
        if self._sptm_prefix is not None:
            raise ValueError(
                "The SPTM accumulator has been flushed into the branch state, so the single-Gaussian "
                "covariance_matrix describes the bare input state, not the evolved one."
            )
        if self._mixed_events or self._cz_events or branched:
            raise ValueError("The single-Gaussian covariance_matrix ignores the recorded branching events.")
        return super().covariance_matrix
