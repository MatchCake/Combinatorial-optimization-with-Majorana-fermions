import math
import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import pennylane as qml
import torch
from matchcake.devices.swap_injection.string_engine import (
    CZ_EXPANSION_TERMS,
    TYPE1_EXPANSION_TERMS,
    CzStringEngine,
)
from matchcake.typing import TensorLike
from matchcake.utils.math import convert_and_cast_like

from .block_placement import BlockPlacement
from .complex_pfaffian import signed_pfaffian_complex
from .fused_lead_pivot_search import FusedLeadPivotSearch
from .known_value_pfaffian import KnownValuePfaffian
from .padded_lead_master import PaddedLeadMaster
from .permuted_blocks import PermutedBlocks
from .segment_gather import SegmentGather
from .streamed_scalar_sum import StreamedScalarSum


class MonomialStringEngine(CzStringEngine):
    """matchcake's overlap-free string engine generalized to mixed ``CZ`` and monomial-rotation events."""

    BRANCH_PAIR_CHUNK = 64
    SANDWICH_TARGET_BYTES = 2 * 1024**3
    GPU_TARGET_FRACTION: Optional[float] = 0.25
    LIVE_SANDWICH_TENSORS = 6
    COMPRESS_FRAME_RUNS = True
    VECTORIZE_BRANCH_STRINGS = True
    BATCH_BRANCH_HISTORIES = True
    STREAM_GRADIENT = True
    STREAM_MAX_OBSERVABLES = 2
    MASTER_WICK = True
    MASTER_WICK_ON_CPU = False
    PAD_PFAFFIANS = True
    LEAD_ELIMINATION = True
    LEAD_PIVOT_TOLERANCE = 1e-4
    PIVOT_SYNC_INTERVAL = 4
    PIVOT_COMPACT_FRACTION: Optional[float] = 0.75
    LEAD_PIVOT_SEARCH_DTYPE: Optional[torch.dtype] = torch.complex64
    LEAD_SEARCH_LOG_TOLERANCE = 0.05
    LEAD_SEARCH_NOISE_MARGIN = 4.0
    FUSED_LEAD_SEARCH: bool = True
    _fused_lead_search_failed: bool = False
    n_lead_search_fallbacks_: int = 0
    PERMUTED_BLOCKS: bool = True
    MERGE_SIGNATURES = True
    MERGE_LEAD_BOUNDS: Tuple[int, ...] = (4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128)
    MERGED_LIVE_MASTERS = 12
    MERGED_DEFERRED_ESTIMATE = 8
    MERGED_KEPT_TERM_COPIES = 2

    def __init__(
        self,
        lifted_covariance: TensorLike,
        mixed_events: Sequence[Tuple],
        sptm_total: Optional[TensorLike] = None,
    ) -> None:
        """:param lifted_covariance: lifted covariance of the event-free circuit output.
        :param mixed_events: the ``("cz", ...)`` / ``("monomial", ...)`` event list in circuit order.
        :param sptm_total: physical SPTM of the whole matchgate stream, or ``None``.
        """
        super().__init__(lifted_covariance, list(mixed_events), sptm_total=sptm_total)
        self.n_lead_search_fallbacks_: int = 0

    def _build_event_vectors(
        self,
        events: Sequence[Tuple],
        sptm_total: Optional[TensorLike],
    ) -> List[Dict[str, object]]:
        """Heisenberg-rotated vectors of every event, tagged with the event kind and coefficients.

        :param events: the mixed event list.
        :param sptm_total: physical SPTM of the whole matchgate stream, or ``None``.
        :return: per event, the vector payload the string builders dispatch on.
        :rtype: List[Dict[str, object]]
        """
        total = self._to_complex_tensor(sptm_total) if sptm_total is not None else None
        self._has_monomial_event = any(event[0] == "monomial" for event in events)
        event_vectors: List[Dict[str, object]] = []
        for event in events:
            if event[0] == "cz":
                _, qubit_j, qubit_k, sptm_prefix = event
                suffix = self._suffix_sptm(sptm_prefix, total)
                event_vectors.append(
                    {
                        "kind": "cz",
                        "j": [self._mode_vector(suffix, 2 * qubit_j), self._mode_vector(suffix, 2 * qubit_j + 1)],
                        "k": [self._mode_vector(suffix, 2 * qubit_k), self._mode_vector(suffix, 2 * qubit_k + 1)],
                    }
                )
            else:
                _, support, alpha, beta_kappa, sptm_prefix = event
                suffix = self._suffix_sptm(sptm_prefix, total)
                event_vectors.append(
                    {
                        "kind": "monomial",
                        "m": [self._mode_vector(suffix, mode) for mode in support],
                        "alpha": alpha if isinstance(alpha, torch.Tensor) else complex(alpha),
                        "beta_kappa": beta_kappa if isinstance(beta_kappa, torch.Tensor) else complex(beta_kappa),
                        "support": [int(mode) for mode in support],
                        "suffix": suffix,
                        "frame": sptm_prefix,
                    }
                )
        return event_vectors

    def _build_strings(self) -> List[Tuple[complex, List[torch.Tensor]]]:
        """Expand every event of the full state; later events sit to the left.

        :return: the ``(coefficient, vectors)`` strings, empty when the event list holds a monomial.
        :rtype: List[Tuple[complex, List[torch.Tensor]]]
        """
        if self.has_monomial_event:
            return []
        per_event_terms = [self._event_terms(payload, CZ_EXPANSION_TERMS) for payload in self._event_vectors]
        return self._expand_product_strings(list(reversed(per_event_terms)))

    def _build_branch_strings(self, history: Tuple[int, ...]) -> List[Tuple[complex, List[torch.Tensor]]]:
        """Strings of one branch's unnormalized state; later events sit to the left.

        :param history: the branch's type-0/type-1 choice per event, in circuit order.
        :return: the ``(coefficient, vectors)`` strings.
        :rtype: List[Tuple[complex, List[torch.Tensor]]]
        """
        if self.COMPRESS_FRAME_RUNS:
            return self._expand_product_strings(list(reversed(self._compressed_event_terms(history))))
        per_event_terms = []
        for choice, payload in zip(history, self._event_vectors):
            if payload["kind"] == "cz":
                if choice != 0:
                    per_event_terms.append(self._event_terms(payload, TYPE1_EXPANSION_TERMS))
            elif choice == 0:
                per_event_terms.append([(payload["alpha"], [])])
            else:
                per_event_terms.append([(payload["beta_kappa"], list(payload["m"]))])
        return self._expand_product_strings(list(reversed(per_event_terms)))

    def _compressed_event_terms(self, history: Tuple[int, ...]) -> List[List[Tuple[object, List[torch.Tensor]]]]:
        """Per-factor terms of one branch, with every same-frame run of monomial events multiplied out.

        :param history: the branch's type-0/type-1 choice per event, in circuit order.
        :return: the per-factor ``(coefficient, vectors)`` menus, in circuit order.
        :rtype: List[List[Tuple[object, List[torch.Tensor]]]]
        """
        per_factor_terms: List[List[Tuple[object, List[torch.Tensor]]]] = []
        run: Optional[Dict[str, object]] = None
        stacked = self._stacked_event_coefficients() if self.VECTORIZE_BRANCH_STRINGS else None
        chosen = None
        if stacked is not None:
            chosen = torch.as_tensor([choice != 0 for choice in history], dtype=torch.bool, device=stacked[0].device)

        def flush() -> None:
            if run is None:
                return
            reduced, sign = self._reduce_majorana_product(run["indices"])
            if stacked is None:
                coefficient = run["coefficient"]
                vectors = [self._mode_vector(run["suffix"], mode) for mode in reduced]
            else:
                coefficient = self._run_coefficient(
                    stacked, cast(torch.Tensor, chosen), cast(int, run["start"]), cast(int, run["stop"])
                )
                vectors = self._mode_vectors(cast(Optional[torch.Tensor], run["suffix"]), reduced)
            per_factor_terms.append([(coefficient * sign, vectors)])

        for position, (choice, payload) in enumerate(zip(history, self._event_vectors)):
            if payload["kind"] == "cz":
                flush()
                run = None
                if choice != 0:
                    per_factor_terms.append(self._event_terms(payload, TYPE1_EXPANSION_TERMS))
                continue
            if run is None or payload["frame"] is not run["frame"]:
                flush()
                run = {
                    "frame": payload["frame"],
                    "suffix": payload["suffix"],
                    "coefficient": 1.0,
                    "indices": [],
                    "start": position,
                }
            run["stop"] = position + 1
            if choice == 0:
                if stacked is None:
                    run["coefficient"] = run["coefficient"] * payload["alpha"]
            else:
                if stacked is None:
                    run["coefficient"] = run["coefficient"] * payload["beta_kappa"]
                run["indices"] = list(payload["support"]) + run["indices"]
        flush()
        return per_factor_terms

    def _stacked_event_coefficients(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The type-0 and type-1 coefficients of every event, stacked once per engine.

        :return: ``(alphas, beta_kappas)``, each ``(n_events,)`` on the engine's device (ones at the ``CZ`` events,
            which no run covers); ``None`` when a monomial coefficient is not a scalar (a batched angle), which keeps
            the event-by-event product.
        :rtype: Optional[Tuple[torch.Tensor, torch.Tensor]]
        """
        if not hasattr(self, "_event_coefficient_stack"):
            alphas: List[torch.Tensor] = []
            betas: List[torch.Tensor] = []
            scalar = True
            for payload in self._event_vectors:
                pair = (payload["alpha"], payload["beta_kappa"]) if payload["kind"] == "monomial" else (1.0, 1.0)
                for values, coefficient in zip((alphas, betas), pair):
                    if isinstance(coefficient, torch.Tensor):
                        scalar = scalar and coefficient.ndim == 0
                        values.append(coefficient.to(dtype=self._complex_dtype, device=self._device))
                    else:
                        values.append(torch.as_tensor(coefficient, dtype=self._complex_dtype, device=self._device))
            self._event_coefficient_stack = (torch.stack(alphas), torch.stack(betas)) if scalar and alphas else None
        return self._event_coefficient_stack

    def _run_coefficient(
        self, stacked: Tuple[torch.Tensor, torch.Tensor], chosen: torch.Tensor, start: int, stop: int
    ) -> torch.Tensor:
        """The coefficient of one same-frame run of a branch: the product of its events' chosen coefficients.

        :param stacked: the output of :meth:`_stacked_event_coefficients`.
        :param chosen: the ``(n_events,)`` mask of the branch's type-1 choices.
        :param start: first event of the run.
        :param stop: one past the last event of the run.
        :return: the scalar coefficient, differentiable with respect to every event coefficient.
        :rtype: torch.Tensor
        """
        alphas, betas = stacked
        return torch.where(chosen[start:stop], betas[start:stop], alphas[start:stop]).prod()

    def _mode_vectors(self, suffix: Optional[torch.Tensor], modes: Sequence[int]) -> List[torch.Tensor]:
        """The final-frame linear forms of several Majorana modes of one frame, from one gather.

        :param suffix: physical suffix SPTM ``(..., 2n, 2n)``, or ``None`` for identity.
        :param modes: physical Majorana indices at the event time.
        :return: one ``(..., D)`` coefficient vector per mode.
        :rtype: List[torch.Tensor]
        """
        if not modes:
            return []
        index = torch.as_tensor(list(modes), dtype=torch.long, device=self._device)
        if suffix is None:
            return list(self._eye.index_select(0, index).unbind(0))
        batch_shape = tuple(suffix.shape[:-2])
        block = torch.zeros(*batch_shape, len(modes), self.dim, dtype=self._complex_dtype, device=self._device)
        block[..., : 2 * self.n_phys] = suffix.index_select(-2, index)
        return list(block.unbind(-2))

    @staticmethod
    def _reduce_majorana_product(indices: Sequence[int]) -> Tuple[List[int], int]:
        """Reduce the Majorana product ``c_{i_1} c_{i_2} ...`` to ``sign * c_{reduced}`` in ascending order.

        :param indices: the factor indices, left to right.
        :return: the ascending reduced indices and the sign of the reordering.
        :rtype: Tuple[List[int], int]
        """
        reduced: List[int] = []
        sign = 1
        for index in indices:
            position = len(reduced)
            while position > 0 and reduced[position - 1] > index:
                position -= 1
            if (len(reduced) - position) % 2 == 1:
                sign = -sign
            if position > 0 and reduced[position - 1] == index:
                del reduced[position - 1]
            else:
                reduced.insert(position, index)
        return reduced, sign

    def _bucketed_jobs_sum(
        self,
        jobs: List,
        weighted_observables: List[Tuple[complex, List[torch.Tensor]]],
        contraction: torch.Tensor,
    ) -> torch.Tensor:
        """Sum the branch-pair sandwiches in chunks instead of stacking all of them at once.

        :param jobs: the ``(bra_groups, ket_groups)`` pairs to evaluate.
        :param weighted_observables: the ``(weight, vectors)`` observable monomials.
        :param contraction: the contraction matrix.
        :return: the complex sum over every job.
        :rtype: torch.Tensor
        """
        jobs, weighted_observables = self._aligned_to(contraction, jobs, weighted_observables)
        if len(jobs) <= self.BRANCH_PAIR_CHUNK:
            return super()._bucketed_jobs_sum(jobs, weighted_observables, contraction)
        total = None
        for start in range(0, len(jobs), self.BRANCH_PAIR_CHUNK):
            part = super()._bucketed_jobs_sum(
                jobs[start : start + self.BRANCH_PAIR_CHUNK], weighted_observables, contraction
            )
            total = part if total is None else total + part
        return total

    @classmethod
    def _aligned_to(
        cls,
        contraction: torch.Tensor,
        jobs: List,
        weighted_observables: List[Tuple[complex, List[torch.Tensor]]],
    ) -> Tuple[List, List[Tuple[complex, List[torch.Tensor]]]]:
        """Put every tensor of a bucketed sum on the contraction's device.

        :param contraction: the contraction matrix, whose device every returned tensor will share.
        :param jobs: the ``(bra_groups, ket_groups)`` pairs, whose groups hold coefficient tensors.
        :param weighted_observables: the ``(weight, vectors)`` observable monomials.
        :return: the same structures with every tensor on the contraction's device.
        :rtype: Tuple[List, List[Tuple[complex, List[torch.Tensor]]]]
        """
        if not isinstance(contraction, torch.Tensor):
            return jobs, weighted_observables
        device = contraction.device

        def move(value):
            if isinstance(value, torch.Tensor):
                return value.to(device) if value.device != device else value
            if isinstance(value, (list, tuple)):
                return type(value)(move(item) for item in value)
            if isinstance(value, dict):
                return {key: move(item) for key, item in value.items()}
            return value

        return move(jobs), move(weighted_observables)

    def branch_pair_hamiltonian_expval(
        self,
        observable: object,
        wires: List,
        histories: List[Tuple[int, ...]],
        pair_mask: np.ndarray,
    ) -> TensorLike:
        """The masked-pair contribution of one observable, through the batched termwise engine.

        :param observable: a Pauli-decomposable observable (exposing ``observable.terms()``).
        :param wires: device wire labels in qubit order.
        :param histories: per-branch type-0/type-1 choices, aligned with the covariance tensor.
        :param pair_mask: boolean ``(chi, chi)`` mask of the branch pairs to evaluate.
        :return: real sum of the masked pair contributions (scalar or batched ``(...)``).
        :rtype: TensorLike
        """
        return self.branch_pair_termwise_expvals([observable], wires, histories, pair_mask)[0]

    def branch_pair_termwise_expvals(
        self,
        observables: Sequence[object],
        wires: List,
        histories: List[Tuple[int, ...]],
        pair_mask: np.ndarray,
    ) -> TensorLike:
        """The masked-pair contribution of every observable, resolved per observable, in one pass.

        :param observables: the Pauli-decomposable observables to evaluate, in order.
        :param wires: device wire labels in qubit order.
        :param histories: per-branch type-0/type-1 choices, aligned with the covariance tensor.
        :param pair_mask: boolean ``(chi, chi)`` mask of the branch pairs to evaluate.
        :return: real ``(len(observables), ...)`` tensor of masked-pair contributions.
        :rtype: TensorLike
        """
        observable_list = list(observables)
        contraction = self._get_contraction_g()
        owned_observables = [
            (owner, weight, self._vectors_to_tensor(vectors))
            for owner, observable in enumerate(observable_list)
            for weight, vectors in self._hamiltonian_weighted_observables(observable, wires)
        ]
        mask = np.asarray(pair_mask, dtype=bool)
        symmetric = (
            mask.ndim == 2
            and mask.shape[0] == mask.shape[1]
            and np.array_equal(mask, mask.T)
            and all(self._is_real_weighted(observable) for observable in observable_list)
        )
        streamed = 1 <= len(observable_list) <= int(self.STREAM_MAX_OBSERVABLES)
        if self.STREAM_GRADIENT and torch.is_grad_enabled() and streamed and not self._batch_shape():
            if symmetric:
                weighted_jobs = [
                    (2.0, self._jobs(histories, np.triu(mask, 1))),
                    (1.0, self._jobs(histories, np.diag(np.diagonal(mask)))),
                ]
            else:
                weighted_jobs = [(1.0, self._jobs(histories, mask))]
            total = self._streamed_masked_sum(weighted_jobs, owned_observables, contraction, len(observable_list))
            return convert_and_cast_like(total.reshape(len(observable_list)), qml.math.real(self.lam_g))
        if symmetric:
            upper = self._termwise_jobs_sum(
                self._jobs(histories, np.triu(mask, 1)), owned_observables, contraction, len(observable_list)
            )
            totals = 2.0 * qml.math.real(upper)
            if np.diagonal(mask).any():
                diagonal = self._termwise_jobs_sum(
                    self._jobs(histories, np.diag(np.diagonal(mask))),
                    owned_observables,
                    contraction,
                    len(observable_list),
                )
                totals = totals + qml.math.real(diagonal)
        else:
            totals = self._termwise_jobs_sum(
                self._jobs(histories, mask), owned_observables, contraction, len(observable_list)
            )
        return convert_and_cast_like(qml.math.real(totals), qml.math.real(self.lam_g))

    @staticmethod
    def _is_real_weighted(observable: object) -> bool:
        """Whether the observable is a real-weighted sum of Pauli words, hence Hermitian.

        :param observable: a Pauli-decomposable observable.
        :return: ``True`` when every coefficient of ``observable.terms()`` is real (a bare Pauli word has none).
        :rtype: bool
        """
        try:
            coefficients, _ = observable.terms()
        except Exception:  # noqa: BLE001 -- a bare Pauli word without a terms() decomposition is Hermitian
            return True
        return all(abs(complex(qml.math.toarray(coefficient)).imag) == 0.0 for coefficient in coefficients)

    def _jobs(self, histories: List[Tuple[int, ...]], pair_mask: np.ndarray) -> List:
        """The ``(bra_groups, ket_groups)`` job of every branch pair the mask selects, in row-major order.

        :param histories: per-branch type-0/type-1 choices, aligned with the covariance tensor.
        :param pair_mask: boolean ``(chi, chi)`` selection of the pairs.
        :return: one job per selected pair.
        :rtype: List
        """
        rows, cols = np.nonzero(pair_mask)
        if not rows.size:
            return []
        used = np.unique(np.concatenate([rows, cols]))
        self._prefill_history_groups([histories[index] for index in used])
        groups = {int(index): self._get_history_groups(histories[index]) for index in used}
        return [
            (groups[bra_index][0], groups[ket_index][1]) for bra_index, ket_index in zip(rows.tolist(), cols.tolist())
        ]

    def _history_run_plan(self) -> Optional[List[Tuple[int, int, Optional[torch.Tensor]]]]:
        """The same-frame runs of the event list, for :meth:`_prefill_history_groups`.

        :return: per run, ``(start, stop, suffix)`` with the run's events ``start:stop`` and its physical suffix SPTM
            (``None`` for the identity); ``None`` when the batched build does not apply (a ``CZ`` event, a batched state
            or coefficient, or the flags off).
        :rtype: Optional[List[Tuple[int, int, Optional[torch.Tensor]]]]
        """
        if not hasattr(self, "_history_run_plan_cache"):
            plan: Optional[List[Tuple[int, int, Optional[torch.Tensor]]]] = []
            applicable = (
                self.BATCH_BRANCH_HISTORIES
                and self.COMPRESS_FRAME_RUNS
                and self.VECTORIZE_BRANCH_STRINGS
                and not self._batch_shape()
                and self._stacked_event_coefficients() is not None
            )
            frame: object = None
            for position, payload in enumerate(self._event_vectors if applicable else []):
                suffix = payload.get("suffix")
                support = [int(mode) for mode in payload.get("support", [])] if payload["kind"] == "monomial" else []
                ascending = all(first < second for first, second in zip(support, support[1:]))
                if (
                    payload["kind"] != "monomial"
                    or not ascending
                    or (isinstance(suffix, torch.Tensor) and suffix.dim() != 2)
                ):
                    applicable = False
                    break
                if plan and payload["frame"] is frame:
                    start, _, run_suffix = plan[-1]
                    plan[-1] = (start, position + 1, run_suffix)
                else:
                    plan.append((position, position + 1, cast(Optional[torch.Tensor], suffix)))
                    frame = payload["frame"]
            self._history_run_plan_cache = plan if applicable and plan else None
        return self._history_run_plan_cache

    def _prefill_history_groups(self, histories: Sequence[Tuple[int, ...]]) -> None:
        """Build the string groups of many branch histories at once, into the parent's per-history cache.

        :param histories: the histories to build.
        :return: None
        """
        plan = self._history_run_plan()
        if plan is None:
            return
        n_events = len(self._event_vectors)
        missing = [
            key
            for key in dict.fromkeys(tuple(history) for history in histories)
            if key not in self._history_groups and len(key) == n_events
        ]
        if len(missing) < 2:
            return
        two_n = 2 * self.n_phys
        choices = np.asarray(missing, dtype=bool)
        n_histories = int(choices.shape[0])
        reduced = np.zeros((n_histories, len(plan), two_n), dtype=bool)
        signs = np.ones(n_histories, dtype=np.int64)
        for run_index, (start, stop, _) in enumerate(plan):
            bits = np.zeros((n_histories, two_n + 1), dtype=bool)
            for position in range(stop - 1, start - 1, -1):
                chosen = choices[:, position]
                if not chosen.any():
                    continue
                support = np.asarray(self._event_vectors[position]["support"], dtype=np.int64)
                at_least = np.cumsum(bits[:, ::-1], axis=1)[:, ::-1]
                crossings = at_least[:, support + 1].sum(axis=1)
                flip = chosen & (crossings % 2 == 1)
                signs[flip] = -signs[flip]
                bits[np.ix_(chosen, support)] ^= True
            reduced[:, run_index, :] = bits[:, :two_n]

        history_index, run_from_last, mode = np.nonzero(reduced[:, ::-1, :])
        ket_rows = run_from_last * two_n + mode
        counts = np.bincount(history_index, minlength=n_histories)
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
        within = np.arange(ket_rows.shape[0]) - offsets[history_index]
        bra_rows = ket_rows[offsets[history_index] + counts[history_index] - 1 - within]

        blocks = []
        for _, _, suffix in reversed(plan):
            if suffix is None:
                blocks.append(self._eye[:two_n])
            else:
                block = torch.zeros(two_n, self.dim, dtype=self._complex_dtype, device=self._device)
                block[:, :two_n] = suffix.to(dtype=self._complex_dtype, device=self._device)
                blocks.append(block)
        table = torch.cat(blocks, dim=0)
        segment_counts = [int(count) for count in counts]
        kets = SegmentGather.apply(
            table, torch.as_tensor(ket_rows, dtype=torch.long, device=self._device), segment_counts
        )
        bras = SegmentGather.apply(
            torch.conj_physical(table),
            torch.as_tensor(bra_rows, dtype=torch.long, device=self._device),
            segment_counts,
        )
        alphas, betas = cast(Tuple[torch.Tensor, torch.Tensor], self._stacked_event_coefficients())
        chosen_tensor = torch.as_tensor(choices, dtype=torch.bool, device=alphas.device)
        coefficients = torch.where(chosen_tensor, betas, alphas).prod(dim=1) * torch.as_tensor(
            signs, dtype=alphas.dtype, device=alphas.device
        )
        coefficient_list = SegmentGather.apply(
            coefficients.to(self._complex_dtype),
            torch.arange(n_histories, dtype=torch.long, device=coefficients.device),
            [1] * n_histories,
        )
        for position, key in enumerate(missing):
            length = segment_counts[position]
            coefficient = coefficient_list[position]
            self._history_groups[key] = (
                {length: (coefficient, bras[position].unsqueeze(0))},
                {length: (coefficient, kets[position].unsqueeze(0))},
            )

    def _termwise_sub_groups(
        self,
        jobs: List,
    ) -> Dict[
        Tuple[int, int, int, int], Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]
    ]:
        """Group the jobs by the shape signature that lets their sandwiches be stacked together.

        :param jobs: the ``(bra_groups, ket_groups)`` pairs to group.
        :return: per signature, the ``(bra_coefficients, bras, ket_coefficients, kets)`` lists.
        :rtype: Dict[Tuple[int, int, int, int], Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor],
            List[torch.Tensor]]]
        """
        sub_groups: Dict[Tuple[int, int, int, int], Tuple[List, List, List, List]] = {}
        for bra_groups, ket_groups in jobs:
            for bra_length, (bra_coefficients, bras) in bra_groups.items():
                for ket_length, (ket_coefficients, kets) in ket_groups.items():
                    key = (bra_length, int(bras.shape[0]), ket_length, int(kets.shape[0]))
                    entry = sub_groups.setdefault(key, ([], [], [], []))
                    entry[0].append(bra_coefficients)
                    entry[1].append(bras)
                    entry[2].append(ket_coefficients)
                    entry[3].append(kets)
        return sub_groups

    def _termwise_job_block(self, n_pair_rows: int, n_observables: int, length: int) -> int:
        """How many jobs may share one broadcast sandwich block under the memory target.

        :param n_pair_rows: ``n_bras * n_kets``, the string pairs each job contributes.
        :param n_observables: observable monomials of the block's support size.
        :param length: total Majorana factors per sandwich.
        :return: the block size in jobs, at least 1.
        :rtype: int
        """
        widest = max(1, length, self.dim)
        row_bytes = max(1, n_pair_rows) * max(1, n_observables) * max(1, length) * widest * 16
        return max(1, int(self._target_bytes() // (self.LIVE_SANDWICH_TENSORS * row_bytes)))

    def _master_job_block(self, n_pair_rows: int, lead_length: int) -> int:
        """How many jobs may share one block of the master-Wick path under the memory target.

        :param n_pair_rows: ``n_bras * n_kets``, the string pairs each job contributes.
        :param lead_length: ``|bra| + |ket|`` of the signature.
        :return: the block size in jobs, at least 1.
        :rtype: int
        """
        width = max(1, lead_length + self.dim)
        starts = max(1, self.dim // 2)
        pair_bytes = 16 * width * width * (starts + 2)
        row_bytes = max(1, n_pair_rows) * pair_bytes
        return max(1, int(self._target_bytes() // (self.LIVE_SANDWICH_TENSORS * row_bytes)))

    def _lead_bound(self, lead_length: int) -> int:
        """The merge bucket of a total lead length: the first of :attr:`MERGE_LEAD_BOUNDS` that holds it.

        :param lead_length: ``|bra| + |ket|`` of a string pair.
        :return: the bound; past the last one, the next multiple of the last step (of the last bound when there is only
            one, of 16 when there is none).
        :rtype: int
        """
        bounds = tuple(int(bound) for bound in self.MERGE_LEAD_BOUNDS)
        for bound in bounds:
            if lead_length <= bound:
                return bound
        step = bounds[-1] - bounds[-2] if len(bounds) > 1 else (bounds[-1] if bounds else 16)
        step = max(1, step)
        return int(-(-int(lead_length) // step) * step)

    def _merged_sub_groups(
        self,
        sub_groups: Dict[Tuple[int, int, int, int], Tuple[List, List, List, List]],
        supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> Tuple[
        Dict[Tuple[int, int, int, int], Tuple[List, List, List, List]],
        List[Tuple[Tuple[int, int, int], Tuple[List, List, List, List, List, List], Dict[int, int]]],
    ]:
        """Merge the signatures the master path can pad into one group per ``(n_bras, n_kets, parity, bound)``.

        :param sub_groups: the output of :meth:`_termwise_sub_groups`.
        :param supports: the output of :meth:`_termwise_supports`.
        :return: ``(remaining, merged)``: the signatures left to the per-signature plan, and per merged group its
            ``(n_bras, n_kets, longest lead)``, its ``(bra_coefficients, bras, ket_coefficients, kets, bra_lengths,
            ket_lengths)`` lists and its support size -> sandwich length map (at the longest lead).
        :rtype: Tuple[Dict[Tuple[int, int, int, int], Tuple[List, List, List, List]], List[Tuple[Tuple[int, int, int],
            Tuple[List, List, List, List, List, List], Dict[int, int]]]]
        """
        remaining: Dict[Tuple[int, int, int, int], Tuple[List, List, List, List]] = {}
        collected: Dict[Tuple[int, int, int, int], List[Tuple[int, int, Tuple[List, List, List, List]]]] = {}
        planned: Dict[int, bool] = {}
        for key, lists in sub_groups.items():
            bra_length, n_bras, ket_length, n_kets = key
            total = bra_length + ket_length
            lengths = {
                n_observable: total + n_observable for n_observable in supports if (total + n_observable) % 2 == 0
            }
            if total > 0 and lengths and total % 2 not in planned:
                planned[total % 2] = self._merged_plan(supports, lengths) is not None
            if total == 0 or not lengths or not planned[total % 2]:
                remaining[key] = lists
                continue
            collected.setdefault((n_bras, n_kets, total % 2, self._lead_bound(total)), []).append(
                (bra_length, ket_length, lists)
            )
        if not collected:
            return remaining, []
        bra_rows = max(bra_length for entries in collected.values() for bra_length, _, _ in entries)
        ket_rows = max(ket_length for entries in collected.values() for _, ket_length, _ in entries)
        padded: Dict[Tuple[int, int], torch.Tensor] = {}

        def pad(tensor: torch.Tensor, rows: int) -> torch.Tensor:
            key = (id(tensor), rows)
            if key not in padded:
                missing = rows - int(tensor.shape[-2])
                padded[key] = tensor if missing == 0 else torch.nn.functional.pad(tensor, (0, 0, 0, missing))
            return padded[key]

        merged = []
        for (n_bras, n_kets, parity, _), entries in collected.items():
            entries.sort(key=lambda entry: entry[0] + entry[1])
            merged_lists: Tuple[List, List, List, List, List, List] = ([], [], [], [], [], [])
            for bra_length, ket_length, (bra_coefficients, bras, ket_coefficients, kets) in entries:
                merged_lists[0].extend(bra_coefficients)
                merged_lists[1].extend(pad(item, bra_rows) for item in bras)
                merged_lists[2].extend(ket_coefficients)
                merged_lists[3].extend(pad(item, ket_rows) for item in kets)
                merged_lists[4].extend([bra_length] * len(bras))
                merged_lists[5].extend([ket_length] * len(kets))
            longest = max(bra_length + ket_length for bra_length, ket_length, _ in entries)
            lengths = {
                n_observable: longest + n_observable for n_observable in supports if (parity + n_observable) % 2 == 0
            }
            merged.append(((n_bras, n_kets, longest), merged_lists, lengths))
        return remaining, merged

    def _merged_plan(
        self, supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], lengths: Dict[int, int]
    ) -> Optional[Tuple[torch.Tensor, Dict[int, torch.Tensor]]]:
        """The observable modes of a merged block: :meth:`_master_plan`, extended to the bare sandwich.

        :param supports: the output of :meth:`_termwise_supports`.
        :param lengths: observable support size -> sandwich length, for this group.
        :return: ``(modes, positions)`` as :meth:`_master_plan` returns them, empty for a block whose only support size
            is zero; or ``None``.
        :rtype: Optional[Tuple[torch.Tensor, Dict[int, torch.Tensor]]]
        """
        if set(lengths) == {0}:
            return torch.zeros((0,), dtype=torch.long, device=self._device), {}
        return self._master_plan(supports, lengths)

    def _merged_job_block(
        self,
        n_pair_rows: int,
        lead_length: int,
        supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        lengths: Dict[int, int],
    ) -> int:
        """How many jobs may share one merged block under the memory target.

        :param n_pair_rows: ``n_bras * n_kets``, the string pairs each job contributes.
        :param lead_length: the largest ``|bra| + |ket|`` of the group.
        :param supports: the output of :meth:`_termwise_supports`.
        :param lengths: observable support size -> sandwich length at the longest lead.
        :return: the block size in jobs, at least 1.
        :rtype: int
        """
        width = max(1, lead_length + self.dim)
        deferred = int(self.MERGED_DEFERRED_ESTIMATE)
        pair_bytes = 16 * width * width * self.MERGED_LIVE_MASTERS
        candidates: List[int] = []
        if self.LEAD_ELIMINATION:
            groups = [
                int(supports[n_observable][0].shape[0]) * (deferred + n_observable) ** 2 for n_observable in lengths
            ]
            pair_bytes += 16 * (self.MERGED_KEPT_TERM_COPIES * sum(groups) + self.LIVE_SANDWICH_TENSORS * max(groups))
        else:
            candidates.extend(
                self._termwise_job_block(n_pair_rows, int(supports[n_observable][0].shape[0]), length)
                for n_observable, length in lengths.items()
            )
            if self.PAD_PFAFFIANS:
                n_terms_total = sum(int(supports[n_observable][0].shape[0]) for n_observable in lengths)
                candidates.append(self._termwise_job_block(n_pair_rows, n_terms_total, max(lengths.values())))
        candidates.append(max(1, int(self._target_bytes() // (max(1, n_pair_rows) * pair_bytes))))
        return min(candidates)

    def _target_bytes(self) -> int:
        """The memory target of one block: :attr:`GPU_TARGET_FRACTION` of the card on a GPU, else
        :attr:`SANDWICH_TARGET_BYTES`.

        :return: the target in bytes.
        :rtype: int
        """
        device = torch.device(self._device) if self._device is not None else torch.device("cpu")
        if self.GPU_TARGET_FRACTION is None or device.type != "cuda":
            return int(self.SANDWICH_TARGET_BYTES)
        return int(self.GPU_TARGET_FRACTION * torch.cuda.get_device_properties(device).total_memory)

    def _block_cost(self, entry: Tuple[Tuple[List, ...], int, int, Dict[int, int]]) -> float:
        """A rough cost of one block of the plan, for splitting the blocks over devices.

        :param entry: ``(lists, start, stop, lengths)`` from :meth:`_termwise_blocks`.
        :return: the estimated cost.
        :rtype: float
        """
        lists, start, stop, _ = entry
        stop = min(stop, len(lists[0]))
        if stop <= start:
            return 0.0
        n_bras, n_kets = int(lists[0][start].shape[0]), int(lists[2][start].shape[0])
        if len(lists) == 6:
            lead = max(bra + ket for bra, ket in zip(lists[4][start:stop], lists[5][start:stop]))
            return float(stop - start) * n_bras * n_kets * float(lead + self.dim) ** 3
        width = int(lists[1][start].shape[-2]) + int(lists[3][start].shape[-2]) + self.dim
        return float(stop - start) * n_bras * n_kets * float(width) ** 3

    def _stacked_wick_pfaffians(self, stacked_vectors: torch.Tensor, contraction: torch.Tensor) -> torch.Tensor:
        """The parent's batched Wick Pfaffians, through the dtype-only cast (see
        :func:`~majorana_optimization.matchcake_patch.complex_pfaffian.signed_pfaffian_complex`).

        :param stacked_vectors: ordered factors ``(..., length, D)`` with even ``length``.
        :param contraction: the contraction matrix ``(..., D, D)``.
        :return: the Pfaffians ``(...)``.
        :rtype: torch.Tensor
        """
        raw = stacked_vectors @ contraction @ stacked_vectors.transpose(-1, -2)
        upper = torch.triu(raw, diagonal=1)
        return signed_pfaffian_complex(upper - upper.transpose(-1, -2))

    def _termwise_jobs_sum(
        self,
        jobs: List,
        owned_observables: List[Tuple[int, complex, torch.Tensor]],
        contraction: torch.Tensor,
        n_observables: int,
    ) -> torch.Tensor:
        """Per-observable sum of ``w conj(c_a) c_b <bra_a | obs | ket_b>`` over jobs and string pairs.

        :param jobs: the ``(bra_groups, ket_groups)`` pairs to evaluate.
        :param owned_observables: ``(owner, weight, vectors)`` per observable monomial, where ``owner`` indexes the
            observable the monomial belongs to.
        :param contraction: the contraction matrix.
        :param n_observables: length of the returned vector.
        :return: complex ``(n_observables, ...)`` sums.
        :rtype: torch.Tensor
        """
        supports = self._termwise_supports(owned_observables)
        totals = torch.zeros((n_observables, *self._batch_shape()), dtype=self._complex_dtype, device=self._device)
        for lists, start, stop, lengths in self._termwise_blocks(jobs, supports):
            totals = totals + self._termwise_block_contribution(
                lists, start, stop, lengths, supports, contraction, n_observables
            )
        return totals

    def _termwise_supports(
        self, owned_observables: List[Tuple[int, complex, torch.Tensor]]
    ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """The observable monomials grouped by support size, as ``(owners, weights, stacked vectors)``.

        :param owned_observables: ``(owner, weight, vectors)`` per observable monomial.
        :return: per support size, the owner indices, the weights and the stacked ``(n_terms, *batch, n, D)`` vectors.
        :rtype: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        """
        by_support: Dict[int, Tuple[List[int], List[complex], List[torch.Tensor]]] = {}
        for owner, weight, observable in owned_observables:
            entry = by_support.setdefault(int(observable.shape[-2]), ([], [], []))
            entry[0].append(owner)
            entry[1].append(weight)
            entry[2].append(observable)
        return {
            n_observable: (
                torch.as_tensor(owners, dtype=torch.long, device=self._device),
                torch.as_tensor(weights, dtype=self._complex_dtype, device=self._device),
                torch.stack(observables),
            )
            for n_observable, (owners, weights, observables) in by_support.items()
        }

    def _termwise_blocks(
        self, jobs: List, supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> List[Tuple[Tuple[List, ...], int, int, Dict[int, int]]]:
        """The evaluation plan: one ``(lists, start, stop, lengths)`` entry per broadcast block of jobs.

        :param jobs: the ``(bra_groups, ket_groups)`` pairs to evaluate.
        :param supports: the output of :meth:`_termwise_supports`.
        :return: the blocks, in evaluation order.
        :rtype: List[Tuple[Tuple[List, List, List, List], int, int, Dict[int, int]]]
        """
        blocks: List[Tuple[Tuple[List, ...], int, int, Dict[int, int]]] = []
        sub_groups = self._termwise_sub_groups(jobs)
        if self.MERGE_SIGNATURES and self._use_master_wick() and not self._batch_shape():
            sub_groups, merged_groups = self._merged_sub_groups(sub_groups, supports)
            for (n_bras, n_kets, lead_length), merged_lists, lengths in merged_groups:
                block = self._merged_job_block(n_bras * n_kets, lead_length, supports, lengths)
                for start in range(0, len(merged_lists[0]), block):
                    blocks.append((merged_lists, start, start + block, lengths))
        for (bra_length, n_bras, ket_length, n_kets), lists in sub_groups.items():
            lengths = {
                n_observable: bra_length + n_observable + ket_length
                for n_observable in supports
                if (bra_length + n_observable + ket_length) % 2 == 0
            }
            if not lengths:
                continue
            candidates = [
                self._termwise_job_block(n_bras * n_kets, int(supports[n_observable][0].shape[0]), length)
                for n_observable, length in lengths.items()
                if length > 0
            ]
            if self._use_master_wick() and self.PAD_PFAFFIANS and candidates:
                n_terms_total = sum(
                    int(supports[n_observable][0].shape[0]) for n_observable, length in lengths.items() if length > 0
                )
                candidates.append(self._termwise_job_block(n_bras * n_kets, n_terms_total, max(lengths.values())))
            if candidates and self._takes_master_path(supports, lengths):
                candidates.append(self._master_job_block(n_bras * n_kets, bra_length + ket_length))
            block = min(candidates) if candidates else len(lists[0])
            for start in range(0, len(lists[0]), block):
                blocks.append((lists, start, start + block, lengths))
        return blocks

    def _termwise_block_contribution(
        self,
        lists: Tuple[List, ...],
        start: int,
        stop: int,
        lengths: Dict[int, int],
        supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        contraction: torch.Tensor,
        n_observables: int,
        substitute: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """The per-observable contribution of one block of the plan.

        :param lists: the signature's ``(bra_coefficients, bras, ket_coefficients, kets)`` lists.
        :param start: first job of the block.
        :param stop: one past the last job of the block.
        :param lengths: observable support size -> sandwich length, for this signature.
        :param supports: the output of :meth:`_termwise_supports`.
        :param contraction: the contraction matrix.
        :param n_observables: length of the returned vector.
        :param substitute: maps every input tensor to the tensor to compute with (the streamed gradient's leaves);
            ``None`` computes with the inputs themselves.
        :return: complex ``(n_observables, ...)`` contribution.
        :rtype: torch.Tensor
        """
        pick = substitute if substitute is not None else (lambda tensor: tensor)
        batch_shape = self._batch_shape()
        if len(lists) == 6:
            return self._merged_block_sum(lists, start, stop, lengths, supports, pick, pick(contraction), n_observables)
        bra_coefficients = torch.stack([pick(item) for item in lists[0][start:stop]])
        bras = torch.stack([pick(item) for item in lists[1][start:stop]])
        ket_coefficients = torch.stack([pick(item) for item in lists[2][start:stop]])
        kets = torch.stack([pick(item) for item in lists[3][start:stop]])
        totals = torch.zeros((n_observables, *batch_shape), dtype=self._complex_dtype, device=bras.device)
        plan = self._master_plan(supports, lengths) if self._use_master_wick() and not batch_shape else None
        if plan is not None:
            return totals + self._master_block_sum(
                bra_coefficients,
                bras,
                ket_coefficients,
                kets,
                supports,
                lengths,
                plan,
                pick,
                pick(contraction),
                n_observables,
            )
        for n_observable, length in lengths.items():
            owner_tensor, weight_tensor, stacked_observables = supports[n_observable]
            owner_tensor, weight_tensor, stacked_observables = (
                pick(owner_tensor),
                pick(weight_tensor),
                pick(stacked_observables),
            )
            if length == 0:
                pair_weights = (torch.conj(bra_coefficients)[:, :, None] * ket_coefficients[:, None, :]).sum()
                totals = totals.index_add(
                    0,
                    owner_tensor,
                    (weight_tensor * pair_weights)
                    .reshape(-1, *([1] * len(batch_shape)))
                    .expand(owner_tensor.shape[0], *batch_shape),
                )
                continue
            totals = totals + self._termwise_block_sum(
                bra_coefficients,
                bras,
                ket_coefficients,
                kets,
                owner_tensor,
                weight_tensor,
                stacked_observables,
                pick(contraction),
                n_observables,
            )
        return totals

    def _use_master_wick(self) -> bool:
        """Whether this engine evaluates sandwiches through the master Wick matrix (see :attr:`MASTER_WICK`).

        :return: ``True`` on a CUDA device when :attr:`MASTER_WICK` is set, or anywhere with :attr:`MASTER_WICK_ON_CPU`.
        :rtype: bool
        """
        if not self.MASTER_WICK:
            return False
        return self.MASTER_WICK_ON_CPU or getattr(self._device, "type", "cpu") == "cuda"

    def _takes_master_path(
        self, supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], lengths: Dict[int, int]
    ) -> bool:
        """Whether a signature's blocks are evaluated by the master-Wick path (the condition of
        :meth:`_termwise_block_contribution`).

        :param supports: the output of :meth:`_termwise_supports`.
        :param lengths: observable support size -> sandwich length, for this signature.
        :return: ``True`` when the master path applies.
        :rtype: bool
        """
        return self._use_master_wick() and not self._batch_shape() and self._master_plan(supports, lengths) is not None

    def _master_plan(
        self, supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], lengths: Dict[int, int]
    ) -> Optional[Tuple[torch.Tensor, Dict[int, torch.Tensor]]]:
        """The observable modes of a block, when every monomial is a plain ascending set of Majorana modes.

        :param supports: the output of :meth:`_termwise_supports`.
        :param lengths: observable support size -> sandwich length, for this signature.
        :return: ``(modes, positions)``: the ascending union of the modes, and per support size the ``(n_terms, size)``
            positions of each term's modes in it; or ``None``.
        :rtype: Optional[Tuple[torch.Tensor, Dict[int, torch.Tensor]]]
        """
        indices: Dict[int, torch.Tensor] = {}
        for n_observable in lengths:
            if n_observable == 0:
                continue
            observables = supports[n_observable][2]
            if observables.requires_grad or observables.ndim != 3:
                return None
            magnitude = observables.abs()
            index = magnitude.argmax(dim=-1)
            unit = torch.zeros_like(observables).scatter_(-1, index[..., None], 1.0)
            if not torch.equal(observables, unit):
                return None
            if index.shape[-1] > 1 and not bool((index[:, 1:] > index[:, :-1]).all()):
                return None
            indices[n_observable] = index
        if not indices:
            return None
        modes = torch.unique(torch.cat([index.reshape(-1) for index in indices.values()]))
        positions = {size: torch.searchsorted(modes, index) for size, index in indices.items()}
        return modes, positions

    def _master_block_sum(
        self,
        bra_coefficients: torch.Tensor,
        bras: torch.Tensor,
        ket_coefficients: torch.Tensor,
        kets: torch.Tensor,
        supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        lengths: Dict[int, int],
        plan: Tuple[torch.Tensor, Dict[int, torch.Tensor]],
        pick: Callable[[torch.Tensor], torch.Tensor],
        contraction: torch.Tensor,
        n_observables: int,
    ) -> torch.Tensor:
        """Every sandwich of a block as a principal submatrix of one Wick matrix per string pair.

        :param bra_coefficients: ``(n_jobs, n_bras)`` bra string coefficients.
        :param bras: ``(n_jobs, n_bras, bra_length, D)`` bra factors.
        :param ket_coefficients: ``(n_jobs, n_kets)`` ket string coefficients.
        :param kets: ``(n_jobs, n_kets, ket_length, D)`` ket factors.
        :param supports: the output of :meth:`_termwise_supports`.
        :param lengths: observable support size -> sandwich length, for this signature.
        :param plan: the output of :meth:`_master_plan`.
        :param pick: the leaf substitution of the streamed gradient (identity otherwise).
        :param contraction: the contraction matrix ``(D, D)``.
        :param n_observables: length of the returned vector.
        :return: complex ``(n_observables,)`` contribution.
        :rtype: torch.Tensor
        """
        modes, positions = plan
        n_jobs, n_bras, bra_length = bras.shape[0], bras.shape[1], bras.shape[-2]
        n_kets, ket_length = kets.shape[1], kets.shape[-2]
        n_modes = int(modes.shape[0])
        eye = pick(self._eye)
        unit = eye.index_select(0, modes.to(eye.device))
        bra_c = bras @ contraction
        unit_c = unit @ contraction
        ket_c = kets @ contraction
        grid = (n_jobs, n_bras, n_kets)
        bra_bra = torch.triu(bra_c @ bras.transpose(-1, -2), diagonal=1)[:, :, None].expand(
            *grid, bra_length, bra_length
        )
        bra_unit = (bra_c @ unit.transpose(-1, -2))[:, :, None].expand(*grid, bra_length, n_modes)
        bra_ket = torch.einsum("jaxd,jbyd->jabxy", bra_c, kets)
        unit_unit = torch.triu(unit_c @ unit.transpose(-1, -2), diagonal=1).expand(*grid, n_modes, n_modes)
        unit_ket = (unit_c @ kets.transpose(-1, -2))[:, None].expand(*grid, n_modes, ket_length)
        ket_ket = torch.triu(ket_c @ kets.transpose(-1, -2), diagonal=1)[:, None].expand(*grid, ket_length, ket_length)
        zeros = bra_ket.new_zeros
        upper = torch.cat(
            [
                torch.cat([bra_bra, bra_unit, bra_ket], dim=-1),
                torch.cat([zeros(*grid, n_modes, bra_length), unit_unit, unit_ket], dim=-1),
                torch.cat([zeros(*grid, ket_length, bra_length), zeros(*grid, ket_length, n_modes), ket_ket], dim=-1),
            ],
            dim=-2,
        )
        master = upper - upper.transpose(-1, -2)
        pair_weights = torch.conj(bra_coefficients)[:, :, None] * ket_coefficients[:, None, :]
        return self._master_terms_sum(
            master, pair_weights, bra_length, n_modes, ket_length, supports, lengths, positions, pick, n_observables
        )

    def _merged_block_sum(
        self,
        lists: Tuple[List, ...],
        start: int,
        stop: int,
        lengths: Dict[int, int],
        supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        pick: Callable[[torch.Tensor], torch.Tensor],
        contraction: torch.Tensor,
        n_observables: int,
    ) -> torch.Tensor:
        """One block of string pairs of different lengths, through one padded master per pair.

        :param lists: the group's ``(bra_coefficients, bras, ket_coefficients, kets, bra_lengths, ket_lengths)`` lists,
            the factors zero-padded to common row counts.
        :param start: first job of the block.
        :param stop: one past the last job of the block.
        :param lengths: observable support size -> sandwich length, for this group.
        :param supports: the output of :meth:`_termwise_supports`.
        :param pick: the leaf substitution of the streamed gradient (identity otherwise).
        :param contraction: the contraction matrix ``(D, D)``.
        :param n_observables: length of the returned vector.
        :return: complex ``(n_observables,)`` contribution.
        :rtype: torch.Tensor
        """
        plan = self._merged_plan(supports, lengths)
        if plan is None:  # pragma: no cover -- a merged group is only formed where the plan exists
            raise RuntimeError("a merged block needs the master plan its group was formed on")
        modes, positions = plan
        bra_coefficients = torch.stack([pick(item) for item in lists[0][start:stop]])
        bras = torch.stack([pick(item) for item in lists[1][start:stop]])
        ket_coefficients = torch.stack([pick(item) for item in lists[2][start:stop]])
        kets = torch.stack([pick(item) for item in lists[3][start:stop]])
        device = bras.device
        bra_lengths, ket_lengths = lists[4][start:stop], lists[5][start:stop]
        master = PaddedLeadMaster(
            bras[:, :, : max(bra_lengths)],
            kets[:, :, : max(ket_lengths)],
            torch.tensor(bra_lengths, dtype=torch.long, device=device),
            torch.tensor(ket_lengths, dtype=torch.long, device=device),
            contraction,
            modes,
        )
        pair_weights = torch.conj(bra_coefficients)[:, :, None] * ket_coefficients[:, None, :]
        return self._master_terms_sum(
            master.matrix,
            pair_weights,
            master.lead_length,
            int(modes.shape[0]),
            0,
            supports,
            lengths,
            positions,
            pick,
            n_observables,
            scale=master.scale,
            odd_sign=master.odd_sign,
        )

    def _master_terms_sum(
        self,
        master: torch.Tensor,
        pair_weights: torch.Tensor,
        bra_length: int,
        n_modes: int,
        ket_length: int,
        supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        lengths: Dict[int, int],
        positions: Dict[int, torch.Tensor],
        pick: Callable[[torch.Tensor], torch.Tensor],
        n_observables: int,
        scale: Optional[torch.Tensor] = None,
        odd_sign: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The weighted sum of every term's sandwich Pfaffian, given the masters of a block.

        :param master: the antisymmetric masters ``(J, Nb, Nk, L, L)``.
        :param pair_weights: the ``(J, Nb, Nk)`` weights ``conj(c_bra) c_ket`` of the string pairs.
        :param bra_length: positions before ``E`` in the master.
        :param n_modes: observable modes ``|E|``.
        :param ket_length: positions after ``E`` in the master.
        :param supports: the output of :meth:`_termwise_supports`.
        :param lengths: observable support size -> sandwich length, for this block.
        :param positions: per support size, the ``(n_terms, size)`` positions of each term's modes in ``E``.
        :param pick: the leaf substitution of the streamed gradient (identity otherwise).
        :param n_observables: length of the returned vector.
        :param scale: the ``(J, Nb, Nk)`` largest entry magnitude of each master, when the caller knows it better than
            the master itself shows (pad blocks excluded); ``None`` reads it off the master.
        :param odd_sign: a ``(J,)`` sign applied to the terms of odd support size (the master of a merged block orders
            its factors ``[bra | ket | E]``); ``None`` for none.
        :return: complex ``(n_observables,)`` contribution.
        :rtype: torch.Tensor
        """
        grid = tuple(master.shape[:3])
        device = master.device
        odd_weights = (
            pair_weights if odd_sign is None else pair_weights * odd_sign[:, None, None].to(pair_weights.dtype)
        )
        bra_index = torch.arange(bra_length, device=device)
        ket_index = bra_length + n_modes + torch.arange(ket_length, device=device)
        totals = torch.zeros((n_observables,), dtype=self._complex_dtype, device=device)
        term_indices, term_owners, term_weights, term_odd = [], [], [], []
        for n_observable in lengths:
            owner_tensor, weight_tensor, _ = supports[n_observable]
            owner_tensor, weight_tensor = pick(owner_tensor), pick(weight_tensor)
            n_terms = int(owner_tensor.shape[0])
            if bra_length + n_observable + ket_length == 0:
                totals = totals.index_add(0, owner_tensor, weight_tensor * pair_weights.sum())
                continue
            if n_observable == 0:
                term_positions = torch.zeros((n_terms, 0), dtype=torch.long, device=device)
            else:
                term_positions = positions[n_observable].to(device)
            term_indices.append(
                torch.cat(
                    [
                        bra_index.expand(n_terms, bra_length),
                        bra_length + term_positions,
                        ket_index.expand(n_terms, ket_length),
                    ],
                    dim=-1,
                )
            )
            term_owners.append(owner_tensor)
            term_weights.append(weight_tensor)
            term_odd.append(torch.full((n_terms,), bool(n_observable % 2), dtype=torch.bool, device=device))
        if not term_indices:
            return totals
        if self.LEAD_ELIMINATION and bra_length + ket_length > 0:
            pfaffian_groups = self._lead_eliminated_pfaffians(
                master, bra_length, n_modes, ket_length, lengths, positions, supports, scale=scale
            )
            for n_observable, pfaffians in pfaffian_groups:
                owner_tensor, weight_tensor, _ = supports[n_observable]
                weights = odd_weights if n_observable % 2 else pair_weights
                contributions = (pfaffians * weights[..., None]).sum(dim=(0, 1, 2)) * pick(weight_tensor)
                totals = totals.index_add(0, pick(owner_tensor), contributions)
            return totals
        if self.PAD_PFAFFIANS and len(term_indices) > 1:
            longest = max(int(index.shape[-1]) for index in term_indices)
            size = int(master.shape[-1])
            pad = torch.zeros((longest, longest), dtype=master.dtype, device=device)
            pad[torch.arange(0, longest, 2), torch.arange(1, longest, 2)] = 1.0
            pad = pad - pad.transpose(-1, -2)
            extended = torch.cat(
                [
                    torch.cat([master, master.new_zeros(*grid, size, longest)], dim=-1),
                    torch.cat([master.new_zeros(*grid, longest, size), pad.expand(*grid, longest, longest)], dim=-1),
                ],
                dim=-2,
            )
            padding = size + torch.arange(longest, device=device)
            term_indices = [
                torch.cat([index, padding[: longest - int(index.shape[-1])].expand(index.shape[0], -1)], dim=-1)
                for index in term_indices
            ]
            groups = [
                (
                    extended,
                    torch.cat(term_indices),
                    torch.cat(term_owners),
                    torch.cat(term_weights),
                    torch.cat(term_odd),
                )
            ]
        else:
            groups = list(zip([master] * len(term_indices), term_indices, term_owners, term_weights, term_odd))
        for matrix, index, owners, weights, odd in groups:
            submatrices = matrix[..., index[:, :, None], index[:, None, :]]
            pfaffians = signed_pfaffian_complex(submatrices)
            row_weights = torch.where(odd, odd_weights[..., None], pair_weights[..., None])
            contributions = (pfaffians * row_weights).sum(dim=(0, 1, 2)) * weights
            totals = totals.index_add(0, owners, contributions)
        return totals

    def _lead_eliminated_pfaffians(
        self,
        master: torch.Tensor,
        bra_length: int,
        n_modes: int,
        ket_length: int,
        lengths: Dict[int, int],
        positions: Dict[int, torch.Tensor],
        supports: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        scale: Optional[torch.Tensor] = None,
    ) -> List[Tuple[int, torch.Tensor]]:
        """Every term's sandwich Pfaffian with the shared bra+ket block eliminated once per string pair.

        :param master: the antisymmetric master ``(J, Nb, Nk, L, L)`` over ``[bra | E | ket]``.
        :param bra_length: bra factors per string.
        :param n_modes: observable modes ``|E|``.
        :param ket_length: ket factors per string.
        :param lengths: observable support size -> sandwich length, for this signature.
        :param positions: per support size, the ``(n_terms, size)`` positions of each term's modes in ``E``.
        :param supports: the output of :meth:`_termwise_supports` (term counts of the zero-size group).
        :param scale: the ``(J, Nb, Nk)`` largest entry magnitude of each master, when it must not be read off the
            master (a merged block's pad blocks are not part of the sandwich); ``None`` reads it off the master.
        :return: per support size, the ``(J, Nb, Nk, n_terms)`` Pfaffians.
        :rtype: List[Tuple[int, torch.Tensor]]
        """
        device = master.device
        grid = tuple(master.shape[:-2])
        lead_index = torch.cat(
            [torch.arange(bra_length, device=device), bra_length + n_modes + torch.arange(ket_length, device=device)]
        )
        mode_index = bra_length + torch.arange(n_modes, device=device)
        m = int(lead_index.shape[0])
        flat = master.reshape(-1, *master.shape[-2:])
        pairs = int(flat.shape[0])
        lead = flat[:, lead_index[:, None], lead_index[None, :]]
        scale = flat.detach().abs().reshape(pairs, -1).amax(dim=-1) if scale is None else scale.reshape(pairs)
        order, deferred, x_pfaffian = self._lead_pivot_order(lead.detach(), scale)
        eliminated = m - deferred
        rho, delta = order[:, :eliminated], order[:, eliminated:]
        inversions = (order[:, :, None] > order[:, None, :]).triu(diagonal=1).sum(dim=(-1, -2))
        sign = 1.0 - 2.0 * (inversions % 2).to(flat.real.dtype)
        rho_global = lead_index[rho]
        rest_global = torch.cat([lead_index[delta], mode_index.expand(pairs, n_modes)], dim=-1)
        arange = torch.arange(pairs, device=device)[:, None, None]
        if eliminated > 0 and self.PERMUTED_BLOCKS and int(flat.shape[-1]) == m + n_modes:
            x_block, y_block, z_block = PermutedBlocks.apply(
                flat, torch.cat([rho_global, rest_global], dim=-1), eliminated
            )
        else:
            z_block = flat[arange, rest_global[:, :, None], rest_global[:, None, :]]
            if eliminated > 0:
                x_block = flat[arange, rho_global[:, :, None], rho_global[:, None, :]]
                y_block = flat[arange, rho_global[:, :, None], rest_global[:, None, :]]
        if eliminated > 0:
            reduced = z_block + y_block.transpose(-1, -2) @ torch.linalg.solve(x_block, y_block)
            reduced = 0.5 * (reduced - reduced.transpose(-1, -2))
            prefactor = sign * KnownValuePfaffian.apply(x_block, x_pfaffian)
        else:
            reduced, prefactor = z_block, sign.to(flat.dtype)
        groups: List[Tuple[int, torch.Tensor]] = []
        deferred_index = torch.arange(deferred, device=device)
        for n_observable in lengths:
            if bra_length + n_observable + ket_length == 0:
                continue
            if n_observable == 0:
                term_positions = torch.zeros((int(supports[0][0].shape[0]), 0), dtype=torch.long, device=device)
            else:
                term_positions = positions[n_observable].to(device)
            n_terms = int(term_positions.shape[0])
            index = torch.cat([deferred_index.expand(n_terms, deferred), deferred + term_positions], dim=-1)
            move_sign = -1.0 if (n_observable % 2 == 1 and ket_length % 2 == 1) else 1.0
            if int(index.shape[-1]) == 0:
                values = move_sign * prefactor[:, None].expand(pairs, n_terms)
            else:
                values = (
                    move_sign
                    * prefactor[:, None]
                    * signed_pfaffian_complex(reduced[:, index[:, :, None], index[:, None, :]])
                )
            groups.append((n_observable, values.reshape(*grid, n_terms)))
        return groups

    def _lead_pivot_order(self, lead: torch.Tensor, scale: torch.Tensor) -> Tuple[torch.Tensor, int, torch.Tensor]:
        """Greedy complete 2x2 pivoting of every pair's lead block: the elimination order and the deferral.

        :param lead: the detached ``(P, m, m)`` antisymmetric lead blocks.
        :param scale: the ``(P,)`` largest entry magnitude of each pair's whole master matrix.
        :return: ``(order, d, pfaffian)``: per pair the lead indices, eliminated pivots first (in pivot order) and the
            deferred rest after them (ascending); the block-wide number of deferred indices; and per pair the Pfaffian
            of the lead block restricted to the eliminated indices in that order, in the lead's precision (``1`` when
            nothing is eliminated).
        :rtype: Tuple[torch.Tensor, int, torch.Tensor]
        """
        pairs, m = int(lead.shape[0]), int(lead.shape[-1])
        search_dtype = self.LEAD_PIVOT_SEARCH_DTYPE
        reduced_precision = (
            search_dtype is not None
            and lead.is_complex()
            and torch.finfo(torch.empty((), dtype=search_dtype).real.dtype).eps > torch.finfo(lead.real.dtype).eps
        )
        order, deferred, pivots, floor = self._lead_pivot_search(
            lead, scale, search_dtype if reduced_precision else lead.dtype
        )
        eliminated = m - deferred
        if eliminated == 0:
            return order, deferred, torch.ones((pairs,), dtype=lead.dtype, device=lead.device)
        if not reduced_precision:
            return order, deferred, pivots.prod(dim=-1)
        clear = bool((pivots.abs().amin(dim=-1) >= float(self.LEAD_SEARCH_NOISE_MARGIN) * floor).all())
        pfaffian = self._pfaffian_in_order(lead, order[:, :eliminated], pivots) if clear else None
        if pfaffian is not None:
            return order, deferred, pfaffian
        self.n_lead_search_fallbacks_ += 1
        order, deferred, pivots, _ = self._lead_pivot_search(lead, scale, lead.dtype)
        if m - deferred == 0:
            return order, deferred, torch.ones((pairs,), dtype=lead.dtype, device=lead.device)
        return order, deferred, pivots.prod(dim=-1)

    def _lead_pivot_search(
        self, lead: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """The greedy complete-pivoting search of :meth:`_lead_pivot_order`, in ``dtype``.

        :param lead: the detached ``(P, m, m)`` antisymmetric lead blocks.
        :param scale: the ``(P,)`` largest entry magnitude of each pair's whole master matrix.
        :param dtype: the dtype the search runs in.
        :return: ``(order, d, pivots, floor)``: as :meth:`_lead_pivot_order`, with per pair its first ``(m - d) / 2``
            pivots ``(P, (m - d) / 2)`` in ``dtype`` instead of their product, and per pair ``(P,)`` the magnitude of
            the first entry the search rejected for it (``0`` for a pair never rejected).
        :rtype: Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]
        """
        if self.FUSED_LEAD_SEARCH and FusedLeadPivotSearch.supports(lead, dtype):  # pragma: no cover
            fused = self._fused_lead_pivot_search(lead, scale)
            if fused is not None:
                return fused
        pairs, m = int(lead.shape[0]), int(lead.shape[-1])
        work = lead.to(dtype, copy=True)
        device = lead.device
        alive = torch.ones((pairs, m), dtype=torch.bool, device=device)
        active = torch.ones((pairs,), dtype=torch.bool, device=device)
        real_dtype = work.real.dtype
        scale = scale.to(real_dtype).clamp_min(torch.finfo(real_dtype).tiny)
        floor = torch.zeros((pairs,), dtype=real_dtype, device=device)
        chosen: List[torch.Tensor] = []
        pivots: List[torch.Tensor] = []
        arange = torch.arange(pairs, device=device)
        arange_m = torch.arange(m, device=device)
        local = arange_m.expand(pairs, m)
        fraction = self.PIVOT_COMPACT_FRACTION
        compact_after = None if fraction is None or not 0.0 < float(fraction) < 1.0 else float(fraction)
        steps_since_compaction = 0
        for step in range(m // 2):
            width = int(work.shape[-1])
            value, flat_index = work.abs().reshape(pairs, -1).max(dim=-1)
            p_local, q_local = flat_index // width, flat_index % width
            accept = active & (value > self.LEAD_PIVOT_TOLERANCE * scale)
            floor = torch.where(active & ~accept, value, floor)
            interval = max(1, int(self.PIVOT_SYNC_INTERVAL))
            if step % interval == interval - 1 and not bool(accept.all()):
                break
            active = accept
            pivot = work[arange, p_local, q_local]
            pivot = torch.where(accept, pivot, torch.ones_like(pivot))
            pivots.append(pivot)
            inverse = torch.where(accept, 1.0 / pivot, torch.zeros_like(pivot))
            column_p, column_q = work[arange, :, p_local], work[arange, :, q_local]
            row_p, row_q = work[arange, p_local, :], work[arange, q_local, :]
            left = torch.stack([column_p, -column_q], dim=-1) * inverse[:, None, None]
            right = torch.stack([row_q, row_p], dim=-2)
            work = torch.baddbmm(work, left, right)
            work.diagonal(dim1=-2, dim2=-1).zero_()
            keep = (~accept).to(work.dtype)[:, None]
            for index in (p_local, q_local):
                work[arange, index, :] = work[arange, index, :] * keep
                work[arange, :, index] = work[arange, :, index] * keep
            p, q = local[arange, p_local], local[arange, q_local]
            hit = (arange_m[None, :] == p[:, None]) | (arange_m[None, :] == q[:, None])
            alive = alive & ~(hit & accept[:, None])
            chosen.append(
                torch.where(
                    accept[:, None], torch.stack([p, q], dim=-1), torch.full_like(torch.stack([p, q], dim=-1), -1)
                )
            )
            steps_since_compaction += 1
            if compact_after is not None and width - 2 * steps_since_compaction <= compact_after * width:
                work, local = self._compacted_lead(work, local, alive)
                steps_since_compaction = 0
        if chosen:
            sequence = torch.cat(chosen, dim=-1)
            pivot_steps = torch.stack(pivots, dim=-1)
        else:
            sequence = torch.zeros((pairs, 0), dtype=torch.long, device=device)
            pivot_steps = torch.ones((pairs, 0), dtype=work.dtype, device=device)
        return self._lead_search_result(sequence, alive, pivot_steps, floor)

    @staticmethod
    def _lead_search_result(
        sequence: torch.Tensor, alive: torch.Tensor, pivot_steps: torch.Tensor, floor: torch.Tensor
    ) -> Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """The output of :meth:`_lead_pivot_search` from what its steps recorded.

        :param sequence: the ``(P, 2 s)`` lead indices of every step's pivot, ``-1`` from where a pair stopped.
        :param alive: the ``(P, m)`` mask of the lead indices not eliminated.
        :param pivot_steps: the ``(P, s)`` pivots of every step (``1`` from where a pair stopped).
        :param floor: the ``(P,)`` magnitude of each pair's first rejected entry.
        :return: ``(order, d, pivots, floor)`` as :meth:`_lead_pivot_search` returns them.
        :rtype: Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]
        """
        pairs, m = int(alive.shape[0]), int(alive.shape[-1])
        device = alive.device
        eliminated_per_pair = (~alive).sum(dim=-1)
        eliminated = 2 * (int(eliminated_per_pair.min()) // 2) if pairs else 0
        deferred = m - eliminated
        first = sequence[:, :eliminated]
        in_first = torch.zeros((pairs, m), dtype=torch.bool, device=device)
        if eliminated:
            in_first[torch.arange(pairs, device=device)[:, None], first] = True
        rest = torch.arange(m, device=device).expand(pairs, m)[~in_first].reshape(pairs, m - eliminated)
        kept = pivot_steps[:, : eliminated // 2]
        return torch.cat([first, rest], dim=-1), deferred, kept, floor

    def _fused_lead_pivot_search(
        self, lead: torch.Tensor, scale: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]]:  # pragma: no cover
        """:meth:`_lead_pivot_search` in single precision through :class:`FusedLeadPivotSearch`.

        :param lead: the detached ``(P, m, m)`` antisymmetric complex lead blocks, on a CUDA device.
        :param scale: the ``(P,)`` largest entry magnitude of each pair's whole master matrix.
        :return: as :meth:`_lead_pivot_search`, or ``None`` when the fused search is off or failed.
        :rtype: Optional[Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]]
        """
        if MonomialStringEngine._fused_lead_search_failed:
            return None
        search = FusedLeadPivotSearch(
            self.LEAD_PIVOT_TOLERANCE, self.PIVOT_SYNC_INTERVAL, self.PIVOT_COMPACT_FRACTION, self._compacted_lead
        )
        try:
            sequence, alive, pivot_steps, floor = search.search(lead, scale)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as error:  # noqa: BLE001 - any failure of the fused kernels falls back to the same search
            MonomialStringEngine._fused_lead_search_failed = True
            warnings.warn(
                f"fused lead pivot search failed, running the PyTorch search from now on: {error!r}", RuntimeWarning
            )
            return None
        return self._lead_search_result(sequence, alive, pivot_steps, floor)

    def _pfaffian_in_order(
        self, lead: torch.Tensor, eliminated_order: torch.Tensor, pivots: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """``Pf(A[rho, rho])`` in the lead's precision, ``rho`` in the given order, from a reduced-precision search.

        :param lead: the detached ``(P, m, m)`` antisymmetric lead blocks.
        :param eliminated_order: the ``(P, m - d)`` eliminated lead indices, in pivot order.
        :param pivots: the ``(P, (m - d) / 2)`` pivots of the search.
        :return: the ``(P,)`` Pfaffians, or ``None`` when the search must be redone.
        :rtype: Optional[torch.Tensor]
        """
        rows = torch.arange(int(lead.shape[0]), device=lead.device)[:, None, None]
        block = lead[rows, eliminated_order[:, :, None], eliminated_order[:, None, :]]
        determinant_phase, log_determinant = torch.linalg.slogdet(block)
        root = torch.exp(0.5 * log_determinant).to(lead.dtype) * torch.sqrt(determinant_phase.to(lead.dtype))
        precise = pivots.to(lead.dtype)
        magnitude = precise.abs()
        log_estimate = torch.log(magnitude).sum(dim=-1)
        phase_estimate = (precise / torch.where(magnitude > 0, magnitude, 1.0)).prod(dim=-1)
        alignment = (torch.sqrt(determinant_phase.to(lead.dtype)) * phase_estimate.conj()).real
        root = torch.where(alignment < 0, -root, root)
        tolerance = float(self.LEAD_SEARCH_LOG_TOLERANCE)
        agrees = ((0.5 * log_determinant - log_estimate).abs() <= tolerance) & (alignment.abs() >= math.cos(tolerance))
        return root if bool(agrees.all()) else None

    @staticmethod
    def _compacted_lead(
        work: torch.Tensor, local: torch.Tensor, alive: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The pivoting's working blocks restricted to their alive indices, padded to the widest pair.

        :param work: the ``(P, w, w)`` working blocks over the lead indices ``local``.
        :param local: the ``(P, w)`` lead indices of the rows and columns of ``work``: per pair its alive ones
            ascending, then any padding.
        :param alive: the ``(P, m)`` mask of the lead indices not eliminated yet.
        :return: ``(work, local)`` at the new width ``w' <= w`` (one host synchronization).
        :rtype: Tuple[torch.Tensor, torch.Tensor]
        """
        pairs, width = int(work.shape[0]), int(work.shape[-1])
        alive_local = torch.gather(alive, 1, local)
        new_width = int(alive_local.sum(dim=-1).max()) if pairs else 0
        if new_width >= width:
            return work, local
        position = torch.arange(width, device=work.device)
        selected = torch.argsort(torch.where(alive_local, position, width + position), dim=-1)[:, :new_width]
        rows = torch.arange(pairs, device=work.device)[:, None, None]
        return work[rows, selected[:, :, None], selected[:, None, :]], torch.gather(local, 1, selected)

    def _streamed_masked_sum(
        self,
        weighted_jobs: List[Tuple[float, List]],
        owned_observables: List[Tuple[int, complex, torch.Tensor]],
        contraction: torch.Tensor,
        n_observables: int = 1,
    ) -> torch.Tensor:
        """The real masked-pair sum of one observable (or a few), with its gradient streamed block by block.

        :param weighted_jobs: ``(factor, jobs)`` pairs, e.g. ``(2, upper-triangle jobs)`` and ``(1, diagonal)``.
        :param owned_observables: the monomials of the observables, each tagged with its owner index.
        :param contraction: the contraction matrix.
        :param n_observables: the number of owners; above one, every block yields one value per observable and the
            streamed sum differentiates each separately.
        :return: real scalar tensor, or ``(n_observables,)`` above one.
        :rtype: torch.Tensor
        """
        supports = self._termwise_supports(owned_observables)
        plan = [(factor, entry) for factor, jobs in weighted_jobs for entry in self._termwise_blocks(jobs, supports)]
        inputs: List[torch.Tensor] = []
        index: Dict[int, int] = {}

        def register(tensor: object) -> None:
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad and id(tensor) not in index:
                index[id(tensor)] = len(inputs)
                inputs.append(tensor)

        register(contraction)
        for _, (lists, start, stop, _) in plan:
            for entries in lists:
                for item in entries[start:stop]:
                    register(item)
        for _, weights, observables in supports.values():
            register(weights)
            register(observables)

        moved: Dict[Tuple[str, int], torch.Tensor] = {}

        def block_value(block: int, leaves: List[torch.Tensor]) -> torch.Tensor:
            device = BlockPlacement.current_device()

            def substitute(tensor: torch.Tensor) -> torch.Tensor:
                position = index.get(id(tensor)) if isinstance(tensor, torch.Tensor) else None
                if position is not None:
                    return leaves[position]
                if device is None or not isinstance(tensor, torch.Tensor) or tensor.device == device:
                    return tensor
                key = (str(device), id(tensor))
                if key not in moved:
                    moved[key] = tensor.to(device)
                return moved[key]

            factor, (lists, start, stop, lengths) = plan[block]
            contribution = self._termwise_block_contribution(
                lists, start, stop, lengths, supports, contraction, n_observables, substitute=substitute
            )
            return factor * qml.math.real(contribution).reshape(() if n_observables == 1 else (n_observables,))

        placement = BlockPlacement.from_environment(self._device)
        costs = [self._block_cost(entry) for _, entry in plan] if placement is not None else None
        return StreamedScalarSum.evaluate(
            block_value,
            len(plan),
            inputs,
            placement=placement,
            costs=costs,
            shape=() if n_observables == 1 else (n_observables,),
        )

    def _termwise_block_sum(
        self,
        bra_coefficients: torch.Tensor,
        bras: torch.Tensor,
        ket_coefficients: torch.Tensor,
        kets: torch.Tensor,
        owners: torch.Tensor,
        weights: torch.Tensor,
        observables: torch.Tensor,
        contraction: torch.Tensor,
        n_observables: int,
    ) -> torch.Tensor:
        """One broadcast block of sandwiches, reduced to its per-observable contributions.

        :param bra_coefficients: ``(n_jobs, n_bras)`` bra string coefficients.
        :param bras: ``(n_jobs, n_bras, *batch, bra_length, D)`` bra factors.
        :param ket_coefficients: ``(n_jobs, n_kets)`` ket string coefficients.
        :param kets: ``(n_jobs, n_kets, *batch, ket_length, D)`` ket factors.
        :param owners: ``(n_terms,)`` observable index of each monomial.
        :param weights: ``(n_terms,)`` monomial weights.
        :param observables: ``(n_terms, *batch, n_observable, D)`` observable factors.
        :param contraction: the contraction matrix.
        :param n_observables: length of the returned vector.
        :return: complex ``(n_observables, ...)`` contributions of this block.
        :rtype: torch.Tensor
        """
        batch_shape = self._batch_shape()
        n_jobs, n_bras = bras.shape[0], bras.shape[1]
        n_kets, n_terms = kets.shape[1], observables.shape[0]
        grid = (n_jobs, n_bras, n_kets, n_terms)
        stacked = torch.cat(
            [
                bras[:, :, None, None].expand(*grid, *batch_shape, bras.shape[-2], self.dim),
                observables[None, None, None, :].expand(*grid, *batch_shape, observables.shape[-2], self.dim),
                kets[:, None, :, None].expand(*grid, *batch_shape, kets.shape[-2], self.dim),
            ],
            dim=-2,
        ).reshape(n_jobs * n_bras * n_kets * n_terms, *batch_shape, -1, self.dim)
        row_weights = (
            weights[None, None, None, :]
            * torch.conj(bra_coefficients)[:, :, None, None]
            * ket_coefficients[:, None, :, None]
        ).reshape(-1)
        row_owners = owners[None, None, None, :].expand(*grid).reshape(-1)
        pfaffians = self._stacked_wick_pfaffians(stacked, contraction)
        contributions = row_weights.reshape(-1, *([1] * len(batch_shape))) * pfaffians
        block = torch.zeros((n_observables, *batch_shape), dtype=self._complex_dtype, device=contributions.device)
        return block.index_add(0, row_owners, contributions)

    def hamiltonian_expval(self, observable: object, wires: List) -> TensorLike:
        """The full-engine expectation; refuses to run on a monomial event list.

        :param observable: a Pauli-decomposable observable.
        :param wires: device wire labels in qubit order.
        :return: the expectation value.
        :rtype: TensorLike
        :raises NotImplementedError: when a monomial event is present.
        """
        self._refuse_full_expansion("the full-engine expectation")
        return super().hamiltonian_expval(observable, wires)

    def _amplitude_sum(self, prefix_vectors: List[torch.Tensor], contraction: torch.Tensor) -> torch.Tensor:
        """Amplitude of the state, summed over the surviving branches rather than the event tree.

        :param prefix_vectors: factors placed left of every string (the bit-flip monomial).
        :param contraction: the contraction matrix.
        :return: the complex amplitude.
        :rtype: torch.Tensor
        """
        if not self.has_monomial_event:
            return super()._amplitude_sum(prefix_vectors, contraction)
        if self.branch_histories is None:
            raise NotImplementedError(
                "the monomial engine needs the surviving branch histories to sum amplitudes; the device "
                "publishes them on every string_engine access."
            )
        saved_groups = self._ket_groups
        total = None
        try:
            for history in self.branch_histories:
                self._ket_groups = self._get_history_groups(history)[1]
                part = super()._amplitude_sum(prefix_vectors, contraction)
                total = part if total is None else total + part
        finally:
            self._ket_groups = saved_groups
        return total

    def _refuse_full_expansion(self, consumer: str) -> None:
        """Raise when ``consumer`` would need the unmaterialized full-state expansion.

        :param consumer: the name of the code path, for the message.
        :return: None
        :raises NotImplementedError: when a monomial event is present.
        """
        if self.has_monomial_event:
            raise NotImplementedError(
                f"{consumer} enumerates 2^(monomial events) strings, which the monomial engine does not "
                "materialize. Route through the branch-pair path (hybrid per-pair evaluation)."
            )

    def _build_string_groups(
        self,
        strings: List[Tuple[complex, List[torch.Tensor]]],
    ) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
        """Per-length string groups, preserving torch coefficient gradients.

        :param strings: the ``(coefficient, vectors)`` strings to group.
        :return: the ``(bra_groups, ket_groups)`` pair.
        :rtype: Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[int, Tuple[torch.Tensor, torch.Tensor]]]
        """
        if any(isinstance(coefficient, torch.Tensor) for coefficient, _ in strings):
            by_length: Dict[int, List[Tuple[object, List[torch.Tensor]]]] = {}
            for coefficient, vectors in strings:
                by_length.setdefault(len(vectors), []).append((coefficient, vectors))
            bra_groups: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            ket_groups: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for length, group in by_length.items():
                coefficients = torch.stack(
                    [
                        (
                            coefficient.to(self._complex_dtype)
                            if isinstance(coefficient, torch.Tensor)
                            else torch.as_tensor(coefficient, dtype=self._complex_dtype, device=self._device)
                        )
                        for coefficient, _ in group
                    ]
                )
                kets = torch.stack([self._vectors_to_tensor(vectors) for _, vectors in group])
                bras = torch.stack(
                    [
                        self._vectors_to_tensor([torch.conj(vector) for vector in reversed(vectors)])
                        for _, vectors in group
                    ]
                )
                ket_groups[length] = (coefficients, kets)
                bra_groups[length] = (coefficients, bras)
            return bra_groups, ket_groups
        return super()._build_string_groups(strings)

    @property
    def branch_histories(self) -> Optional[List[Tuple[int, ...]]]:
        """The surviving branches' type-0/type-1 choices, set by the device on every access.

        :return: the histories, or ``None`` when the device has not published them.
        :rtype: Optional[List[Tuple[int, ...]]]
        """
        return getattr(self, "_branch_histories", None)

    @branch_histories.setter
    def branch_histories(self, histories: List[Tuple[int, ...]]) -> None:
        self._branch_histories = list(histories)

    @property
    def has_monomial_event(self) -> bool:
        """Whether the event list holds at least one monomial rotation.

        :return: ``True`` when a monomial event is present.
        :rtype: bool
        """
        return getattr(self, "_has_monomial_event", False)
