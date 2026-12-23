from typing import List, Optional, Sequence

import numpy as np
import pennylane as qml
import torch
from matchcake.devices.swap_injection.majorana_term_groups import MajoranaTermGroups
from matchcake.typing import TensorLike
from matchcake.utils.torch_utils import infer_complex_dtype

from .complex_pfaffian import signed_pfaffian_complex
from .pair_ratio import pair_chunk_size
from .robust_transition_cov import RobustTransitionCovariance


def branch_termwise_expvals(
    branch_covariances: TensorLike,
    weights: TensorLike,
    observables: Sequence["qml.operation.Operator"],
    wires: List,
    marker: Optional[int] = None,
    pair_mask: Optional[np.ndarray] = None,
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """``<O_k> = Re sum_ab W_ab f_ab^k`` for every observable at once, over the healthy branch pairs.

    :param branch_covariances: real branch covariances of shape ``(chi, ..., D, D)``.
    :param weights: the Hermitian branch weight matrix ``(chi, chi, ...)``.
    :param observables: the Hermitian, Pauli-decomposable observables, in order.
    :param wires: device wire labels in qubit order.
    :param marker: parity-marker index on the lifted path, or ``None`` on the basis path.
    :param pair_mask: boolean ``(chi, chi)``; masked pairs are dropped from both the Pfaffian evaluation and the
        contraction, their contribution coming from the string engine instead.
    :param chunk_size: pairs per block.
    :return: real ``(len(observables), ...)`` tensor of expectation values.
    :rtype: torch.Tensor
    :raises ValueError: if ``chunk_size`` is not positive.
    """
    observable_list = list(observables)
    complex_dtype = infer_complex_dtype(branch_covariances[0])
    covariances = (
        branch_covariances
        if isinstance(branch_covariances, torch.Tensor)
        else torch.stack([torch.as_tensor(qml.math.toarray(cov)) for cov in branch_covariances], dim=0)
    )
    device = covariances.device
    weight_tensor = weights if isinstance(weights, torch.Tensor) else torch.as_tensor(qml.math.toarray(weights))
    weight_tensor = weight_tensor.to(dtype=complex_dtype, device=device)

    chi = int(qml.math.shape(covariances)[0])
    pair_a, pair_b = torch.triu_indices(chi, chi, offset=0, device=device)
    keep_weights = weight_tensor
    if pair_mask is not None:
        mask_tensor = torch.as_tensor(np.asarray(pair_mask, dtype=bool), device=device)
        keep = ~mask_tensor
        for _ in range(weight_tensor.ndim - keep.ndim):
            keep = keep[..., None]
        keep_weights = weight_tensor * keep
        upper_kept = ~mask_tensor[pair_a, pair_b]
        pair_a, pair_b = pair_a[upper_kept], pair_b[upper_kept]

    batch_shape = tuple(weight_tensor.shape[2:])
    totals = torch.zeros((len(observable_list), *batch_shape), dtype=complex_dtype, device=device)
    if int(pair_a.shape[0]) == 0:
        return qml.math.real(totals)

    identity_weights: List[complex] = []
    grouped: dict = {}
    for owner, observable in enumerate(observable_list):
        term_groups = MajoranaTermGroups.from_observable(observable, list(wires), marker)
        identity_weights.append(term_groups.identity_weight)
        for size, index_tensor, weight_values in term_groups.groups:
            entry = grouped.setdefault(size, ([], [], []))
            entry[0].append(index_tensor)
            entry[1].append(weight_values)
            entry[2].append(torch.full((index_tensor.shape[0],), owner, dtype=torch.long, device=index_tensor.device))
    merged = [
        (
            size,
            torch.cat(index_tensors, dim=0).to(device=device),
            torch.cat(weight_values, dim=0).to(dtype=complex_dtype, device=device),
            torch.cat(owner_tensors, dim=0).to(device=device),
        )
        for size, (index_tensors, weight_values, owner_tensors) in grouped.items()
    ]
    identity_tensor = torch.as_tensor(identity_weights, dtype=complex_dtype, device=device)

    dim = int(qml.math.shape(covariances)[-1])
    step = int(chunk_size) if chunk_size is not None else pair_chunk_size(dim)
    if step <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    n_pairs = int(pair_a.shape[0])
    for start in range(0, n_pairs, step):
        rows_a, rows_b = pair_a[start : start + step], pair_b[start : start + step]
        coefficients = keep_weights[rows_a, rows_b] + torch.conj(keep_weights[rows_b, rows_a])
        diagonal = rows_a == rows_b
        coefficients = torch.where(
            diagonal.reshape(-1, *([1] * len(batch_shape))), keep_weights[rows_a, rows_b], coefficients
        )
        totals = totals + identity_tensor.reshape(-1, *([1] * len(batch_shape))) * coefficients.sum(0)
        gammas = RobustTransitionCovariance.transition_cov(covariances[rows_a], covariances[rows_b], marker=marker)
        for size, index_tensor, weight_values, owner_tensor in merged:
            rows = index_tensor[:, :, None].expand(-1, size, size)
            cols = index_tensor[:, None, :].expand(-1, size, size)
            submatrices = gammas[..., rows, cols]
            pfaffians = signed_pfaffian_complex(submatrices)
            weighted = pfaffians * weight_values
            contributions = qml.math.sum(coefficients[..., None] * weighted, axis=0)
            totals = totals.index_add(0, owner_tensor, torch.movedim(contributions, -1, 0))
        del gammas
    return qml.math.real(totals)
