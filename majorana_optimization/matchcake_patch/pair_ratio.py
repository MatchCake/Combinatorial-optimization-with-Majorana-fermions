from typing import List, Optional

import numpy as np
import pennylane as qml
import torch
from matchcake.devices.swap_injection.majorana_term_groups import MajoranaTermGroups
from matchcake.typing import TensorLike
from matchcake.utils.torch_utils import infer_complex_dtype

from .complex_pfaffian import signed_pfaffian_complex
from .robust_transition_cov import RobustTransitionCovariance

PAIR_CHUNK_TARGET_BYTES = 2 * 1024**3
LIVE_PAIR_TENSORS = 10


def pair_chunk_size(
    dim: int, target_bytes: int = PAIR_CHUNK_TARGET_BYTES, live_tensors: int = LIVE_PAIR_TENSORS
) -> int:
    """How many branch pairs may share one ``(pairs, D, D)`` grid under a memory target.

    :param dim: The covariance dimension ``D = 2N + 2``.
    :param target_bytes: The peak the grid and its transients may occupy.
    :param live_tensors: Simultaneously live ``(pairs, D, D)`` complex128 grids in the pipeline.
    :return: The chunk size, at least 1.
    :rtype: int
    """
    return max(1, int(target_bytes // (max(1, live_tensors) * max(1, dim) * max(1, dim) * 16)))


def pair_ratio_matrix(
    branch_covariances: TensorLike,
    observable: "qml.operation.Operator",
    wires: List,
    marker: Optional[int] = None,
    chunk_size: Optional[int] = None,
    pair_mask: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """The pairwise matrix-element ratio ``f_{ab} = <psi_a| O |psi_b> / <psi_a | psi_b>`` over all branch pairs.

    :param branch_covariances: real branch covariance tensor of shape ``(chi, ..., D, D)``.
    :param observable: a Pauli-decomposable observable (single Pauli word or a Pauli sum).
    :param wires: device wire labels in qubit order.
    :param marker: parity-marker index ``D - 1`` on the lifted path, or ``None`` on the basis path.
    :param chunk_size: how many pairs to evaluate per transition-covariance grid.
    :param pair_mask: boolean ``(chi, chi)``; masked pairs are dropped before chunking and their entries left at zero.
    :return: the complex ratio grid of shape ``(chi, chi, ...)``.
    :rtype: torch.Tensor
    """
    complex_dtype = infer_complex_dtype(branch_covariances[0])
    device = (
        branch_covariances.device
        if isinstance(branch_covariances, torch.Tensor)
        else torch.as_tensor(qml.math.toarray(branch_covariances[0])).device
    )

    covariances = branch_covariances if isinstance(branch_covariances, torch.Tensor) else to_stacked(branch_covariances)
    chi = int(qml.math.shape(covariances)[0])
    pair_a, pair_b = torch.triu_indices(chi, chi, offset=0, device=device)
    if pair_mask is not None:
        keep = ~torch.as_tensor(np.asarray(pair_mask, dtype=bool), device=device)[pair_a, pair_b]
        pair_a, pair_b = pair_a[keep], pair_b[keep]
    term_groups = MajoranaTermGroups.from_observable(observable, list(wires), marker)
    n_pairs = int(pair_a.shape[0])
    dim = int(qml.math.shape(covariances)[-1])
    step = int(chunk_size) if chunk_size is not None else pair_chunk_size(dim)
    if step <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    group_supports = [index_tensor.to(device) for _, index_tensor, _ in term_groups.groups]
    if group_supports:
        union = torch.unique(torch.cat([support.reshape(-1) for support in group_supports]))
        position = torch.full((dim,), -1, dtype=torch.long, device=device)
        position[union] = torch.arange(int(union.shape[0]), device=device)
    chunks: List[torch.Tensor] = []
    for start in range(0, n_pairs, step):
        rows_a, rows_b = pair_a[start : start + step], pair_b[start : start + step]
        batch_shape = tuple(qml.math.shape(covariances))[1:-2]
        block = torch.zeros((rows_a.shape[0], *batch_shape), dtype=complex_dtype, device=device)
        if term_groups.identity_weight != 0:
            block = block + term_groups.identity_weight
        if not group_supports:
            chunks.append(block)
            continue
        gammas = _transition_cov_support_block(covariances[rows_a], covariances[rows_b], union, marker)
        gammas = gammas.to(complex_dtype)
        for (size, _, weight_values), index_tensor in zip(term_groups.groups, group_supports):
            weight_tensor = weight_values.to(dtype=complex_dtype, device=device)
            local = position[index_tensor]
            rows = local[:, :, None].expand(-1, size, size)
            cols = local[:, None, :].expand(-1, size, size)
            submatrices = gammas[..., rows, cols]
            pfaffians = signed_pfaffian_complex(submatrices)
            block = block + (pfaffians * weight_tensor).sum(-1)
        chunks.append(block)
        del gammas
    if not chunks:
        batch_shape = tuple(qml.math.shape(covariances))[1:-2]
        return torch.zeros((chi, chi, *batch_shape), dtype=complex_dtype, device=device)
    flat = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]

    total = torch.zeros((chi, chi, *flat.shape[1:]), dtype=complex_dtype, device=device)
    total[pair_b, pair_a] = flat.conj()
    total[pair_a, pair_b] = flat
    return total


def _transition_cov_support_block(
    cov_a: torch.Tensor, cov_b: torch.Tensor, support: torch.Tensor, marker: Optional[int]
) -> torch.Tensor:
    """The ``support x support`` transition-covariance block of every pair, with a per-pair safety net.

    :param cov_a: real covariances of the bra branches, ``(pairs, ..., D, D)``.
    :param cov_b: real covariances of the ket branches, ``(pairs, ..., D, D)``.
    :param support: ascending Majorana indices of the block.
    :param marker: parity-marker index on the lifted path, or ``None``.
    :return: complex ``(pairs, ..., |S|, |S|)`` blocks.
    :rtype: torch.Tensor
    """
    block, failed = RobustTransitionCovariance.transition_cov_block(cov_a, cov_b, support, marker=marker)
    failed_pairs = failed.reshape(failed.shape[0], -1).any(dim=-1).nonzero().flatten()
    if failed_pairs.numel() == 0:
        return block
    full = RobustTransitionCovariance.transition_cov(cov_a[failed_pairs], cov_b[failed_pairs], marker=marker)
    replacement = torch.as_tensor(full).index_select(-2, support).index_select(-1, support).to(block.dtype)
    return block.index_copy(0, failed_pairs, replacement)


def to_stacked(branch_covariances: TensorLike) -> torch.Tensor:
    """Stack a non-tensor covariance sequence into one tensor (the rare non-torch input path).

    :param branch_covariances: sequence of ``(..., D, D)`` covariance arrays.
    :return: the stacked ``(chi, ..., D, D)`` tensor.
    :rtype: torch.Tensor
    """
    return torch.stack([torch.as_tensor(qml.math.toarray(cov)) for cov in branch_covariances], dim=0)
