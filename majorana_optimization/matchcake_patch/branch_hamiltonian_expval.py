from typing import List, Optional

import numpy as np
import pennylane as qml
import torch
from matchcake.typing import TensorLike
from matchcake.utils.torch_utils import infer_complex_dtype

from .pair_ratio import pair_ratio_matrix


def branch_hamiltonian_expval(
    branch_covariances: TensorLike,
    weights: TensorLike,
    observable: "qml.operation.Operator",
    wires: List,
    marker: Optional[int] = None,
    pair_mask: Optional[np.ndarray] = None,
    chunk_size: Optional[int] = None,
) -> TensorLike:
    """``<H> = Re sum_ab W_ab f_ab`` over the healthy branch pairs, at bounded memory.

    :param branch_covariances: real branch covariances of shape ``(chi, ..., D, D)``.
    :param weights: the Hermitian branch weight matrix ``(chi, chi, ...)``.
    :param observable: a Hermitian, Pauli-decomposable observable.
    :param wires: device wire labels in qubit order.
    :param marker: parity-marker index on the lifted path, or None on the basis path.
    :param pair_mask: boolean ``(chi, chi)`` marking degenerate pairs, which are excluded from both the ratio grid and
        the contraction; their contribution comes from the string engine instead.
    :param chunk_size: pairs per block, forwarded to :func:`pair_ratio_matrix`.
    :return: the (unnormalized) expectation value; divide by the state norm as the caller does.
    :rtype: TensorLike
    """
    complex_dtype = infer_complex_dtype(branch_covariances[0])
    ratio = pair_ratio_matrix(
        branch_covariances, observable, list(wires), marker=marker, chunk_size=chunk_size, pair_mask=pair_mask
    )
    weight_tensor = weights if isinstance(weights, torch.Tensor) else torch.as_tensor(qml.math.toarray(weights))
    weight_tensor = weight_tensor.to(dtype=complex_dtype, device=ratio.device)
    if pair_mask is not None:
        keep = ~torch.as_tensor(np.asarray(pair_mask, dtype=bool), device=ratio.device)
        for _ in range(weight_tensor.ndim - keep.ndim):
            keep = keep[..., None]
        weight_tensor = weight_tensor * keep
    for _ in range(weight_tensor.ndim - ratio.ndim):
        ratio = ratio[..., None]
    return qml.math.real(qml.math.sum(weight_tensor * ratio, axis=(0, 1)))
