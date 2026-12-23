from typing import Optional

import numpy as np
import pennylane as qml
import torch
from matchcake.typing import TensorLike

from majorana_optimization.matchcake_patch.complex_pfaffian import signed_pfaffian_complex
from majorana_optimization.matchcake_patch.pair_ratio import pair_chunk_size

LIVE_OVERLAP_TENSORS = 3


def pair_overlap_matrix(
    branch_covariances: TensorLike, dim: Optional[int] = None, chunk_size: Optional[int] = None
) -> np.ndarray:
    """The pairwise squared branch overlaps ``|Pf(M_a + M_b)| 2^{-D/2}``, chunked and Hermitian-halved.

    :param branch_covariances: real branch covariances of shape ``(chi, ..., D, D)``.
    :param dim: the covariance dimension ``D``; read off ``branch_covariances`` when omitted.
    :param chunk_size: pairs per block.
    :return: the ``(chi, chi)`` squared-overlap matrix, as NumPy to match the attribute it feeds.
    :rtype: numpy.ndarray
    :raises ValueError: if ``chunk_size`` is not positive.
    """
    covariances = branch_covariances
    if not isinstance(covariances, torch.Tensor):
        covariances = torch.as_tensor(qml.math.toarray(covariances))
    chi = int(covariances.shape[0])
    dimension = int(covariances.shape[-1]) if dim is None else int(dim)
    step = int(chunk_size) if chunk_size is not None else pair_chunk_size(dimension, live_tensors=LIVE_OVERLAP_TENSORS)
    if step <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    rows, cols = torch.triu_indices(chi, chi, offset=0, device=covariances.device)
    out = torch.empty(chi, chi, dtype=torch.float64, device=covariances.device)
    scale = 2.0 ** (-dimension / 2)
    for start in range(0, int(rows.shape[0]), step):
        block_rows, block_cols = rows[start : start + step], cols[start : start + step]
        summed = covariances[block_rows] + covariances[block_cols]
        raw_pfaffians = signed_pfaffian_complex(summed)
        pfaffians = (
            raw_pfaffians.detach()
            if isinstance(raw_pfaffians, torch.Tensor)
            else torch.as_tensor(qml.math.toarray(raw_pfaffians))
        )
        values = torch.abs(pfaffians) * scale
        values = values.reshape(int(block_rows.shape[0]), -1).amin(dim=-1).to(torch.float64)
        out[block_rows, block_cols] = values
        out[block_cols, block_rows] = values
        del summed, pfaffians, values
    return out.cpu().numpy()
