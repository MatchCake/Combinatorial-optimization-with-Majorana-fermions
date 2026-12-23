import numpy as np
import pennylane as qml
import torch
from matchcake.typing import TensorLike


def gram_pair_overlap_matrix(weights: TensorLike, needs_string: np.ndarray) -> np.ndarray:
    """The pairwise squared branch overlaps read off the weight matrix, with no Pfaffian at all.

    :param weights: the Hermitian branch weight matrix of shape ``(chi, chi, ...)``.
    :param needs_string: boolean ``(chi, chi)`` taint mask of the pairs whose weight is not a Gram entry.
    :return: the ``(chi, chi)`` squared-overlap matrix, reduced over the batch axes by their minimum.
    :rtype: numpy.ndarray
    """
    matrix = weights if isinstance(weights, torch.Tensor) else torch.as_tensor(qml.math.toarray(weights))
    magnitude = torch.abs(matrix.detach()).to(torch.float64)
    chi = int(magnitude.shape[0])
    magnitude = magnitude.reshape(chi, chi, -1)
    diagonal = magnitude[torch.arange(chi), torch.arange(chi)]
    root = torch.sqrt(diagonal)
    denominator = root[:, None, :] * root[None, :, :]
    tiny = torch.finfo(torch.float64).tiny
    ratio = torch.where(denominator > tiny, magnitude / denominator.clamp_min(tiny), torch.zeros_like(magnitude))
    overlap = (ratio**2).amin(dim=-1).clamp(max=1.0).cpu().numpy()
    overlap[np.asarray(needs_string, dtype=bool)] = 0.0
    return overlap
