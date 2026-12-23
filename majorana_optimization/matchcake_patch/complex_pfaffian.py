from typing import Optional

import torch
import torch_pfaffian
from matchcake.typing import TensorLike
from matchcake.utils.torch_utils import infer_complex_dtype

from .pivoted_pfaffian_gradient import PivotedPfaffianGradient


def signed_pfaffian_complex(
    matrix: TensorLike, dtype: Optional[torch.dtype] = None, chunk_size: Optional[int] = None, **kwargs
) -> torch.Tensor:
    """The signed complex Pfaffian of :func:`matchcake.utils._pfaffian.signed_pfaffian_complex`, cast by dtype only.

    :param matrix: complex antisymmetric matrices ``(..., 2k, 2k)``.
    :param dtype: the complex working dtype; ``None`` infers it from ``matrix``.
    :param chunk_size: at most this many matrices per call along the flattened batch, as in MatchCake's wrapper
        (``None``: one call).
    :param kwargs: forwarded to ``torch_pfaffian.pfaffian``.
    :return: the complex signed Pfaffians ``(...,)``.
    :rtype: torch.Tensor
    """
    if dtype is None:
        dtype = infer_complex_dtype(matrix)
    matrix_t = matrix.to(dtype) if isinstance(matrix, torch.Tensor) else torch.as_tensor(matrix, dtype=dtype)
    pivoted = (
        not kwargs
        and matrix_t.requires_grad
        and torch.is_grad_enabled()
        and matrix_t.device.type in PivotedPfaffianGradient.DEVICE_TYPES
        and matrix_t.shape[-1] > 0
    )

    def kernel(part: torch.Tensor) -> torch.Tensor:
        return PivotedPfaffianGradient.apply(part) if pivoted else torch_pfaffian.pfaffian(part, sign=True, **kwargs)

    batch_shape = matrix_t.shape[:-2]
    if chunk_size is not None and len(batch_shape) > 0 and batch_shape.numel() > chunk_size:
        flat = matrix_t.reshape(-1, matrix_t.shape[-2], matrix_t.shape[-1])
        pieces = [kernel(flat[start : start + chunk_size]) for start in range(0, flat.shape[0], chunk_size)]
        result = torch.cat(pieces, dim=0).reshape(batch_shape)
    else:
        result = kernel(matrix_t)
    return result if result.dtype == dtype else result.to(dtype)
