import math
import os
from typing import Optional

import torch

ENVIRONMENT_VARIABLE = "MAJORANA_TORCH_DEVICE"
DRAW_CHUNK_ELEMENTS = 1 << 22
NORMAL_BLOCK_ELEMENTS = 16


def resolve_device(device: Optional[object]) -> Optional[torch.device]:
    """Normalise a device argument, treating the CPU as "no device" so CPU paths are untouched.

    :param device: a ``torch.device``, a string such as ``"cuda"``, or ``None`` to consult the ``MAJORANA_TORCH_DEVICE``
        environment variable.
    :return: the resolved device, or ``None`` when it is the CPU or unset.
    :rtype: Optional[torch.device]
    """
    if device is None:
        device = os.environ.get(ENVIRONMENT_VARIABLE) or None
    if device is None:
        return None
    resolved = torch.device(device) if not isinstance(device, torch.device) else device
    return None if resolved.type == "cpu" else resolved


def seeded_randn(
    *shape: int,
    seed: int,
    dtype: torch.dtype,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Draw ``randn`` from the seeded CPU stream, then move it -- never draw on the device.

    :param shape: the tensor shape.
    :param seed: the seed for this draw; the CPU generator is seeded with it explicitly.
    :param dtype: the dtype to draw.
    :param device: where the result should end up; ``None`` leaves it on the host.
    :return: the drawn tensor, on ``device``.
    :rtype: torch.Tensor
    """
    torch.manual_seed(seed)
    drawn = torch.randn(*shape, dtype=dtype)
    return drawn if device is None else drawn.to(device)


def seeded_randn_leading_columns(
    n_rows: int,
    n_columns: int,
    n_kept: int,
    seed: int,
    dtype: torch.dtype,
    chunk_elements: int = DRAW_CHUNK_ELEMENTS,
) -> torch.Tensor:
    """The first ``n_kept`` columns of ``seeded_randn(n_rows, n_columns)``, bit for bit, without holding the draw.

    :param n_rows: Rows of the notional full draw.
    :param n_columns: Columns of the notional full draw; the row-major stride of the stream.
    :param n_kept: How many leading columns to keep.
    :param seed: The seed for this draw; the CPU generator is seeded with it explicitly.
    :param dtype: The dtype to draw.
    :param chunk_elements: Target elements per chunk; the memory held beside the result.
    :return: The ``(n_rows, n_kept)`` leading block, contiguous, on the host.
    :rtype: torch.Tensor
    """
    torch.manual_seed(seed)
    if n_rows * n_columns <= chunk_elements:
        return torch.randn(n_rows, n_columns, dtype=dtype)[:, :n_kept].clone()
    rows_per_block = NORMAL_BLOCK_ELEMENTS // math.gcd(n_columns, NORMAL_BLOCK_ELEMENTS)
    rows_per_chunk = max(rows_per_block, (max(1, chunk_elements // n_columns) // rows_per_block) * rows_per_block)
    kept = torch.empty(n_rows, n_kept, dtype=dtype)
    start = 0
    while start < n_rows:
        stop = min(start + rows_per_chunk, n_rows)
        if 0 < (n_rows - stop) * n_columns < NORMAL_BLOCK_ELEMENTS:
            stop = n_rows
        kept[start:stop] = torch.randn(stop - start, n_columns, dtype=dtype)[:, :n_kept]
        start = stop
    return kept


def to_device(tensor: Optional[torch.Tensor], device: Optional[torch.device]) -> Optional[torch.Tensor]:
    """Move a tensor to ``device`` when both are given, otherwise return it untouched.

    :param tensor: the tensor to move, or ``None``.
    :param device: the target device, or ``None`` to leave it alone.
    :return: the tensor, on ``device`` when one was given.
    :rtype: Optional[torch.Tensor]
    """
    if tensor is None or device is None or not isinstance(tensor, torch.Tensor):
        return tensor
    return tensor if tensor.device == device else tensor.to(device)
