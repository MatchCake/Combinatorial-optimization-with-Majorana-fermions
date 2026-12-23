from typing import Any, Optional, Sequence, Tuple

import torch


class SegmentGather(torch.autograd.Function):
    """Many row gathers from one table, as separate output tensors, with a single scatter in the backward."""

    @staticmethod
    def forward(ctx: Any, table: torch.Tensor, index: torch.Tensor, counts: Sequence[int]) -> Tuple[torch.Tensor, ...]:
        """The segments of the gathered rows.

        :param ctx: the autograd context.
        :param table: the ``(rows, ...)`` table.
        :param index: the ``(sum(counts),)`` long row indices, on the table's device.
        :param counts: the number of rows of every segment, in order.
        :return: one ``(counts[k], ...)`` tensor per segment.
        :rtype: Tuple[torch.Tensor, ...]
        """
        gathered = table.index_select(0, index)
        ctx.save_for_backward(index)
        ctx.table_shape = tuple(table.shape)
        ctx.counts = tuple(int(count) for count in counts)
        return tuple(piece.clone() for piece in gathered.split(list(ctx.counts)))

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], ...]:
        """The table's gradient: every segment's gradient added at its rows.

        :param ctx: the autograd context.
        :param grad_outputs: one gradient per segment (``None`` for a segment that received none).
        :return: ``(grad_table, None, None)``.
        :rtype: Tuple[Optional[torch.Tensor], ...]
        """
        (index,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        present = [grad for grad in grad_outputs if grad is not None]
        if not present:
            return None, None, None
        reference = present[0]
        row_shape = ctx.table_shape[1:]
        pieces = [
            (
                grad
                if grad is not None
                else torch.zeros((count, *row_shape), dtype=reference.dtype, device=reference.device)
            )
            for grad, count in zip(grad_outputs, ctx.counts)
        ]
        gradient = torch.zeros(ctx.table_shape, dtype=reference.dtype, device=reference.device)
        gradient.index_add_(0, index, torch.cat(pieces, dim=0))
        return gradient, None, None
