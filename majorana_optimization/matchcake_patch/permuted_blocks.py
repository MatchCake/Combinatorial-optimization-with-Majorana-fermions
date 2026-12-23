from typing import Any, Optional, Tuple

import torch


class PermutedBlocks(torch.autograd.Function):
    """The three blocks of every matrix of a batch reordered by its own permutation, with a gather backward."""

    @staticmethod
    def forward(
        ctx: Any, matrices: torch.Tensor, order: torch.Tensor, split: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The ``X``, ``Y`` and ``Z`` blocks of every matrix in its own order.

        :param ctx: the autograd context.
        :param matrices: the ``(P, L, L)`` matrices.
        :param order: the ``(P, L)`` long permutations, on the matrices' device.
        :param split: the size of the first block, ``0 <= split <= L``.
        :return: ``X`` ``(P, split, split)``, ``Y`` ``(P, split, L - split)`` and ``Z`` ``(P, L - split, L - split)``.
        :rtype: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        :raises ValueError: if ``order`` does not have one entry per row of every matrix, or ``split`` is outside it.
        """
        pairs, size = int(matrices.shape[0]), int(matrices.shape[-1])
        if tuple(order.shape) != (pairs, size) or tuple(matrices.shape[1:]) != (size, size):
            raise ValueError(f"order {tuple(order.shape)} does not index matrices {tuple(matrices.shape)}")
        if not 0 <= int(split) <= size:
            raise ValueError(f"split {split} outside 0..{size}")
        split = int(split)
        rows = torch.arange(pairs, device=matrices.device)[:, None, None]
        first, rest = order[:, :split], order[:, split:]
        x_block = matrices[rows, first[:, :, None], first[:, None, :]]
        y_block = matrices[rows, first[:, :, None], rest[:, None, :]]
        z_block = matrices[rows, rest[:, :, None], rest[:, None, :]]
        ctx.save_for_backward(order)
        ctx.split = split
        ctx.set_materialize_grads(False)
        return x_block, y_block, z_block

    @staticmethod
    def backward(
        ctx: Any, grad_x: Optional[torch.Tensor], grad_y: Optional[torch.Tensor], grad_z: Optional[torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], None, None]:
        """The matrices' gradient: the blocks' gradients in the permuted frame, gathered back.

        :param ctx: the autograd context.
        :param grad_x: the gradient of ``X`` (``None`` if it received none).
        :param grad_y: the gradient of ``Y`` (``None`` if it received none).
        :param grad_z: the gradient of ``Z`` (``None`` if it received none).
        :return: ``(grad_matrices, None, None)``.
        :rtype: Tuple[Optional[torch.Tensor], None, None]
        :raises RuntimeError: under ``create_graph=True``.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("PermutedBlocks does not support double backward (create_graph=True)")
        (order,) = ctx.saved_tensors
        present = [grad for grad in (grad_x, grad_y, grad_z) if grad is not None]
        if not ctx.needs_input_grad[0] or not present:
            return None, None, None
        pairs, size = int(order.shape[0]), int(order.shape[1])
        split = ctx.split
        permuted = torch.zeros((pairs, size, size), dtype=present[0].dtype, device=present[0].device)
        if grad_x is not None:
            permuted[:, :split, :split] = grad_x
        if grad_y is not None:
            permuted[:, :split, split:] = grad_y
        if grad_z is not None:
            permuted[:, split:, split:] = grad_z
        inverse = torch.empty_like(order)
        inverse.scatter_(1, order, torch.arange(size, device=order.device).expand(pairs, size))
        rows = torch.arange(pairs, device=order.device)[:, None, None]
        return permuted[rows, inverse[:, :, None], inverse[:, None, :]], None, None
