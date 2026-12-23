from typing import Any, List, Optional, Tuple

import torch


class BranchingWeightUpdate(torch.autograd.Function):
    """The surviving children's weight matrix of a monomial branching event, with a backward that saves one matrix."""

    @staticmethod
    def forward(
        ctx: Any,
        weights: torch.Tensor,
        ratio: torch.Tensor,
        factor_00: torch.Tensor,
        factor_01: torch.Tensor,
        factor_10: torch.Tensor,
        factor_11: torch.Tensor,
        unchanged: torch.Tensor,
        flipped: torch.Tensor,
    ) -> torch.Tensor:
        """The surviving children's weights.

        :param ctx: the autograd context.
        :param weights: the parents' weight matrix ``(chi, chi, *b_w)``, aligned to ``ratio``'s number of axes.
        :param ratio: the parents' pair ratios ``(chi, chi, *b_m)``; only its ``(unchanged, flipped)`` and ``(flipped,
            unchanged)`` entries are read.
        :param factor_00: ``|alpha|^2``, broadcastable against the batch axes.
        :param factor_01: ``conj(alpha) beta``.
        :param factor_10: ``alpha conj(beta)``.
        :param factor_11: ``|beta|^2``.
        :param unchanged: the parents of the surviving type-0 children, ascending ``(k_0,)`` long.
        :param flipped: the parents of the surviving type-1 children, ascending ``(k_1,)`` long.
        :return: the ``(k_0 + k_1, k_0 + k_1, *b)`` children's weights.
        :rtype: torch.Tensor
        """
        batch_shape = torch.broadcast_shapes(tuple(weights.shape[2:]), tuple(ratio.shape[2:]))
        weights_00 = BranchingWeightUpdate._block(weights, unchanged, unchanged)
        weights_01 = BranchingWeightUpdate._block(weights, unchanged, flipped)
        weights_10 = BranchingWeightUpdate._block(weights, flipped, unchanged)
        weights_11 = BranchingWeightUpdate._block(weights, flipped, flipped)
        ratio_01 = BranchingWeightUpdate._block(ratio, unchanged, flipped)
        ratio_10 = BranchingWeightUpdate._block(ratio, flipped, unchanged)
        n_unchanged, n_flipped = int(unchanged.shape[0]), int(flipped.shape[0])
        product = BranchingWeightUpdate._product
        block_00 = product(factor_00, weights_00.expand(n_unchanged, n_unchanged, *batch_shape))
        block_01 = product(factor_01, product(weights_01, ratio_01))
        block_10 = product(factor_10, product(weights_10, ratio_10))
        block_11 = product(factor_11, weights_11.expand(n_flipped, n_flipped, *batch_shape))
        top = torch.cat([block_00, block_01], dim=1)
        bottom = torch.cat([block_10, block_11], dim=1)
        ctx.save_for_backward(
            weights, ratio_01, ratio_10, factor_00, factor_01, factor_10, factor_11, unchanged, flipped
        )
        ctx.shapes = (tuple(weights.shape), tuple(ratio.shape))
        ctx.well_formed = all(
            tuple(block.shape[:2]) == expected
            for block, expected in (
                (block_00, (n_unchanged, n_unchanged)),
                (block_01, (n_unchanged, n_flipped)),
                (block_10, (n_flipped, n_unchanged)),
                (block_11, (n_flipped, n_flipped)),
            )
        )
        return torch.cat([top, bottom], dim=0)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        """The gradients with respect to the weights, the ratios and the four factors.

        :param ctx: the autograd context.
        :param grad_output: the gradient of the children's weights.
        :return: one gradient per forward input (``None`` for the index tensors).
        :rtype: Tuple[Optional[torch.Tensor], ...]
        :raises RuntimeError: if a factor's broadcast changed the matrix axes of a block in the forward.
        """
        if not ctx.well_formed:
            raise RuntimeError(
                "BranchingWeightUpdate: a factor's broadcast changed the matrix axes of a block (a batched angle "
                "against an unbatched branch state); no gradient is defined."
            )
        weights, ratio_01, ratio_10, factor_00, factor_01, factor_10, factor_11, unchanged, flipped = ctx.saved_tensors
        weights_shape, ratio_shape = ctx.shapes
        needs = ctx.needs_input_grad
        n_unchanged = int(unchanged.shape[0])
        grad_00 = grad_output[:n_unchanged, :n_unchanged]
        grad_01 = grad_output[:n_unchanged, n_unchanged:]
        grad_10 = grad_output[n_unchanged:, :n_unchanged]
        grad_11 = grad_output[n_unchanged:, n_unchanged:]
        weights_00 = BranchingWeightUpdate._block(weights, unchanged, unchanged)
        weights_01 = BranchingWeightUpdate._block(weights, unchanged, flipped)
        weights_10 = BranchingWeightUpdate._block(weights, flipped, unchanged)
        weights_11 = BranchingWeightUpdate._block(weights, flipped, flipped)
        product_01 = weights_01 * ratio_01
        product_10 = weights_10 * ratio_10

        grad_weights = grad_ratio = None
        if needs[0]:
            grad_weights = torch.zeros(weights_shape, dtype=weights.dtype, device=weights.device)
            pieces = (
                (grad_00 * factor_00.conj(), unchanged, unchanged),
                (grad_01 * factor_01.conj() * ratio_01.conj(), unchanged, flipped),
                (grad_10 * factor_10.conj() * ratio_10.conj(), flipped, unchanged),
                (grad_11 * factor_11.conj(), flipped, flipped),
            )
            for piece, rows, cols in pieces:
                piece = BranchingWeightUpdate._reduced(piece, (rows.shape[0], cols.shape[0], *weights_shape[2:]))
                grad_weights.index_put_((rows[:, None], cols[None, :]), piece.to(weights.dtype), accumulate=True)
        if needs[1]:
            grad_ratio = torch.zeros(ratio_shape, dtype=ratio_01.dtype, device=ratio_01.device)
            ratio_pieces = (
                (grad_01 * factor_01.conj() * weights_01.conj(), unchanged, flipped),
                (grad_10 * factor_10.conj() * weights_10.conj(), flipped, unchanged),
            )
            for piece, rows, cols in ratio_pieces:
                piece = BranchingWeightUpdate._reduced(piece, (rows.shape[0], cols.shape[0], *ratio_shape[2:]))
                grad_ratio.index_put_((rows[:, None], cols[None, :]), piece.to(ratio_01.dtype), accumulate=True)
        factor_gradients: List[Optional[torch.Tensor]] = []
        for index, (factor, grad, block) in enumerate(
            (
                (factor_00, grad_00, weights_00),
                (factor_01, grad_01, product_01),
                (factor_10, grad_10, product_10),
                (factor_11, grad_11, weights_11),
            )
        ):
            if not needs[2 + index]:
                factor_gradients.append(None)
                continue
            gradient = grad * block.conj()
            factor_gradients.append(BranchingWeightUpdate._reduced(gradient, tuple(factor.shape)).to(factor.dtype))
        return (grad_weights, grad_ratio, *factor_gradients, None, None)

    @staticmethod
    def _block(matrix: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        """``matrix[rows][:, cols]`` by two gathers.

        :param matrix: a ``(chi, chi, ...)`` matrix.
        :param rows: row indices.
        :param cols: column indices.
        :return: the ``(len(rows), len(cols), ...)`` block.
        :rtype: torch.Tensor
        """
        return matrix.index_select(0, rows).index_select(1, cols)

    @staticmethod
    def _product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """The elementwise complex product from real multiplications and additions, with broadcasting.

        :param left: a complex tensor.
        :param right: a complex tensor broadcastable against ``left``.
        :return: ``left * right``.
        :rtype: torch.Tensor
        """
        if not (left.is_complex() and right.is_complex()):
            return left * right
        real = left.real * right.real - left.imag * right.imag
        imaginary = left.real * right.imag + left.imag * right.real
        return torch.complex(real, imaginary)

    @staticmethod
    def _reduced(gradient: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
        """A broadcast gradient summed back to an input's shape.

        :param gradient: the gradient at the broadcast shape.
        :param shape: the input's shape (fewer leading axes are batch axes the input broadcast over).
        :return: the gradient at ``shape``.
        :rtype: torch.Tensor
        """
        extra = gradient.dim() - len(shape)
        if extra > 0:
            gradient = gradient.sum(dim=tuple(range(extra)))
        return gradient.sum_to_size(shape) if tuple(gradient.shape) != tuple(shape) else gradient
