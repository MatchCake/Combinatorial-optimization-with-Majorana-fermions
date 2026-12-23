from typing import Any, Optional, Tuple

import torch

from .pivoted_pfaffian_gradient import PivotedPfaffianGradient


class KnownValuePfaffian(torch.autograd.Function):
    """The Pfaffian of a matrix whose value is already known, differentiable through the matrix."""

    @staticmethod
    def forward(ctx: Any, matrix: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """The known Pfaffians.

        :param ctx: the autograd context.
        :param matrix: complex antisymmetric matrices ``(..., n, n)``, ``n`` even.
        :param value: their Pfaffians ``(...,)``, in ``matrix``'s dtype (no gradient flows into it).
        :return: ``value``, as a new tensor.
        :rtype: torch.Tensor
        """
        result = value.detach().to(matrix.dtype).clone()
        ctx.save_for_backward(matrix, result)
        return result

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], None]:
        """``(1/2) conj(adj(A))^T`` times the upstream gradient, and nothing for the value.

        :param ctx: the autograd context.
        :param grad_output: the upstream gradient ``(...,)``.
        :return: the gradient of the matrix ``(..., n, n)`` and ``None``.
        :rtype: Tuple[Optional[torch.Tensor], None]
        :raises RuntimeError: under ``create_graph=True``.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("KnownValuePfaffian does not support double backward (create_graph=True)")
        matrix, value = ctx.saved_tensors
        if matrix.shape[-1] == 0:
            return torch.zeros_like(matrix), None
        adjugate = getattr(ctx, "adjugate", None)
        if adjugate is None:
            adjugate = PivotedPfaffianGradient.hybrid_adjugate(matrix, value)
            ctx.adjugate = adjugate
        return torch.einsum("...,...ij->...ji", 0.5 * grad_output, adjugate.conj()), None
