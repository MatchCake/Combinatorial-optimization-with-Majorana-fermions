from typing import Any, Optional, Tuple

import torch
from torch.autograd.function import once_differentiable


class ThinQrRetraction(torch.autograd.Function):
    """The thin-QR Stiefel retraction ``X -> Q``, as :func:`~majorana_optimization.orbital_sptm.orthonormal_orbitals`, but
    lean.
    """

    @staticmethod
    def orbitals(
        parameter: torch.Tensor, device: Optional[torch.device] = None, gradient_out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """The orthonormal factor ``Q`` of the thin QR of ``parameter``, computed on ``device``.

        :param parameter: The real ``N x k`` parameter ``X`` (``N >= k``), on any device.
        :param device: Where the factorisation runs and ``Q`` lives; ``None`` for ``parameter``'s own device.
        :param gradient_out: A sink for ``dL/dX``, shaped, typed and placed like ``parameter``; ``None`` to hand the
            gradient to autograd as usual.
        :return: ``Q``, ``N x k`` with orthonormal columns, on ``device``.
        :rtype: torch.Tensor
        :raises ValueError: If ``parameter`` is not a tall-or-square matrix, or the sink does not match it.
        """
        if parameter.ndim != 2 or parameter.shape[0] < parameter.shape[1]:
            raise ValueError(
                f"the thin QR retraction needs an N x k parameter with N >= k, got {tuple(parameter.shape)}"
            )
        if gradient_out is not None and (
            gradient_out.shape != parameter.shape
            or gradient_out.dtype != parameter.dtype
            or gradient_out.device != parameter.device
        ):
            raise ValueError(
                f"the gradient sink must match the parameter: got {tuple(gradient_out.shape)} {gradient_out.dtype} "
                f"on {gradient_out.device} for {tuple(parameter.shape)} {parameter.dtype} on {parameter.device}"
            )
        return ThinQrRetraction.apply(parameter, device, gradient_out)

    @staticmethod
    def forward(
        ctx: Any, parameter: torch.Tensor, device: Optional[torch.device], gradient_out: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Factorise ``parameter`` on ``device`` and keep ``Q`` and ``R`` for the backward.

        :param ctx: Autograd context.
        :param parameter: The parameter ``X``.
        :param device: The factorisation device, or ``None`` for ``X``'s own.
        :param gradient_out: The sink the backward writes ``dL/dX`` into, or ``None``.
        :return: ``Q``.
        :rtype: torch.Tensor
        """
        target = parameter.device if device is None else torch.device(device)
        work = parameter.detach() if parameter.device == target else parameter.detach().to(target)
        q_factor, r_factor = torch.linalg.qr(work, mode="reduced")
        del work
        ctx.save_for_backward(q_factor, r_factor)
        ctx.parameter_device = parameter.device
        ctx.gradient_out = gradient_out
        return q_factor

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_q: torch.Tensor) -> Tuple[Optional[torch.Tensor], None, None]:
        """``dL/dX`` from ``dL/dQ``, in place in ``dL/dQ``'s buffer.

        :param ctx: Autograd context.
        :param grad_q: Gradient of the loss with respect to ``Q``.
        :return: ``(dL/dX on X's device, None, None)``, or ``(None, None, None)`` once it is in the sink.
        :rtype: Tuple[Optional[torch.Tensor], None, None]
        :raises RuntimeError: On a second backward through a retained graph into a gradient sink.
        """
        q_factor, r_factor = ctx.saved_tensors
        gradient = grad_q if grad_q.is_contiguous() else grad_q.contiguous()
        scratch = q_factor.T @ gradient
        scratch.neg_()
        scratch.triu_()
        gradient.addmm_(q_factor, scratch)
        scratch.diagonal().zero_()
        gradient.addmm_(q_factor, scratch.T)
        del scratch
        torch.linalg.solve_triangular(r_factor.T, gradient, upper=False, left=False, out=gradient)
        if getattr(ctx, "sink_written", False):
            raise RuntimeError("a gradient sink takes one backward per forward; it does not accumulate like .grad")
        if ctx.gradient_out is not None:
            ctx.sink_written = True
            sink, ctx.gradient_out = ctx.gradient_out, None
            sink.copy_(gradient)
            return None, None, None
        return gradient.to(ctx.parameter_device), None, None
