from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import torch

from .block_placement import BlockPlacement


def _keep(tensor: torch.Tensor) -> torch.Tensor:
    """Identity pack/unpack hook: keep a saved tensor where it is.

    :param tensor: the saved tensor.
    :return: the same tensor.
    :rtype: torch.Tensor
    """
    return tensor


class StreamedScalarSum(torch.autograd.Function):
    """A real scalar ``E = sum_b f_b(x)`` (or a short real vector) whose gradient is accumulated block by block."""

    @staticmethod
    def forward(
        ctx: object,
        block_value: Callable[[int, List[torch.Tensor]], torch.Tensor],
        n_blocks: int,
        placement: Optional[BlockPlacement],
        costs: Optional[Sequence[float]],
        shape: Tuple[int, ...],
        *inputs: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the sum and accumulate its gradient with respect to every input.

        :param ctx: the autograd context.
        :param block_value: ``block_value(b, leaves)`` returns block ``b``'s real scalar from ``leaves``, the inputs in
            order (detached copies, gradient-tracking where the input requires grad).
        :param n_blocks: the number of blocks.
        :param placement: the devices to spread the blocks over, or ``None`` for the inputs' device.
        :param costs: the estimated cost of every block, for the placement's split (``None``: equal).
        :param shape: the shape of every block value, ``()`` or ``(k,)`` (that of the sum when there is no block).
        :param inputs: the tensors the value depends on and whose gradient is wanted.
        :return: the real sum, of shape ``shape``.
        :rtype: torch.Tensor
        """
        leaves = [tensor.detach().requires_grad_(tensor.requires_grad) for tensor in inputs]
        tracked = [index for index, leaf in enumerate(leaves) if leaf.requires_grad]
        if placement is None:
            total, gradients = StreamedScalarSum._accumulate(block_value, range(int(n_blocks)), leaves, tracked, True)
        else:
            total, gradients = StreamedScalarSum._placed(
                block_value, int(n_blocks), placement, costs, leaves, tracked, True
            )
        if total is None:
            reference = inputs[0] if inputs else torch.zeros(())
            total = torch.zeros(tuple(shape), dtype=torch.float64, device=reference.device)
        ctx.gradients = gradients
        return total

    @staticmethod
    def backward(ctx: object, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        """Scale the accumulated gradients by the upstream gradient.

        :param ctx: the autograd context holding the accumulated gradients.
        :param grad_output: the upstream gradient of the scalar.
        :return: ``None`` for the five non-tensor arguments, then one gradient per input.
        :rtype: Tuple[Optional[torch.Tensor], ...]
        """
        if torch.is_grad_enabled():
            raise RuntimeError("StreamedScalarSum does not support double backward (create_graph=True)")
        scaled: List[Optional[torch.Tensor]] = []
        for gradient in ctx.gradients:
            if gradient is None:
                scaled.append(None)
            elif grad_output.dim() == 0:
                scaled.append(grad_output * gradient)
            else:
                scaled.append(torch.tensordot(grad_output.to(gradient.dtype), gradient, dims=1))
        return (None, None, None, None, None, *scaled)

    @staticmethod
    def _accumulate(
        block_value: Callable[[int, List[torch.Tensor]], torch.Tensor],
        blocks: Iterable[int],
        leaves: List[torch.Tensor],
        tracked: List[int],
        with_gradient: bool,
    ) -> Tuple[Optional[torch.Tensor], List[Optional[torch.Tensor]]]:
        """Evaluate some blocks, adding up their values and (with ``with_gradient``) their gradients.

        :param block_value: see :meth:`forward`.
        :param blocks: the block indices, in the order they are added.
        :param leaves: the inputs to compute with.
        :param tracked: the positions of the leaves whose gradient is wanted.
        :param with_gradient: take each block's gradient, under grad mode; otherwise evaluate in the caller's mode.
        :return: ``(total, gradients)``, ``None`` where nothing was added.
        :rtype: Tuple[Optional[torch.Tensor], List[Optional[torch.Tensor]]]
        """
        gradients: List[Optional[torch.Tensor]] = [None] * len(leaves)
        total: Optional[torch.Tensor] = None
        for block in blocks:
            if not with_gradient:
                value = block_value(block, leaves)
                total = value if total is None else total + value
                continue
            with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(_keep, _keep):
                value = block_value(block, leaves)
                if tracked and value.requires_grad:
                    block_gradients = StreamedScalarSum._block_gradients(value, [leaves[index] for index in tracked])
                else:
                    block_gradients = [None] * len(tracked)
            for index, gradient in zip(tracked, block_gradients):
                if gradient is not None:
                    gradients[index] = gradient if gradients[index] is None else gradients[index] + gradient
            value = value.detach()
            total = value if total is None else total + value
        return total, gradients

    @staticmethod
    def _block_gradients(value: torch.Tensor, leaves: List[torch.Tensor]) -> List[Optional[torch.Tensor]]:
        """The gradient of one block's value with respect to some leaves, entry by entry for a vector value.

        :param value: the block's real value, a scalar or a ``(k,)`` vector.
        :param leaves: the leaves to differentiate with respect to.
        :return: per leaf its gradient (``(k, *leaf shape)`` for a vector value, zeros for an entry it does not depend
            on), or ``None`` when no entry depends on it.
        :rtype: List[Optional[torch.Tensor]]
        """
        if value.dim() == 0:
            return list(torch.autograd.grad(value, leaves, allow_unused=True))
        entries = value.reshape(-1)
        n_entries = int(entries.shape[0])
        per_entry = [
            torch.autograd.grad(entries[entry], leaves, allow_unused=True, retain_graph=entry < n_entries - 1)
            for entry in range(n_entries)
        ]
        gradients: List[Optional[torch.Tensor]] = []
        for position, leaf in enumerate(leaves):
            columns = [entry_gradients[position] for entry_gradients in per_entry]
            if all(column is None for column in columns):
                gradients.append(None)
                continue
            gradients.append(torch.stack([torch.zeros_like(leaf) if column is None else column for column in columns]))
        return gradients

    @staticmethod
    def _placed(
        block_value: Callable[[int, List[torch.Tensor]], torch.Tensor],
        n_blocks: int,
        placement: BlockPlacement,
        costs: Optional[Sequence[float]],
        leaves: List[torch.Tensor],
        tracked: List[int],
        with_gradient: bool,
    ) -> Tuple[Optional[torch.Tensor], List[Optional[torch.Tensor]]]:
        """:meth:`_accumulate` with the blocks spread over a placement's devices, reduced onto the leaves' devices.

        :param block_value: see :meth:`forward`.
        :param n_blocks: the number of blocks.
        :param placement: the devices.
        :param costs: the per-block cost estimates (``None``: equal).
        :param leaves: the inputs to compute with (on their own devices).
        :param tracked: the positions of the leaves whose gradient is wanted.
        :param with_gradient: see :meth:`_accumulate`.
        :return: ``(total, gradients)`` on the primary (first) leaf's device and each leaf's device.
        :rtype: Tuple[Optional[torch.Tensor], List[Optional[torch.Tensor]]]
        """
        parts = placement.partition(list(costs) if costs is not None else [1.0] * n_blocks)

        def worker(
            device: torch.device, blocks: List[int]
        ) -> Tuple[Optional[torch.Tensor], List[Optional[torch.Tensor]]]:
            local = [leaf.detach().to(device).requires_grad_(leaf.requires_grad) for leaf in leaves]
            return StreamedScalarSum._accumulate(block_value, blocks, local, tracked, with_gradient)

        outcomes = placement.run(worker, parts)
        home = leaves[0].device if leaves else placement.devices[0]
        total: Optional[torch.Tensor] = None
        gradients: List[Optional[torch.Tensor]] = [None] * len(leaves)
        for part_total, part_gradients in outcomes:
            if part_total is not None:
                part_total = part_total.to(home)
                total = part_total if total is None else total + part_total
            for index, gradient in enumerate(part_gradients):
                if gradient is not None:
                    gradient = gradient.to(leaves[index].device)
                    gradients[index] = gradient if gradients[index] is None else gradients[index] + gradient
        return total, gradients

    @classmethod
    def evaluate(
        cls,
        block_value: Callable[[int, List[torch.Tensor]], torch.Tensor],
        n_blocks: int,
        inputs: Sequence[torch.Tensor],
        placement: Optional[BlockPlacement] = None,
        costs: Optional[Sequence[float]] = None,
        shape: Tuple[int, ...] = (),
    ) -> torch.Tensor:
        """Apply the streamed sum, with a plain forward when no input carries a gradient.

        :param block_value: see :meth:`forward`.
        :param n_blocks: the number of blocks.
        :param inputs: the tensors the value depends on.
        :param placement: see :meth:`forward`; used by the plain forward too.
        :param costs: see :meth:`forward`.
        :param shape: the shape of every block value, ``()`` (a scalar sum) or ``(k,)``.
        :return: the real sum of shape ``shape``, differentiable with respect to ``inputs``.
        :rtype: torch.Tensor
        """
        shape = tuple(int(size) for size in shape)
        if len(shape) > 1:
            raise ValueError(f"StreamedScalarSum sums scalars or vectors, not values of shape {shape}")
        if not torch.is_grad_enabled() or not any(tensor.requires_grad for tensor in inputs):
            if placement is not None:
                total, _ = cls._placed(block_value, int(n_blocks), placement, costs, list(inputs), [], False)
            else:
                values = [block_value(block, list(inputs)) for block in range(int(n_blocks))]
                total = torch.stack(values).sum(dim=0) if values else None
            if total is None:
                reference = inputs[0] if inputs else torch.zeros(())
                return torch.zeros(shape, dtype=torch.float64, device=reference.device)
            return total
        return cls.apply(block_value, int(n_blocks), placement, costs, shape, *inputs)
