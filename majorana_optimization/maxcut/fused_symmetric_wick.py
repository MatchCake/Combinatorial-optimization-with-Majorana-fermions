from typing import Any, Optional, Tuple, Union

import torch
from torch.autograd.function import once_differentiable

from .adjacency_blocks import AdjacencyBlocks


class FusedSymmetricWick(torch.autograd.Function):
    """Mean-field ``<H_ZZ>`` and its orbital gradient in one pass over the upper block triangle of ``W``."""

    DEFAULT_BLOCK_SIZE: int = 256
    DEFAULT_CUDA_BLOCK_SIZE: int = 8192

    @staticmethod
    def energy(
        adjacency: Union[torch.Tensor, AdjacencyBlocks],
        orbitals: torch.Tensor,
        block_size: Optional[int] = None,
        inplace_backward: bool = False,
    ) -> torch.Tensor:
        """Mean-field ``<H_ZZ>``, differentiable in ``orbitals``.

        :param adjacency: The dense symmetric adjacency ``W`` on the compute device, or a block provider that delivers
            it there (see :class:`~majorana_optimization.maxcut.adjacency_blocks.AdjacencyBlocks`).
        :param orbitals: Occupied-orbital matrix ``C`` with orthonormal columns, shape ``(N, k)``.
        :param block_size: Tile edge; ``None`` takes :attr:`DEFAULT_CUDA_BLOCK_SIZE` on a CUDA device and
            :attr:`DEFAULT_BLOCK_SIZE` elsewhere.
        :param inplace_backward: Scale the stashed gradient in place in the backward, saving one ``N x k`` buffer.
        :return: The scalar mean-field energy ``<H_ZZ>``.
        :rtype: torch.Tensor
        """
        blocks = AdjacencyBlocks.wrap(adjacency)
        size = FusedSymmetricWick._block_size(block_size, orbitals.device)
        if torch.is_grad_enabled() and orbitals.requires_grad:
            return FusedSymmetricWick.apply(orbitals, blocks, size, bool(inplace_backward))
        return FusedSymmetricWick._contract(blocks, orbitals.detach(), size, None)

    @staticmethod
    def forward(
        ctx: Any, orbitals: torch.Tensor, blocks: AdjacencyBlocks, block_size: int, inplace_backward: bool
    ) -> torch.Tensor:
        """Energy of ``orbitals``, stashing ``dE/dC`` from the same tile visits.

        :param ctx: Autograd context.
        :param orbitals: Occupied-orbital matrix ``C``, shape ``(N, k)``.
        :param blocks: Block provider for ``W``.
        :param block_size: Tile edge.
        :param inplace_backward: Whether the backward may scale the stash in place.
        :return: The scalar energy.
        :rtype: torch.Tensor
        """
        dtype = torch.promote_types(orbitals.dtype, blocks.dtype)
        gradient = torch.zeros(orbitals.shape, dtype=dtype, device=orbitals.device)
        energy = FusedSymmetricWick._contract(blocks, orbitals, block_size, gradient)
        ctx.save_for_backward(gradient)
        ctx.inplace_backward = inplace_backward
        ctx.consumed = False
        return energy

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None, None]:
        """Scale the stashed ``dE/dC`` by ``grad_output``.

        :param ctx: Autograd context.
        :param grad_output: Gradient of the loss with respect to the energy.
        :return: ``(dL/dC, None, None, None)``.
        :rtype: Tuple[torch.Tensor, None, None, None]
        :raises RuntimeError: On a second backward through a graph built with ``inplace_backward=True``.
        """
        if ctx.inplace_backward:
            if ctx.consumed:
                raise RuntimeError(
                    "FusedSymmetricWick was built with inplace_backward=True: its stashed gradient was scaled in "
                    "place by the first backward, so a second backward through the same graph is refused"
                )
            ctx.consumed = True
            (gradient,) = ctx.saved_tensors
            return gradient.mul_(grad_output), None, None, None
        (gradient,) = ctx.saved_tensors
        return gradient * grad_output, None, None, None

    @staticmethod
    def _block_size(block_size: Optional[int], device: torch.device) -> int:
        """Validated tile edge, defaulted by device.

        :param block_size: Requested edge, or ``None`` for the device default.
        :param device: Device the contraction runs on.
        :return: A positive integer tile edge.
        :rtype: int
        :raises ValueError: If ``block_size`` is not a positive integer.
        """
        if block_size is None:
            if device.type == "cuda":
                return FusedSymmetricWick.DEFAULT_CUDA_BLOCK_SIZE
            return FusedSymmetricWick.DEFAULT_BLOCK_SIZE
        if isinstance(block_size, bool) or int(block_size) != block_size or block_size < 1:
            raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
        return int(block_size)

    @staticmethod
    def _magnetisation(orbitals: torch.Tensor, block_size: int) -> torch.Tensor:
        """``m_i = 1 - 2 ||C_i||^2``, row block by row block so no ``N x k`` temporary is formed.

        :param orbitals: Occupied-orbital matrix ``C``, shape ``(N, k)``.
        :param block_size: Row block height.
        :return: The magnetisation, shape ``(N,)``.
        :rtype: torch.Tensor
        """
        n_nodes = orbitals.shape[0]
        occupation = torch.empty(n_nodes, dtype=orbitals.dtype, device=orbitals.device)
        for start in range(0, n_nodes, block_size):
            rows = slice(start, min(start + block_size, n_nodes))
            torch.sum(orbitals[rows] * orbitals[rows], dim=1, out=occupation[rows])
        return occupation.mul_(-2.0).add_(1.0)

    @staticmethod
    def _contract(
        blocks: AdjacencyBlocks,
        orbitals: torch.Tensor,
        block_size: int,
        gradient: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """One pass over the upper tiles: the energy, and ``dE/dC`` written into ``gradient`` when one is given.

        :param blocks: Block provider for ``W``.
        :param orbitals: Occupied-orbital matrix ``C``, shape ``(N, k)``.
        :param block_size: Tile edge.
        :param gradient: A zeroed ``(N, k)`` buffer that receives ``dE/dC``, or ``None`` for the value alone.
        :return: The scalar energy.
        :rtype: torch.Tensor
        :raises ValueError: If the adjacency and the orbitals disagree on ``N``.
        """
        n_nodes = orbitals.shape[0]
        if blocks.n_nodes != n_nodes:
            raise ValueError(f"adjacency has {blocks.n_nodes} nodes but the orbitals have {n_nodes} rows")
        dtype = torch.promote_types(orbitals.dtype, blocks.dtype)
        magnetisation = FusedSymmetricWick._magnetisation(orbitals, block_size).to(dtype)
        field = torch.zeros(n_nodes, dtype=dtype, device=orbitals.device)
        pair_sum = torch.zeros((), dtype=dtype, device=orbitals.device)
        tiles = AdjacencyBlocks.upper_tiles(n_nodes, block_size)
        blocks.reset()
        blocks.prefetch(*tiles[0])
        for index, (rows, cols) in enumerate(tiles):
            adjacency_tile = blocks(rows, cols)
            row_orbitals, col_orbitals = orbitals[rows], orbitals[cols]
            density_tile = row_orbitals @ col_orbitals.T
            weighted_tile = adjacency_tile * density_tile
            tile_sum = torch.vdot(weighted_tile.reshape(-1), density_tile.reshape(-1))
            field[rows].addmv_(adjacency_tile, magnetisation[cols])
            if gradient is not None:
                gradient[rows].addmm_(weighted_tile, col_orbitals)
            if rows.start == cols.start:
                pair_sum.add_(tile_sum)
            else:
                pair_sum.add_(tile_sum, alpha=2.0)
                field[cols].addmv_(adjacency_tile.T, magnetisation[rows])
                if gradient is not None:
                    gradient[cols].addmm_(weighted_tile.T, row_orbitals)
            if index + 1 < len(tiles):
                blocks.prefetch(*tiles[index + 1])
            del adjacency_tile, density_tile, weighted_tile
        if gradient is not None:
            gradient.mul_(-8.0).addcmul_(field.unsqueeze(1), orbitals, value=-4.0)
        return 0.5 * (torch.dot(magnetisation, field) - 4.0 * pair_sum)
