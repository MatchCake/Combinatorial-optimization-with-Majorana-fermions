from typing import List, Tuple, Union

import torch


class AdjacencyBlocks:
    """Block provider for a dense symmetric weighted adjacency ``W``: hands out ``W[rows, cols]`` on demand.

    :param adjacency: The dense symmetric ``N x N`` adjacency.
    :param check_symmetric: Verify ``W == W^T`` exactly, one tile pair at a time, at construction.
    """

    CHECK_BLOCK_SIZE: int = 2048

    @staticmethod
    def upper_tiles(n_nodes: int, block_size: int) -> List[Tuple[slice, slice]]:
        """The upper block triangle ``c >= b``, row-major, as ``(rows, cols)`` slice pairs.

        :param n_nodes: Number of nodes ``N``.
        :param block_size: Tile edge; the last row and column of tiles may be narrower.
        :return: The tiles in visiting order.
        :rtype: List[Tuple[slice, slice]]
        :raises ValueError: If ``block_size`` is not a positive integer.
        """
        if isinstance(block_size, bool) or int(block_size) != block_size or block_size < 1:
            raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
        edges = [slice(start, min(start + int(block_size), n_nodes)) for start in range(0, n_nodes, int(block_size))]
        return [(edges[row], edges[col]) for row in range(len(edges)) for col in range(row, len(edges))]

    @staticmethod
    def wrap(adjacency: Union[torch.Tensor, "AdjacencyBlocks"]) -> "AdjacencyBlocks":
        """Return ``adjacency`` as a block provider, wrapping a plain tensor in the resident default.

        :param adjacency: A dense adjacency tensor or an existing block provider.
        :return: A block provider over the same ``W``.
        :rtype: AdjacencyBlocks
        """
        if isinstance(adjacency, AdjacencyBlocks):
            return adjacency
        return AdjacencyBlocks(adjacency)

    def __init__(self, adjacency: torch.Tensor, check_symmetric: bool = True) -> None:
        if adjacency.requires_grad:
            raise ValueError(
                "the tiled Wick contraction computes d<H_ZZ>/dC analytically and returns no gradient for W, "
                "so a differentiable adjacency would silently lose d<H_ZZ>/dW"
            )
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError(f"adjacency must be a square matrix, got shape {tuple(adjacency.shape)}")
        if check_symmetric:
            self._check_symmetric(adjacency)
        self._adjacency = adjacency

    def __call__(self, rows: slice, cols: slice) -> torch.Tensor:
        """The block ``W[rows, cols]`` on :attr:`device`.

        :param rows: Row range, a ``slice`` with explicit integer ``start`` and ``stop``.
        :param cols: Column range, a ``slice`` with explicit integer ``start`` and ``stop``.
        :return: The block, a view of the resident ``W``.
        :rtype: torch.Tensor
        """
        return self._adjacency[rows, cols]

    def prefetch(self, rows: slice, cols: slice) -> None:
        """Announce that ``W[rows, cols]`` is the next block to be requested; a no-op for a resident ``W``.

        :param rows: Row range of the next block.
        :param cols: Column range of the next block.
        """

    def reset(self) -> None:
        """Start a new pass over the tiles; a no-op for a resident ``W``."""

    def matmul(self, right: torch.Tensor, block_size: int) -> torch.Tensor:
        """``W @ right`` from the upper block triangle alone, one tile of ``W`` at a time.

        :param right: A vector of length ``N`` or an ``(N, m)`` matrix, on :attr:`device`.
        :param block_size: Tile edge.
        :return: ``W @ right``, with ``right``'s shape.
        :rtype: torch.Tensor
        :raises ValueError: If ``right`` does not have ``N`` rows.
        """
        n_nodes = self.n_nodes
        if right.shape[0] != n_nodes:
            raise ValueError(f"right has {right.shape[0]} rows but the adjacency has {n_nodes} nodes")
        columns = right if right.ndim == 2 else right.unsqueeze(1)
        dtype = torch.promote_types(columns.dtype, self.dtype)
        product = torch.zeros((n_nodes, columns.shape[1]), dtype=dtype, device=columns.device)
        tiles = self.upper_tiles(n_nodes, block_size)
        self.reset()
        self.prefetch(*tiles[0])
        for index, (rows, cols) in enumerate(tiles):
            tile = self(rows, cols)
            product[rows].addmm_(tile, columns[cols])
            if rows.start != cols.start:
                product[cols].addmm_(tile.T, columns[rows])
            if index + 1 < len(tiles):
                self.prefetch(*tiles[index + 1])
            del tile
        return product if right.ndim == 2 else product.squeeze(1)

    def _check_symmetric(self, adjacency: torch.Tensor) -> None:
        """Refuse a ``W`` that is not exactly symmetric, comparing mirrored tile pairs.

        :param adjacency: The adjacency to check.
        :raises ValueError: If any entry differs from its mirror, or is NaN.
        """
        for rows, cols in self.upper_tiles(int(adjacency.shape[0]), self.CHECK_BLOCK_SIZE):
            if not torch.equal(adjacency[rows, cols], adjacency[cols, rows].T):
                raise ValueError(
                    f"adjacency is not exactly symmetric (or holds NaN) in rows {rows.start}:{rows.stop}, "
                    f"columns {cols.start}:{cols.stop}; the tiled contraction reads only the upper triangle"
                )

    @property
    def n_nodes(self) -> int:
        """Number of nodes ``N``.

        :rtype: int
        """
        return int(self._adjacency.shape[0])

    @property
    def device(self) -> torch.device:
        """Device the blocks are delivered on.

        :rtype: torch.device
        """
        return self._adjacency.device

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of the blocks.

        :rtype: torch.dtype
        """
        return self._adjacency.dtype
