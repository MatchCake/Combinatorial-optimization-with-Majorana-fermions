from typing import Any, Dict, List, Optional, Tuple

import torch

from .adjacency_blocks import AdjacencyBlocks


class HostStreamedAdjacencyBlocks(AdjacencyBlocks):
    """Block provider that keeps ``W`` on the host and streams each requested tile to the device.

    :param adjacency: The dense symmetric ``N x N`` adjacency on the host (pinned or not; it is not copied).
    :param device: The compute device the tiles are delivered to.
    :param n_buffers: Depth of the staging ring.
    :param check_symmetric: Verify ``W == W^T`` exactly at construction.
    """

    def __init__(self, adjacency: torch.Tensor, device: Any, n_buffers: int = 2, check_symmetric: bool = True) -> None:
        super().__init__(adjacency, check_symmetric=check_symmetric)
        if adjacency.device.type != "cpu":
            raise ValueError(f"the host adjacency must live on the CPU, got {adjacency.device}")
        if n_buffers < 2:
            raise ValueError(f"n_buffers must be at least 2 for the copy to overlap compute, got {n_buffers}")
        self._target = torch.device(device)
        self._n_buffers = int(n_buffers)
        self._slot = 0
        self._ready: Dict[Tuple[int, int, int, int], Tuple[torch.Tensor, int, Any]] = {}
        self._staging: List[Optional[torch.Tensor]] = [None] * self._n_buffers
        self._buffers: List[Optional[torch.Tensor]] = [None] * self._n_buffers
        self._copied: List[Optional[Any]] = [None] * self._n_buffers
        self._released: List[Optional[Any]] = [None] * self._n_buffers
        self._in_use: Optional[int] = None
        self._copy_stream = torch.cuda.Stream(self._target) if self._target.type == "cuda" else None

    def __call__(self, rows: slice, cols: slice) -> torch.Tensor:
        """The tile ``W[rows, cols]`` on the compute device, from the ring if it was announced.

        :param rows: Row range, a ``slice`` with explicit integer ``start`` and ``stop``.
        :param cols: Column range, a ``slice`` with explicit integer ``start`` and ``stop``.
        :return: The tile on :attr:`device`.
        :rtype: torch.Tensor
        """
        if self._copy_stream is None:
            return self._adjacency[rows, cols]
        compute_stream = torch.cuda.current_stream(self._target)
        if self._in_use is not None:
            self._released[self._in_use] = compute_stream.record_event()
            self._in_use = None
        key = (rows.start, rows.stop, cols.start, cols.stop)
        if key not in self._ready:
            self.prefetch(rows, cols)
        block, slot, copied = self._ready.pop(key)
        compute_stream.wait_event(copied)
        self._in_use = slot
        return block

    def prefetch(self, rows: slice, cols: slice) -> None:
        """Gather ``W[rows, cols]`` into pinned memory and queue its copy to the device on the side stream.

        :param rows: Row range of the next tile.
        :param cols: Column range of the next tile.
        :raises RuntimeError: If the ring would refill the buffer of the tile still in use.
        """
        if self._copy_stream is None:
            return
        key = (rows.start, rows.stop, cols.start, cols.stop)
        if key in self._ready:
            return
        slot = self._slot
        if slot == self._in_use:
            raise RuntimeError(
                f"announcing a tile {self._n_buffers - 1}+ ahead would refill the buffer still in use; "
                f"request the announced tile first or build the provider with more buffers"
            )
        self._slot = (self._slot + 1) % self._n_buffers
        self._ready = {other: entry for other, entry in self._ready.items() if entry[1] != slot}
        n_rows, n_cols = rows.stop - rows.start, cols.stop - cols.start
        numel = n_rows * n_cols
        if self._copied[slot] is not None:
            self._copied[slot].synchronize()
        fresh = self._staging[slot] is None or self._staging[slot].numel() < numel
        if fresh:
            self._staging[slot] = torch.empty(numel, dtype=self.dtype, pin_memory=True)
            self._buffers[slot] = torch.empty(numel, dtype=self.dtype, device=self._target)
        staged = self._staging[slot][:numel].view(n_rows, n_cols)
        staged.copy_(self._adjacency[rows, cols])
        block = self._buffers[slot][:numel].view(n_rows, n_cols)
        compute_stream = torch.cuda.current_stream(self._target)
        with torch.cuda.stream(self._copy_stream):
            if fresh:
                self._copy_stream.wait_stream(compute_stream)
            if self._released[slot] is not None:
                self._copy_stream.wait_event(self._released[slot])
            block.copy_(staged, non_blocking=True)
            self._copied[slot] = self._copy_stream.record_event()
        self._ready[key] = (block, slot, self._copied[slot])

    def reset(self) -> None:
        """Start a new pass: forget every announced-but-unclaimed tile and release the tile in use."""
        if self._copy_stream is not None and self._in_use is not None:
            self._released[self._in_use] = torch.cuda.current_stream(self._target).record_event()
        self._in_use = None
        self._ready = {}

    @property
    def device(self) -> torch.device:
        """Device the tiles are delivered on.

        :rtype: torch.device
        """
        return self._target
