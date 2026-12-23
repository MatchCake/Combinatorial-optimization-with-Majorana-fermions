from typing import Callable, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None

TRITON_AVAILABLE = triton is not None


if TRITON_AVAILABLE:  # pragma: no cover

    @triton.jit
    def _store_pivot_row(base, row_base, index, slot, columns, inside, width):
        upper = inside & (columns > index)
        lower = inside & (columns < index)
        row_real = tl.load(base + (index * width + columns) * 2, mask=upper, other=0.0) - tl.load(
            base + (columns * width + index) * 2, mask=lower, other=0.0
        )
        row_imag = tl.load(base + (index * width + columns) * 2 + 1, mask=upper, other=0.0) - tl.load(
            base + (columns * width + index) * 2 + 1, mask=lower, other=0.0
        )
        tl.store(row_base + (slot * width + columns) * 2, row_real, mask=columns < width)
        tl.store(row_base + (slot * width + columns) * 2 + 1, row_imag, mask=columns < width)

    @triton.jit(do_not_specialize=["width", "n_tiles"])
    def _update_and_max_kernel(
        work_ptr,
        rows_ptr,
        inverse_ptr,
        pivot_index_ptr,
        limit_ptr,
        tile_row_ptr,
        tile_column_ptr,
        partial_value_ptr,
        partial_index_ptr,
        width,
        n_tiles,
        APPLY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pair = tl.program_id(0)
        tile = tl.program_id(1)
        tile_row = tl.load(tile_row_ptr + tile)
        tile_column = tl.load(tile_column_ptr + tile)
        rows = tile_row * BLOCK + tl.arange(0, BLOCK)
        columns = tile_column * BLOCK + tl.arange(0, BLOCK)
        limit = tl.load(limit_ptr + pair)
        valid = (rows[:, None] < columns[None, :]) & (columns[None, :] < limit)
        component = tl.arange(0, 2)
        base = work_ptr + pair.to(tl.int64) * width * width * 2
        pointers = base + ((rows[:, None] * width + columns[None, :]) * 2)[:, :, None] + component[None, None, :]
        mask = valid[:, :, None] & (component[None, None, :] < 2)
        real, imag = tl.split(tl.load(pointers, mask=mask, other=0.0))
        if APPLY:
            p = tl.load(pivot_index_ptr + pair * 2)
            q = tl.load(pivot_index_ptr + pair * 2 + 1)
            inverse_real = tl.load(inverse_ptr + pair * 2)
            inverse_imag = tl.load(inverse_ptr + pair * 2 + 1)
            row_base = rows_ptr + pair.to(tl.int64) * 4 * width
            in_rows = rows < width
            in_columns = columns < width
            p_rows_real = tl.load(row_base + rows * 2, mask=in_rows, other=0.0)
            p_rows_imag = tl.load(row_base + rows * 2 + 1, mask=in_rows, other=0.0)
            q_rows_real = tl.load(row_base + (width + rows) * 2, mask=in_rows, other=0.0)
            q_rows_imag = tl.load(row_base + (width + rows) * 2 + 1, mask=in_rows, other=0.0)
            p_columns_real = tl.load(row_base + columns * 2, mask=in_columns, other=0.0)
            p_columns_imag = tl.load(row_base + columns * 2 + 1, mask=in_columns, other=0.0)
            q_columns_real = tl.load(row_base + (width + columns) * 2, mask=in_columns, other=0.0)
            q_columns_imag = tl.load(row_base + (width + columns) * 2 + 1, mask=in_columns, other=0.0)
            term_real = (
                q_rows_real[:, None] * p_columns_real[None, :]
                - q_rows_imag[:, None] * p_columns_imag[None, :]
                - p_rows_real[:, None] * q_columns_real[None, :]
                + p_rows_imag[:, None] * q_columns_imag[None, :]
            )
            term_imag = (
                q_rows_real[:, None] * p_columns_imag[None, :]
                + q_rows_imag[:, None] * p_columns_real[None, :]
                - p_rows_real[:, None] * q_columns_imag[None, :]
                - p_rows_imag[:, None] * q_columns_real[None, :]
            )
            real = real + (term_real * inverse_real - term_imag * inverse_imag)
            imag = imag + (term_real * inverse_imag + term_imag * inverse_real)
            pivot_line = (rows[:, None] == p) | (rows[:, None] == q) | (columns[None, :] == p) | (columns[None, :] == q)
            real = tl.where(pivot_line, 0.0, real)
            imag = tl.where(pivot_line, 0.0, imag)
            tl.store(pointers, tl.join(real, imag), mask=mask)
        absolute_real = tl.abs(real)
        absolute_imag = tl.abs(imag)
        larger = tl.maximum(absolute_real, absolute_imag)
        ratio = tl.where(larger > 0.0, tl.minimum(absolute_real, absolute_imag) / larger, 0.0)
        magnitude = larger * tl.sqrt(1.0 + ratio * ratio)
        magnitude = tl.where((real != real) | (imag != imag), float("inf"), magnitude)
        magnitude = tl.where(valid, magnitude, -1.0)
        row_best, row_argmax = tl.max(magnitude, axis=1, return_indices=True, return_indices_tie_break_left=True)
        best, best_row = tl.max(row_best, axis=0, return_indices=True, return_indices_tie_break_left=True)
        offsets = tl.arange(0, BLOCK)
        best_column = tl.sum(tl.where(offsets == best_row, row_argmax, 0), axis=0)
        row = tile_row * BLOCK + best_row
        column = tile_column * BLOCK + best_column
        tl.store(partial_value_ptr + pair * n_tiles + tile, best)
        tl.store(partial_index_ptr + pair * n_tiles + tile, row * width + column)

    @triton.jit(do_not_specialize=["tolerance", "width", "n_tiles", "n_lead", "step", "n_steps"])
    def _select_kernel(
        work_ptr,
        partial_value_ptr,
        partial_index_ptr,
        scale_ptr,
        active_ptr,
        floor_ptr,
        local_ptr,
        alive_ptr,
        limit_ptr,
        sequence_ptr,
        pivots_ptr,
        rows_ptr,
        inverse_ptr,
        pivot_index_ptr,
        stop_ptr,
        tolerance,
        width,
        n_tiles,
        n_lead,
        step,
        n_steps,
        TILES: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        pair = tl.program_id(0)
        tiles = tl.arange(0, TILES)
        values = tl.load(partial_value_ptr + pair * n_tiles + tiles, mask=tiles < n_tiles, other=-1.0)
        best, which = tl.max(values, axis=0, return_indices=True, return_indices_tie_break_left=True)
        flat = tl.load(partial_index_ptr + pair * n_tiles + which)
        magnitude = tl.maximum(best, 0.0)
        active = tl.load(active_ptr + pair) != 0
        accept = active & (best < float("inf")) & (magnitude > tolerance)
        scale = tl.load(scale_ptr + pair)
        tl.store(floor_ptr + pair, magnitude * scale, mask=active & ~accept)
        tl.store(active_ptr + pair, accept.to(tl.int8))
        tl.store(stop_ptr, 1, mask=~accept)
        p = tl.where(accept, tl.minimum(flat // width, flat % width), 0)
        q = tl.where(accept, tl.maximum(flat // width, flat % width), 0)
        base = work_ptr + pair.to(tl.int64) * width * width * 2
        pivot_real = tl.load(base + (p * width + q) * 2, mask=accept, other=1.0)
        pivot_imag = tl.load(base + (p * width + q) * 2 + 1, mask=accept, other=0.0)
        norm = pivot_real * pivot_real + pivot_imag * pivot_imag
        tl.store(inverse_ptr + pair * 2, tl.where(accept, pivot_real / norm, 0.0))
        tl.store(inverse_ptr + pair * 2 + 1, tl.where(accept, -pivot_imag / norm, 0.0))
        tl.store(pivots_ptr + (pair * n_steps + step) * 2, tl.where(accept, pivot_real * scale, 1.0))
        tl.store(pivots_ptr + (pair * n_steps + step) * 2 + 1, tl.where(accept, pivot_imag * scale, 0.0))
        lead_p = tl.load(local_ptr + pair.to(tl.int64) * width + p)
        lead_q = tl.load(local_ptr + pair.to(tl.int64) * width + q)
        tl.store(sequence_ptr + pair.to(tl.int64) * 2 * n_steps + 2 * step, tl.where(accept, lead_p, -1))
        tl.store(sequence_ptr + pair.to(tl.int64) * 2 * n_steps + 2 * step + 1, tl.where(accept, lead_q, -1))
        tl.store(alive_ptr + pair.to(tl.int64) * n_lead + lead_p, 0, mask=accept)
        tl.store(alive_ptr + pair.to(tl.int64) * n_lead + lead_q, 0, mask=accept)
        tl.store(pivot_index_ptr + pair * 2, tl.where(accept, p, -1))
        tl.store(pivot_index_ptr + pair * 2 + 1, tl.where(accept, q, -1))
        columns = tl.arange(0, WIDTH)
        inside = (columns < tl.load(limit_ptr + pair)) & accept
        row_base = rows_ptr + pair.to(tl.int64) * 4 * width
        _store_pivot_row(base, row_base, p, 0, columns, inside, width)
        _store_pivot_row(base, row_base, q, 1, columns, inside, width)


class FusedLeadPivotSearch:
    """The greedy complete 2x2 pivoting of :meth:`MonomialStringEngine._lead_pivot_search`, as two fused CUDA kernels per
    step.
    """

    BLOCK: int = 64
    NUM_WARPS: int = 4

    @staticmethod
    def supports(lead: torch.Tensor, dtype: torch.dtype) -> bool:
        """Whether a search of ``lead`` in ``dtype`` can run fused.

        :param lead: the detached ``(P, m, m)`` antisymmetric lead blocks.
        :param dtype: the dtype the search runs in.
        :return: ``True`` for a CUDA, single-precision complex search of at least one pivot, with Triton installed.
        :rtype: bool
        """
        if not TRITON_AVAILABLE or not lead.is_cuda or dtype != torch.complex64:
            return False
        return int(lead.shape[0]) > 0 and int(lead.shape[-1]) >= 2

    def __init__(
        self,
        tolerance: float,
        sync_interval: int,
        compact_fraction: Optional[float],
        compaction: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """:param tolerance: relative size below which a pivot is rejected (``LEAD_PIVOT_TOLERANCE``).
        :param sync_interval: steps between two checks of the exit (``PIVOT_SYNC_INTERVAL``).
        :param compact_fraction: alive fraction of the width that triggers a compaction (``PIVOT_COMPACT_FRACTION``),
            ``None`` or outside ``(0, 1)`` for none.
        :param compaction: ``(work, local, alive) -> (work, local)``, the blocks restricted to their alive indices
            (``MonomialStringEngine._compacted_lead``).
        """
        self.tolerance = float(tolerance)
        self.sync_interval = max(1, int(sync_interval))
        fraction = compact_fraction
        self.compact_fraction = None if fraction is None or not 0.0 < float(fraction) < 1.0 else float(fraction)
        self.compaction = compaction

    def search(
        self, lead: torch.Tensor, scale: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # pragma: no cover
        """Run the search.

        :param lead: the detached ``(P, m, m)`` antisymmetric complex lead blocks, on a CUDA device.
        :param scale: the ``(P,)`` largest entry magnitude of each pair's whole master matrix.
        :return: ``(sequence, alive, pivots, floor)``: per pair the ``(P, 2 s)`` lead indices of the pivots of the ``s``
            steps run, ``-1`` from the step where it stopped; the ``(P, m)`` mask of the lead indices it did not
            eliminate; the ``(P, s)`` complex64 pivots (``1`` from where it stopped); and the ``(P,)`` magnitude of the
            first entry it rejected (``0`` if none).
        :rtype: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        """
        with torch.cuda.device(lead.device):
            return self._search(lead, scale)

    def _search(
        self, lead: torch.Tensor, scale: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # pragma: no cover
        """:meth:`search` on the current device, ``lead``'s.

        :param lead: the detached ``(P, m, m)`` antisymmetric complex lead blocks.
        :param scale: the ``(P,)`` largest entry magnitude of each pair's whole master matrix.
        :return: as :meth:`search`.
        :rtype: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        """
        pairs, m = int(lead.shape[0]), int(lead.shape[-1])
        device = lead.device
        n_steps = m // 2
        scale32 = scale.to(torch.float32).clamp_min(torch.finfo(torch.float32).tiny).contiguous()
        work = lead.to(torch.complex64, copy=True).contiguous()
        work /= scale32[:, None, None]
        local = torch.arange(m, device=device).expand(pairs, m).contiguous()
        alive = torch.ones((pairs, m), dtype=torch.int8, device=device)
        active = torch.ones((pairs,), dtype=torch.int8, device=device)
        floor = torch.zeros((pairs,), dtype=torch.float32, device=device)
        limit = torch.full((pairs,), m, dtype=torch.int32, device=device)
        sequence = torch.full((pairs, 2 * n_steps), -1, dtype=torch.long, device=device)
        pivots = torch.ones((pairs, n_steps), dtype=torch.complex64, device=device)
        inverse = torch.zeros((pairs,), dtype=torch.complex64, device=device)
        pivot_index = torch.full((pairs, 2), -1, dtype=torch.int32, device=device)
        stop = torch.zeros((1,), dtype=torch.int32, device=device)
        tiles = self._tiles(m, device)
        partial_value = torch.empty((pairs, int(tiles[0].shape[0])), dtype=torch.float32, device=device)
        partial_index = torch.empty((pairs, int(tiles[0].shape[0])), dtype=torch.int32, device=device)
        rows = torch.zeros((pairs, 2, m), dtype=torch.complex64, device=device)
        self._update(work, rows, inverse, pivot_index, limit, tiles, partial_value, partial_index, apply=False)
        steps_run, steps_since_compaction = 0, 0
        for step in range(n_steps):
            width = int(work.shape[-1])
            _select_kernel[(pairs,)](
                torch.view_as_real(work),
                partial_value,
                partial_index,
                scale32,
                active,
                floor,
                local,
                alive,
                limit,
                sequence,
                torch.view_as_real(pivots),
                torch.view_as_real(rows),
                torch.view_as_real(inverse),
                pivot_index,
                stop,
                self.tolerance,
                width,
                int(partial_value.shape[-1]),
                m,
                step,
                n_steps,
                TILES=triton.next_power_of_2(int(partial_value.shape[-1])),
                WIDTH=triton.next_power_of_2(width),
            )
            steps_run = step + 1
            if step % self.sync_interval == self.sync_interval - 1 and bool(stop.item()):
                break
            if step == n_steps - 1:
                break
            self._update(work, rows, inverse, pivot_index, limit, tiles, partial_value, partial_index, apply=True)
            steps_since_compaction += 1
            fraction = self.compact_fraction
            if fraction is not None and width - 2 * steps_since_compaction <= fraction * width:
                steps_since_compaction = 0
                compacted, local_compacted = self.compaction(work, local, alive.bool())
                if int(compacted.shape[-1]) >= width:
                    continue
                work, local = compacted.contiguous(), local_compacted.contiguous()
                limit = torch.gather(alive, 1, local).sum(dim=-1).to(torch.int32)
                new_width = int(work.shape[-1])
                tiles = self._tiles(new_width, device)
                partial_value = torch.empty((pairs, int(tiles[0].shape[0])), dtype=torch.float32, device=device)
                partial_index = torch.empty((pairs, int(tiles[0].shape[0])), dtype=torch.int32, device=device)
                rows = torch.zeros((pairs, 2, new_width), dtype=torch.complex64, device=device)
                self._update(work, rows, inverse, pivot_index, limit, tiles, partial_value, partial_index, apply=False)
        return sequence[:, : 2 * steps_run], alive.bool(), pivots[:, :steps_run], floor

    def _tiles(self, width: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """The upper-triangle tiles of a ``width x width`` block.

        :param width: the block width.
        :param device: the device of the tile lists.
        :return: the ``(n_tiles,)`` int32 tile rows and columns, row ``<=`` column.
        :rtype: Tuple[torch.Tensor, torch.Tensor]
        """
        count = (width + self.BLOCK - 1) // self.BLOCK
        upper = torch.triu_indices(count, count, device=device).to(torch.int32)
        return upper[0].contiguous(), upper[1].contiguous()

    def _update(
        self,
        work: torch.Tensor,
        rows: torch.Tensor,
        inverse: torch.Tensor,
        pivot_index: torch.Tensor,
        limit: torch.Tensor,
        tiles: Tuple[torch.Tensor, torch.Tensor],
        partial_value: torch.Tensor,
        partial_index: torch.Tensor,
        apply: bool,
    ) -> None:  # pragma: no cover
        """One launch of the update kernel: the pending rank-2 update when ``apply``, then every tile's largest entry.

        :param work: the ``(P, w, w)`` complex64 working blocks, updated in place.
        :param rows: the ``(P, 2, w)`` pivot rows of the pending update.
        :param inverse: the ``(P,)`` inverse pivots (``0`` for a pair that did not accept one).
        :param pivot_index: the ``(P, 2)`` local pivot indices (``-1`` for none).
        :param limit: the ``(P,)`` valid width of each pair (its padding rows and columns read as zero).
        :param tiles: the tile rows and columns of :meth:`_tiles`.
        :param partial_value: the ``(P, n_tiles)`` largest ``|z|`` of each tile (written).
        :param partial_index: the ``(P, n_tiles)`` flat index of that entry (written).
        :param apply: whether to apply the pending update.
        """
        pairs, width = int(work.shape[0]), int(work.shape[-1])
        n_tiles = int(tiles[0].shape[0])
        _update_and_max_kernel[(pairs, n_tiles)](
            torch.view_as_real(work),
            torch.view_as_real(rows),
            torch.view_as_real(inverse),
            pivot_index,
            limit,
            tiles[0],
            tiles[1],
            partial_value,
            partial_index,
            width,
            n_tiles,
            APPLY=apply,
            BLOCK=self.BLOCK,
            num_warps=self.NUM_WARPS,
        )
