from typing import Tuple

import torch


class PaddedLeadMaster:
    """The master Wick matrices of string pairs of different lengths in one batch, laid out ``[lead | E]``.

    :ivar matrix: the antisymmetric masters ``(J, Nb, Nk, m + K, m + K)``, ``m`` the longest total of the batch.
    :ivar scale: the largest entry magnitude of each pair's master ``(J, Nb, Nk)``, pads excluded (detached).
    :ivar odd_sign: ``(-1)^(ket length)`` of each job ``(J,)``, the sign an odd term picks up from the order.
    :ivar lead_length: ``m``.
    """

    def __init__(
        self,
        bras: torch.Tensor,
        kets: torch.Tensor,
        bra_lengths: torch.Tensor,
        ket_lengths: torch.Tensor,
        contraction: torch.Tensor,
        modes: torch.Tensor,
    ) -> None:
        """:param bras: ``(J, Nb, La, D)`` bra factors, job ``j`` using its first ``bra_lengths[j]`` rows.
        :param kets: ``(J, Nk, Lb, D)`` ket factors, job ``j`` using its first ``ket_lengths[j]`` rows.
        :param bra_lengths: ``(J,)`` true bra lengths.
        :param ket_lengths: ``(J,)`` true ket lengths.
        :param contraction: the contraction matrix ``(D, D)``.
        :param modes: the ascending observable modes ``(K,)``.
        :raises ValueError: if the totals ``bra_lengths + ket_lengths`` do not all have the same parity.
        """
        totals = bra_lengths + ket_lengths
        if totals.numel() and bool(((totals - totals[0]) % 2 != 0).any()):
            raise ValueError("the string pairs of one padded batch must have totals of the same parity")
        self.lead_length = int(totals.max()) if totals.numel() else 0
        lead, is_ket, is_pad = self._lead_factors(bras, kets, bra_lengths, ket_lengths)
        lead_block, mode_block, modes_block = self._wick_blocks(lead, is_ket, contraction, modes)
        with torch.no_grad():
            grid = lead_block.shape[:3]
            self.scale = torch.maximum(
                (
                    lead_block.abs().reshape(*grid, -1).amax(dim=-1)
                    if lead_block.numel()
                    else lead_block.new_zeros(grid).real
                ),
                (
                    mode_block.abs().reshape(*grid, -1).amax(dim=-1)
                    if mode_block.numel()
                    else lead_block.new_zeros(grid).real
                ),
            )
            if modes_block.numel():
                self.scale = torch.maximum(self.scale, modes_block.abs().amax())
        lead_block = lead_block + self._pad_blocks(is_pad, lead_block.dtype)[:, None, None]
        n_modes = int(modes.shape[0])
        self.matrix = torch.cat(
            [
                torch.cat([lead_block, mode_block], dim=-1),
                torch.cat([-mode_block.transpose(-1, -2), modes_block.expand(*grid, n_modes, n_modes)], dim=-1),
            ],
            dim=-2,
        )
        self.odd_sign = 1.0 - 2.0 * (ket_lengths % 2).to(self.scale.dtype)

    def _lead_factors(
        self, bras: torch.Tensor, kets: torch.Tensor, bra_lengths: torch.Tensor, ket_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The lead factors of every string pair in the order ``[bra | ket | pads]``.

        :param bras: ``(J, Nb, La, D)`` bra factors.
        :param kets: ``(J, Nk, Lb, D)`` ket factors.
        :param bra_lengths: ``(J,)`` true bra lengths.
        :param ket_lengths: ``(J,)`` true ket lengths.
        :return: the ``(J, Nb, Nk, m, D)`` factors (zero rows on the pads), and the ``(J, m)`` masks of the ket and pad
            positions.
        :rtype: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        """
        n_jobs, n_bras, bra_rows, dim = bras.shape
        n_kets, ket_rows = int(kets.shape[1]), int(kets.shape[2])
        device = bras.device
        grid = (n_jobs, n_bras, n_kets)
        source = torch.cat(
            [
                bras[:, :, None].expand(*grid, bra_rows, dim),
                kets[:, None].expand(*grid, ket_rows, dim),
                bras.new_zeros(*grid, 1, dim),
            ],
            dim=-2,
        )
        position = torch.arange(self.lead_length, device=device)[None, :]
        first_ket = bra_lengths[:, None]
        first_pad = (bra_lengths + ket_lengths)[:, None]
        is_ket = (position >= first_ket) & (position < first_pad)
        is_pad = position >= first_pad
        index = torch.where(is_ket, bra_rows + position - first_ket, position.expand(n_jobs, -1))
        index = torch.where(is_pad, torch.full_like(index, bra_rows + ket_rows), index)
        lead = source.gather(-2, index[:, None, None, :, None].expand(*grid, self.lead_length, dim))
        return lead, is_ket, is_pad

    def _wick_blocks(
        self, lead: torch.Tensor, is_ket: torch.Tensor, contraction: torch.Tensor, modes: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The three blocks of the Wick matrix over ``[lead | E]``, without the pad blocks.

        :param lead: the ``(J, Nb, Nk, m, D)`` lead factors.
        :param is_ket: the ``(J, m)`` mask of the ket positions.
        :param contraction: the contraction matrix ``(D, D)``.
        :param modes: the ascending observable modes ``(K,)``.
        :return: the antisymmetric ``(J, Nb, Nk, m, m)`` lead block, the ``(J, Nb, Nk, m, K)`` lead-to-mode block and
            the antisymmetric ``(K, K)`` mode block.
        :rtype: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        """
        modes = modes.to(lead.device)
        lead_contracted = lead @ contraction
        upper = torch.triu(lead_contracted @ lead.transpose(-1, -2), diagonal=1)
        lead_block = upper - upper.transpose(-1, -2)
        before = lead_contracted.index_select(-1, modes)
        after = lead @ contraction.index_select(0, modes).transpose(0, 1)
        mode_block = torch.where(is_ket[:, None, None, :, None], -after, before)
        modes_upper = torch.triu(contraction.index_select(0, modes).index_select(1, modes), diagonal=1)
        return lead_block, mode_block, modes_upper - modes_upper.transpose(-1, -2)

    def _pad_blocks(self, is_pad: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The ``[[0, 1], [-1, 0]]`` blocks that couple the pad positions of every job two by two.

        :param is_pad: the ``(J, m)`` mask of the pad positions (a suffix of even length for every job).
        :param dtype: the dtype of the masters.
        :return: the antisymmetric ``(J, m, m)`` pad couplings.
        :rtype: torch.Tensor
        """
        n_jobs, length = is_pad.shape
        device = is_pad.device
        rank = torch.cumsum(is_pad.to(torch.long), dim=-1) - 1
        first_of_pair = is_pad & (rank % 2 == 0)
        upper = torch.zeros((n_jobs, length, length), dtype=dtype, device=device)
        jobs, positions = first_of_pair.nonzero(as_tuple=True)
        upper[jobs, positions, positions + 1] = 1.0
        return upper - upper.transpose(-1, -2)
