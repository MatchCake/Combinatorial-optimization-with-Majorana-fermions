from typing import List, Tuple

import numpy as np
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402

from majorana_optimization.matchcake_patch import PaddedLeadMaster  # noqa: E402
from majorana_optimization.matchcake_patch.complex_pfaffian import (  # noqa: E402
    signed_pfaffian_complex,
)
from tests.configs import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE  # noqa: E402


class TestPaddedLeadMaster:
    """String pairs of different lengths in one batch of masters: every term's Pfaffian is the one of its own sandwich
    ``[bra | e_S | ket]``, whatever the padding.
    """

    DIM = 10
    MODES = (1, 2, 3, 4, 6, 7)

    @staticmethod
    def _random(generator: torch.Generator, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, dtype=torch.complex128, generator=generator)

    def _batch(
        self, seed: int, lengths: List[Tuple[int, int]], n_bras: int = 2, n_kets: int = 3
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Random strings of the given ``(bra length, ket length)`` per job, zero-padded to common row counts."""
        generator = torch.Generator().manual_seed(seed)
        bra_rows = max(bra for bra, _ in lengths)
        ket_rows = max(ket for _, ket in lengths)
        bras = torch.zeros((len(lengths), n_bras, bra_rows, self.DIM), dtype=torch.complex128)
        kets = torch.zeros((len(lengths), n_kets, ket_rows, self.DIM), dtype=torch.complex128)
        for job, (bra, ket) in enumerate(lengths):
            bras[job, :, :bra] = self._random(generator, n_bras, bra, self.DIM)
            kets[job, :, :ket] = self._random(generator, n_kets, ket, self.DIM)
        contraction = self._random(generator, self.DIM, self.DIM)
        bra_lengths = torch.tensor([bra for bra, _ in lengths])
        ket_lengths = torch.tensor([ket for _, ket in lengths])
        return bras, kets, bra_lengths, ket_lengths, contraction

    def _reference(
        self,
        bras: torch.Tensor,
        kets: torch.Tensor,
        lengths: List[Tuple[int, int]],
        contraction: torch.Tensor,
        term: Tuple[int, ...],
    ) -> torch.Tensor:
        """The sandwich Pfaffians ``(J, Nb, Nk)`` of one term, each from the Wick matrix of its own factors."""
        eye = torch.eye(self.DIM, dtype=torch.complex128)
        observable = eye[list(term)] if term else eye[:0]
        values = torch.zeros((bras.shape[0], bras.shape[1], kets.shape[1]), dtype=torch.complex128)
        for job, (bra, ket) in enumerate(lengths):
            for first in range(bras.shape[1]):
                for second in range(kets.shape[1]):
                    factors = torch.cat([bras[job, first, :bra], observable, kets[job, second, :ket]])
                    upper = torch.triu(factors @ contraction @ factors.transpose(0, 1), diagonal=1)
                    values[job, first, second] = signed_pfaffian_complex(upper - upper.transpose(0, 1))
        return values

    def _term_pfaffians(self, master: PaddedLeadMaster, term: Tuple[int, ...]) -> torch.Tensor:
        """The same Pfaffians read off the padded masters: the lead, then the term's positions in ``E``."""
        lead = master.lead_length
        index = torch.tensor(list(range(lead)) + [lead + self.MODES.index(mode) for mode in term])
        values = signed_pfaffian_complex(master.matrix[..., index[:, None], index[None, :]])
        return values * master.odd_sign[:, None, None] if len(term) % 2 else values

    @pytest.mark.parametrize(
        "lengths, terms",
        [
            (
                [(2, 2), (4, 0), (0, 4), (1, 3), (3, 1), (1, 1), (2, 0), (0, 0)],
                [(), (1, 2), (3, 4), (1, 2, 3, 4), (2, 6), (1, 2, 6, 7)],
            ),
            ([(1, 2), (2, 1), (3, 0), (0, 3), (0, 1), (1, 0), (4, 1), (2, 3)], [(1,), (4,), (1, 2, 3), (2, 6, 7)]),
            ([(3, 3)], [(), (1, 2)]),
            ([(5, 1), (5, 1), (1, 5)], [(6, 7)]),
        ],
    )
    def test_every_term_is_the_pfaffian_of_its_own_sandwich(self, lengths, terms):
        bras, kets, bra_lengths, ket_lengths, contraction = self._batch(len(lengths), lengths)
        master = PaddedLeadMaster(bras, kets, bra_lengths, ket_lengths, contraction, torch.tensor(self.MODES))
        assert master.lead_length == max(bra + ket for bra, ket in lengths)
        assert master.matrix.shape[-1] == master.lead_length + len(self.MODES)
        np.testing.assert_allclose(
            (master.matrix + master.matrix.transpose(-1, -2)).abs().max().item(), 0.0, atol=ABSOLUTE_TOLERANCE
        )
        for term in terms:
            np.testing.assert_allclose(
                self._term_pfaffians(master, term).numpy(),
                self._reference(bras, kets, lengths, contraction, term).numpy(),
                rtol=RELATIVE_TOLERANCE,
                atol=ABSOLUTE_TOLERANCE,
            )

    def test_a_block_without_modes_is_the_padded_lead_alone(self):
        lengths = [(2, 2), (1, 1), (4, 0), (0, 2)]
        bras, kets, bra_lengths, ket_lengths, contraction = self._batch(5, lengths)
        master = PaddedLeadMaster(
            bras, kets, bra_lengths, ket_lengths, contraction, torch.zeros((0,), dtype=torch.long)
        )
        assert master.matrix.shape[-1] == 4
        np.testing.assert_allclose(
            signed_pfaffian_complex(master.matrix).numpy(),
            self._reference(bras, kets, lengths, contraction, ()).numpy(),
            rtol=RELATIVE_TOLERANCE,
            atol=ABSOLUTE_TOLERANCE,
        )

    def test_the_scale_ignores_the_pad_blocks(self):
        lengths = [(2, 2), (1, 1), (0, 0)]
        bras, kets, bra_lengths, ket_lengths, contraction = self._batch(7, lengths)
        master = PaddedLeadMaster(
            1e-3 * bras, 1e-3 * kets, bra_lengths, ket_lengths, 1e-3 * contraction, torch.tensor(self.MODES)
        )
        assert master.scale.shape == (3, 2, 3)
        assert float(master.scale.max()) < 1e-2, "a pad block (entries of one) must not set the scale"
        assert float(master.matrix.abs().max()) == 1.0, "the pads are there"

    def test_totals_of_both_parities_are_refused(self):
        bras, kets, bra_lengths, ket_lengths, contraction = self._batch(9, [(2, 2), (2, 1)])
        with pytest.raises(ValueError):
            PaddedLeadMaster(bras, kets, bra_lengths, ket_lengths, contraction, torch.tensor(self.MODES))

    def test_the_gradient_is_the_one_of_the_separate_sandwiches(self):
        lengths = [(2, 2), (4, 0), (1, 3), (1, 1)]
        bras, kets, bra_lengths, ket_lengths, contraction = self._batch(11, lengths, n_bras=1, n_kets=2)
        generator = torch.Generator().manual_seed(13)
        terms = [(), (1, 2), (2, 6), (3, 4, 6, 7)]
        weights = self._random(generator, len(terms), len(lengths), 1, 2)
        gradients = {}
        for route in ("padded", "reference"):
            leaves = [tensor.clone().requires_grad_(True) for tensor in (bras, kets, contraction)]
            if route == "padded":
                master = PaddedLeadMaster(
                    leaves[0], leaves[1], bra_lengths, ket_lengths, leaves[2], torch.tensor(self.MODES)
                )
                values = torch.stack([self._term_pfaffians(master, term) for term in terms])
            else:
                values = torch.stack(
                    [self._reference(leaves[0], leaves[1], lengths, leaves[2], term) for term in terms]
                )
            gradients[route] = torch.autograd.grad(torch.real((values * weights).sum()), leaves)
        for got, want in zip(gradients["padded"], gradients["reference"]):
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)
