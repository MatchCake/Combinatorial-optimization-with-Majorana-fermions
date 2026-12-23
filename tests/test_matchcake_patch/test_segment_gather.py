import numpy as np
import pytest
import torch

from majorana_optimization.matchcake_patch.segment_gather import SegmentGather
from tests.configs import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE


class TestSegmentGather:
    """Row gathers from one table as separate tensors: the slices of one index_select, and one scatter back."""

    @staticmethod
    def _table(rows=7, width=3, seed=0):
        generator = torch.Generator().manual_seed(seed)
        return torch.complex(
            torch.randn(rows, width, generator=generator, dtype=torch.float64),
            torch.randn(rows, width, generator=generator, dtype=torch.float64),
        )

    def test_every_segment_is_its_slice_of_the_gather(self):
        table = self._table()
        index = torch.as_tensor([3, 0, 6, 6, 1, 2, 5, 4], dtype=torch.long)
        counts = [3, 0, 4, 1]
        segments = SegmentGather.apply(table, index, counts)
        expected = table.index_select(0, index).split(counts)
        assert len(segments) == len(counts)
        for segment, want in zip(segments, expected):
            assert torch.equal(segment, want)
            assert segment.data_ptr() != table.data_ptr()

    def test_the_gradient_is_the_gathers(self):
        index = torch.as_tensor([3, 0, 6, 6, 1, 2, 5, 4], dtype=torch.long)
        counts = [3, 0, 4, 1]
        probes = [torch.randn(count, 3, dtype=torch.complex128) for count in counts]
        gradients = []
        for gathered in (True, False):
            table = self._table().requires_grad_()
            if gathered:
                segments = SegmentGather.apply(table, index, counts)
            else:
                segments = table.index_select(0, index).split(counts)
            loss = sum(torch.real((segment * probe).sum()) for segment, probe in zip(segments, probes))
            gradients.append(torch.autograd.grad(loss, table)[0])
        np.testing.assert_allclose(
            gradients[0].numpy(), gradients[1].numpy(), rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )

    def test_a_segment_without_a_gradient_contributes_nothing(self):
        table = self._table().requires_grad_()
        index = torch.as_tensor([1, 2, 3, 4], dtype=torch.long)
        segments = SegmentGather.apply(table, index, [2, 2])
        (gradient,) = torch.autograd.grad(torch.real(segments[1].sum()), table)
        expected = torch.zeros_like(gradient)
        expected[3:5] = 1.0
        assert torch.equal(gradient, expected)

    @pytest.mark.parametrize("counts", [[0], [0, 0, 0]])
    def test_empty_segments(self, counts):
        table = self._table()
        segments = SegmentGather.apply(table, torch.zeros(0, dtype=torch.long), counts)
        assert [tuple(segment.shape) for segment in segments] == [(0, 3)] * len(counts)
