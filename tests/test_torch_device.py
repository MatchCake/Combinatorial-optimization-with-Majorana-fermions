import pytest
import torch

from majorana_optimization.torch_device import seeded_randn, seeded_randn_leading_columns


class TestSeededRandnLeadingColumns:
    """The chunked draw must start every restart exactly where the full ``N x N`` draw did."""

    @pytest.mark.parametrize(
        "n_rows, n_columns",
        [(4, 4), (5, 5), (7, 7), (13, 13), (16, 16), (17, 17), (100, 100), (1001, 1001), (64, 10), (10, 64), (33, 7)],
    )
    @pytest.mark.parametrize("chunk_elements", [16, 1000, 1 << 22])
    @pytest.mark.parametrize("seed", [0, 7001])
    def test_the_chunked_draw_is_the_full_draw_sliced(
        self, n_rows: int, n_columns: int, chunk_elements: int, seed: int
    ) -> None:
        n_kept = max(1, n_columns // 2)
        expected = seeded_randn(n_rows, n_columns, seed=seed, dtype=torch.float64)[:, :n_kept]
        drawn = seeded_randn_leading_columns(
            n_rows, n_columns, n_kept, seed=seed, dtype=torch.float64, chunk_elements=chunk_elements
        )
        assert torch.equal(drawn, expected)

    @pytest.mark.parametrize("n_rows, n_columns", [(17, 17), (100, 100), (33, 7)])
    def test_the_generator_ends_where_the_full_draw_leaves_it(self, n_rows: int, n_columns: int) -> None:
        seeded_randn(n_rows, n_columns, seed=3, dtype=torch.float64)
        after_full = torch.randn(8, dtype=torch.float64)
        seeded_randn_leading_columns(n_rows, n_columns, 2, seed=3, dtype=torch.float64, chunk_elements=16)
        after_chunked = torch.randn(8, dtype=torch.float64)
        assert torch.equal(after_full, after_chunked)

    def test_the_result_is_a_contiguous_host_tensor_of_the_kept_width(self) -> None:
        drawn = seeded_randn_leading_columns(40, 40, 20, seed=0, dtype=torch.float64, chunk_elements=64)
        assert drawn.shape == (40, 20)
        assert drawn.is_contiguous()
        assert drawn.device.type == "cpu"
        assert drawn.dtype == torch.float64
