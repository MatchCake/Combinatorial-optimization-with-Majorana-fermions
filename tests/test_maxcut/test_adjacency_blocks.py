import pytest
import torch

from majorana_optimization.maxcut.adjacency_blocks import AdjacencyBlocks


def _symmetric(n_nodes: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    upper = torch.triu(torch.rand(n_nodes, n_nodes, dtype=torch.float64, generator=generator), 1)
    return upper + upper.T


class TestAdjacencyBlocks:
    @pytest.mark.parametrize("n_nodes, block", [(1, 1), (5, 2), (8, 8), (9, 4), (7, 100)])
    def test_the_upper_tiles_cover_every_entry_of_the_upper_triangle_once(self, n_nodes: int, block: int) -> None:
        coverage = torch.zeros(n_nodes, n_nodes, dtype=torch.int64)
        for rows, cols in AdjacencyBlocks.upper_tiles(n_nodes, block):
            assert rows.start <= cols.start
            coverage[rows, cols] += 1
        upper = torch.triu(torch.ones(n_nodes, n_nodes, dtype=torch.int64))
        assert torch.equal(torch.triu(coverage), upper)

    @pytest.mark.parametrize("block", [0, -3, 2.5, True])
    def test_a_block_size_that_is_not_a_positive_integer_is_refused(self, block: object) -> None:
        with pytest.raises(ValueError):
            AdjacencyBlocks.upper_tiles(10, block)

    def test_wrap_passes_a_provider_through_and_wraps_a_tensor(self) -> None:
        adjacency = _symmetric(6, 0)
        provider = AdjacencyBlocks(adjacency)
        assert AdjacencyBlocks.wrap(provider) is provider
        wrapped = AdjacencyBlocks.wrap(adjacency)
        assert torch.equal(wrapped(slice(0, 6), slice(0, 6)), adjacency)

    def test_a_tile_is_a_view_of_the_resident_matrix(self) -> None:
        adjacency = _symmetric(10, 1)
        tile = AdjacencyBlocks(adjacency)(slice(2, 5), slice(4, 9))
        assert torch.equal(tile, adjacency[2:5, 4:9])
        assert tile.data_ptr() == adjacency[2:5, 4:9].data_ptr()

    def test_an_asymmetric_or_nan_adjacency_is_refused(self) -> None:
        asymmetric = _symmetric(12, 2)
        asymmetric[3, 9] += 1e-12
        with pytest.raises(ValueError, match="symmetric"):
            AdjacencyBlocks(asymmetric)
        with_nan = _symmetric(12, 3)
        with_nan[4, 4] = float("nan")
        with pytest.raises(ValueError, match="symmetric"):
            AdjacencyBlocks(with_nan)
        AdjacencyBlocks(asymmetric, check_symmetric=False)

    def test_a_differentiable_or_non_square_adjacency_is_refused(self) -> None:
        with pytest.raises(ValueError, match="gradient"):
            AdjacencyBlocks(_symmetric(4, 4).requires_grad_(True))
        with pytest.raises(ValueError, match="square"):
            AdjacencyBlocks(torch.zeros(3, 4, dtype=torch.float64))

    @pytest.mark.parametrize("block", [1, 3, 8, 64])
    @pytest.mark.parametrize("columns", [None, 1, 5])
    def test_matmul_from_the_upper_triangle_is_the_dense_product(self, block: int, columns: object) -> None:
        n_nodes = 17
        adjacency = _symmetric(n_nodes, 5)
        generator = torch.Generator().manual_seed(6)
        shape = (n_nodes,) if columns is None else (n_nodes, columns)
        right = torch.randn(*shape, dtype=torch.float64, generator=generator)
        product = AdjacencyBlocks(adjacency).matmul(right, block)
        assert product.shape == right.shape
        torch.testing.assert_close(product, adjacency @ right, rtol=1e-12, atol=1e-12)

    def test_matmul_refuses_a_right_hand_side_of_the_wrong_height(self) -> None:
        with pytest.raises(ValueError, match="rows"):
            AdjacencyBlocks(_symmetric(5, 7)).matmul(torch.zeros(4, 2, dtype=torch.float64), 2)
