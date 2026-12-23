from typing import Tuple

import pytest
import torch

from majorana_optimization.maxcut.adjacency_blocks import AdjacencyBlocks
from majorana_optimization.maxcut.fused_symmetric_wick import FusedSymmetricWick
from majorana_optimization.maxcut.host_streamed_adjacency_blocks import HostStreamedAdjacencyBlocks
from majorana_optimization.orbital_sptm import orthonormal_orbitals


def _symmetric(n_nodes: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    upper = torch.triu(torch.rand(n_nodes, n_nodes, dtype=torch.float64, generator=generator), 1)
    return upper + upper.T


def _refill_under_a_pending_kernel(
    adjacency: torch.Tensor, sleep_cycles: int
) -> Tuple[bool, torch.Tensor, torch.Tensor]:
    """Free a block a queued kernel still reads, then have a fresh ring slot claim it: (reused?, kernel's output, tile)."""
    device = torch.device("cuda")
    n_nodes = adjacency.shape[0]
    provider = HostStreamedAdjacencyBlocks(adjacency, device)
    torch.cuda.synchronize()
    victim = torch.zeros(n_nodes * n_nodes, dtype=torch.float64, device=device)
    torch.cuda._sleep(sleep_cycles)
    result = victim + 1.0
    victim_address = victim.data_ptr()
    del victim
    provider.reset()
    provider.prefetch(slice(0, n_nodes), slice(0, n_nodes))
    tile = provider(slice(0, n_nodes), slice(0, n_nodes))
    return tile.data_ptr() == victim_address, result, tile


class TestHostStreamedAdjacencyBlocks:
    def test_a_cpu_target_hands_out_views_of_the_host_matrix(self) -> None:
        adjacency = _symmetric(9, 0)
        provider = HostStreamedAdjacencyBlocks(adjacency, "cpu")
        assert isinstance(provider, AdjacencyBlocks)
        provider.reset()
        provider.prefetch(slice(0, 4), slice(4, 9))
        tile = provider(slice(0, 4), slice(4, 9))
        assert tile.data_ptr() == adjacency[0:4, 4:9].data_ptr()
        assert provider.device == torch.device("cpu")

    def test_the_ring_must_be_at_least_double(self) -> None:
        with pytest.raises(ValueError, match="n_buffers"):
            HostStreamedAdjacencyBlocks(_symmetric(4, 1), "cpu", n_buffers=1)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="the streamed ring needs a CUDA device")
    def test_streamed_tiles_reproduce_the_resident_contraction_on_a_gpu(self) -> None:
        """The real ring, on a card: same energy, gradient and product as a resident W on the same device."""
        device = torch.device("cuda")
        adjacency = _symmetric(300, 2)
        generator = torch.Generator().manual_seed(3)
        orbitals = orthonormal_orbitals(torch.randn(300, 150, dtype=torch.float64, generator=generator)).to(device)
        streamed = HostStreamedAdjacencyBlocks(adjacency, device)
        resident = AdjacencyBlocks(adjacency.to(device))
        for block in (32, 77, 300):
            left = orbitals.clone().requires_grad_(True)
            FusedSymmetricWick.energy(streamed, left, block_size=block).backward()
            right = orbitals.clone().requires_grad_(True)
            FusedSymmetricWick.energy(resident, right, block_size=block).backward()
            torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
            sides = torch.randn(300, 7, dtype=torch.float64, device=device)
            torch.testing.assert_close(streamed.matmul(sides, block), resident.matmul(sides, block), rtol=0, atol=0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="the streamed ring needs a CUDA device")
    def test_a_fresh_buffer_is_not_filled_under_a_kernel_still_reading_its_memory(self) -> None:
        """The first fill of a slot waits for the compute stream: its block may be one a queued kernel still reads."""
        adjacency = _symmetric(512, 5)
        _refill_under_a_pending_kernel(adjacency, 1)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        recycled, result, tile = _refill_under_a_pending_kernel(adjacency, 200_000_000)
        assert recycled, "precondition: the ring must reuse the pending kernel's block"
        torch.testing.assert_close(result.cpu(), torch.ones(512 * 512, dtype=torch.float64), rtol=0, atol=0)
        torch.testing.assert_close(tile.cpu(), adjacency, rtol=0, atol=0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="the streamed ring needs a CUDA device")
    def test_a_pass_that_died_mid_loop_leaves_no_stale_tile_behind(self) -> None:
        """An announced-but-unclaimed tile from an aborted pass must never be served to the next pass."""
        device = torch.device("cuda")
        adjacency = _symmetric(64, 4)
        provider = HostStreamedAdjacencyBlocks(adjacency, device)
        provider.reset()
        provider.prefetch(slice(0, 32), slice(0, 32))
        provider(slice(0, 32), slice(0, 32))
        provider.prefetch(slice(0, 32), slice(32, 64))
        provider.reset()
        for rows, cols in AdjacencyBlocks.upper_tiles(64, 32):
            provider.prefetch(rows, cols)
            torch.testing.assert_close(provider(rows, cols).cpu(), adjacency[rows, cols], rtol=0, atol=0)
