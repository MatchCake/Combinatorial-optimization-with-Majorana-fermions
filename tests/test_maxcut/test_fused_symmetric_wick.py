import pytest
import torch

from majorana_optimization.maxcut.adjacency_blocks import AdjacencyBlocks
from majorana_optimization.maxcut.fused_symmetric_wick import FusedSymmetricWick
from majorana_optimization.maxcut.mean_field_max_cut import MeanFieldMaxCut
from majorana_optimization.orbital_sptm import orthonormal_orbitals


def _symmetric(n_nodes: int, seed: int, signed: bool = False) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    values = torch.rand(n_nodes, n_nodes, dtype=torch.float64, generator=generator)
    upper = torch.triu(values - 0.5 if signed else values, 1)
    return upper + upper.T


def _orbitals(n_nodes: int, filling: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return orthonormal_orbitals(torch.randn(n_nodes, filling, dtype=torch.float64, generator=generator))


class TestFusedSymmetricWick:
    @pytest.mark.parametrize("n_nodes, filling", [(1, 1), (2, 1), (6, 3), (17, 8), (23, 11), (40, 1), (12, 12)])
    @pytest.mark.parametrize("block", [1, 4, 7, 100])
    def test_energy_and_gradient_match_the_dense_contraction(self, n_nodes: int, filling: int, block: int) -> None:
        """Same energy and dE/dC as the dense Wick contraction, to rounding, for tiles that do and do not divide N."""
        adjacency = _symmetric(n_nodes, n_nodes, signed=True)
        base = _orbitals(n_nodes, filling, block)
        dense = base.clone().requires_grad_(True)
        dense_energy = MeanFieldMaxCut.wick_energy(adjacency, dense)
        dense_energy.backward()
        fused = base.clone().requires_grad_(True)
        fused_energy = FusedSymmetricWick.energy(adjacency, fused, block_size=block)
        fused_energy.backward()
        torch.testing.assert_close(fused_energy, dense_energy.detach(), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(fused.grad, dense.grad, rtol=1e-11, atol=1e-11)

    def test_a_nonzero_diagonal_adjacency_matches_the_dense_contraction(self) -> None:
        """Both contractions keep the i = j terms W_ii m_i^2 and W_ii D_ii^2; a MaxCut W only has a zero diagonal."""
        adjacency = _symmetric(14, 11) + torch.diag(torch.linspace(0.5, 2.0, 14, dtype=torch.float64))
        base = _orbitals(14, 6, 12)
        dense = base.clone().requires_grad_(True)
        dense_energy = MeanFieldMaxCut.wick_energy(adjacency, dense)
        dense_energy.backward()
        fused = base.clone().requires_grad_(True)
        fused_energy = FusedSymmetricWick.energy(adjacency, fused, block_size=5)
        fused_energy.backward()
        torch.testing.assert_close(fused_energy, dense_energy.detach(), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(fused.grad, dense.grad, rtol=1e-11, atol=1e-11)

    def test_gradcheck_through_the_thin_qr(self) -> None:
        adjacency = _symmetric(9, 1)
        generator = torch.Generator().manual_seed(2)
        parameter = torch.randn(9, 4, dtype=torch.float64, generator=generator, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda x: FusedSymmetricWick.energy(adjacency, orthonormal_orbitals(x), block_size=3), (parameter,)
        )

    def test_the_value_under_no_grad_matches_the_differentiable_one(self) -> None:
        adjacency = _symmetric(20, 3)
        orbitals = _orbitals(20, 10, 4)
        with torch.no_grad():
            value = FusedSymmetricWick.energy(adjacency, orbitals, block_size=6)
        differentiable = FusedSymmetricWick.energy(adjacency, orbitals.clone().requires_grad_(True), block_size=6)
        assert value.grad_fn is None
        torch.testing.assert_close(value, differentiable.detach(), rtol=0, atol=0)

    def test_the_in_place_backward_gives_the_same_gradient_and_refuses_a_second_pass(self) -> None:
        adjacency = _symmetric(15, 5)
        base = _orbitals(15, 7, 6)
        reference = base.clone().requires_grad_(True)
        (3.0 * FusedSymmetricWick.energy(adjacency, reference, block_size=4)).backward()
        lean = base.clone().requires_grad_(True)
        energy = 3.0 * FusedSymmetricWick.energy(adjacency, lean, block_size=4, inplace_backward=True)
        energy.backward(retain_graph=True)
        torch.testing.assert_close(lean.grad, reference.grad, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="second backward"):
            energy.backward()

    def test_a_block_provider_is_accepted_in_place_of_the_tensor(self) -> None:
        adjacency = _symmetric(11, 7)
        orbitals = _orbitals(11, 5, 8)
        with torch.no_grad():
            from_tensor = FusedSymmetricWick.energy(adjacency, orbitals, block_size=4)
            from_provider = FusedSymmetricWick.energy(AdjacencyBlocks(adjacency), orbitals, block_size=4)
        torch.testing.assert_close(from_provider, from_tensor, rtol=0, atol=0)

    def test_mismatched_sizes_and_bad_block_sizes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="nodes"):
            FusedSymmetricWick.energy(_symmetric(5, 9), _orbitals(6, 3, 9))
        with pytest.raises(ValueError, match="block_size"):
            FusedSymmetricWick.energy(_symmetric(5, 9), _orbitals(5, 2, 9), block_size=0)
