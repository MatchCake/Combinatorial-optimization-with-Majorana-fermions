import numpy as np
import pytest
import torch

from majorana_optimization.matchcake_patch.branching_weight_update import BranchingWeightUpdate
from tests.configs import (
    ABSOLUTE_TOLERANCE,
    RELATIVE_TOLERANCE,
    WICK_REASSOCIATION_TOLERANCE,
)


def _random_inputs(chi, batch=(), seed=0, ratio_batch=None):
    generator = torch.Generator().manual_seed(seed)

    def complex_tensor(*shape):
        real = torch.randn(*shape, generator=generator, dtype=torch.float64)
        imaginary = torch.randn(*shape, generator=generator, dtype=torch.float64)
        return torch.complex(real, imaginary)

    weights = complex_tensor(chi, chi, *batch)
    ratio = complex_tensor(chi, chi, *(batch if ratio_batch is None else ratio_batch))
    theta = torch.rand((), generator=generator, dtype=torch.float64) * 3.0
    return weights, ratio, theta


def _factors(theta):
    alpha = torch.cos(theta / 2.0).to(torch.complex128)
    beta = (-1j * torch.sin(theta / 2.0)).to(torch.complex128)
    return alpha * alpha.conj(), alpha.conj() * beta, alpha * beta.conj(), beta * beta.conj()


def _dense_full(weights, ratio, factors):
    """The dense construction, the reference for BranchingWeightUpdate: the whole (2 chi)^2 matrix."""
    weighted_ratio = weights * ratio
    weights_block = weights * torch.ones_like(ratio)
    top = torch.cat([factors[0] * weights_block, factors[1] * weighted_ratio], dim=1)
    bottom = torch.cat([factors[2] * weighted_ratio, factors[3] * weights_block], dim=1)
    return torch.cat([top, bottom], dim=0)


def _dense(weights, ratio, factors, keep):
    """The dense construction, then the survivors."""
    return _dense_full(weights, ratio, factors)[keep][:, keep]


def _split(keep, chi):
    unchanged = torch.as_tensor([index for index in keep if index < chi], dtype=torch.long)
    flipped = torch.as_tensor([index - chi for index in keep if index >= chi], dtype=torch.long)
    return unchanged, flipped


class TestBranchingWeightUpdate:
    """The surviving children's weights of a branching event: the dense construction's entries bit for bit, its gradients
    to round-off, and a backward that keeps W and the two cross blocks of the ratios only.
    """

    @pytest.mark.parametrize(
        "chi, keep",
        [
            (5, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
            (6, [0, 2, 3, 7, 8, 11]),
            (4, [1, 2, 3]),
            (4, [4, 6, 7]),
            (3, [0, 3]),
        ],
    )
    def test_the_entries_are_the_dense_constructions(self, chi, keep):
        weights, ratio, theta = _random_inputs(chi)
        factors = _factors(theta)
        expected = _dense(weights, ratio, factors, keep)
        obtained = BranchingWeightUpdate.apply(weights, ratio, *factors, *_split(keep, chi))
        assert obtained.shape == expected.shape
        np.testing.assert_allclose(obtained.numpy(), expected.numpy(), rtol=0.0, atol=WICK_REASSOCIATION_TOLERANCE)

    @pytest.mark.parametrize("chi, keep", [(6, [0, 2, 3, 7, 8, 11]), (3, [0, 3]), (5, [1, 2, 9])])
    def test_a_survivor_set_is_the_slice_of_the_full_update_bit_for_bit(self, chi, keep):
        weights, ratio, theta = _random_inputs(chi, seed=13)
        factors = _factors(theta)
        everyone = torch.arange(chi)
        full = BranchingWeightUpdate.apply(weights, ratio, *factors, everyone, everyone)
        obtained = BranchingWeightUpdate.apply(weights, ratio, *factors, *_split(keep, chi))
        assert torch.equal(obtained, full[keep][:, keep])

    @pytest.mark.parametrize("chi, keep", [(5, list(range(10))), (6, [0, 2, 3, 7, 8, 11]), (4, [0, 1, 5])])
    def test_every_gradient_matches_the_dense_constructions(self, chi, keep):
        weights, ratio, theta = _random_inputs(chi, seed=3)
        probe = torch.randn(len(keep), len(keep), dtype=torch.complex128, generator=torch.Generator().manual_seed(9))
        gradients = {}
        for name in ("dense", "update"):
            leaves = [weights.clone().requires_grad_(), ratio.clone().requires_grad_(), theta.clone().requires_grad_()]
            factors = _factors(leaves[2])
            if name == "dense":
                output = _dense(leaves[0], leaves[1], factors, keep)
            else:
                output = BranchingWeightUpdate.apply(leaves[0], leaves[1], *factors, *_split(keep, chi))
            loss = torch.real((output * probe).sum())
            gradients[name] = torch.autograd.grad(loss, leaves)
        for got, want in zip(gradients["update"], gradients["dense"]):
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)

    def test_a_batch_axis_broadcasts_as_in_the_dense_construction(self):
        chi, keep = 4, [0, 2, 5, 7]
        weights, ratio, theta = _random_inputs(chi, batch=(1,), ratio_batch=(3,), seed=5)
        leaves = [weights.clone().requires_grad_(), ratio.clone().requires_grad_()]
        factors = _factors(theta)
        expected = _dense(leaves[0], leaves[1], factors, keep)
        obtained = BranchingWeightUpdate.apply(leaves[0], leaves[1], *factors, *_split(keep, chi))
        np.testing.assert_allclose(
            obtained.detach().numpy(), expected.detach().numpy(), rtol=0.0, atol=WICK_REASSOCIATION_TOLERANCE
        )
        want = torch.autograd.grad(torch.real(expected.sum()), leaves)
        got = torch.autograd.grad(torch.real(obtained.sum()), leaves)
        for got_gradient, want_gradient in zip(got, want):
            assert got_gradient.shape == want_gradient.shape
            np.testing.assert_allclose(
                got_gradient.numpy(), want_gradient.numpy(), rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
            )

    @pytest.mark.parametrize(
        "theta_shape, weights_batch, ratio_batch",
        [((1,), (), ()), ((3,), (1,), (3,)), ((1,), (1,), (3,)), ((2, 3), (1, 1), (2, 3))],
    )
    def test_a_factor_that_broadcasts_over_the_batch_has_the_dense_gradient(
        self, theta_shape, weights_batch, ratio_batch
    ):
        chi, keep = 4, [0, 2, 5, 7]
        weights, ratio, _ = _random_inputs(chi, batch=weights_batch, ratio_batch=ratio_batch, seed=17)
        thetas = torch.rand(theta_shape, generator=torch.Generator().manual_seed(4), dtype=torch.float64) * 3.0
        gradients = {}
        for name in ("dense", "update"):
            leaves = [weights.clone().requires_grad_(), ratio.clone().requires_grad_(), thetas.clone().requires_grad_()]
            factors = _factors(leaves[2])
            if name == "dense":
                output = _dense(leaves[0], leaves[1], factors, keep)
            else:
                output = BranchingWeightUpdate.apply(leaves[0], leaves[1], *factors, *_split(keep, chi))
            probe = torch.linspace(0.5, 1.5, output.numel(), dtype=torch.float64).reshape(output.shape)
            gradients[name] = torch.autograd.grad(torch.real((output * probe).sum()), leaves)
        for got, want in zip(gradients["update"], gradients["dense"]):
            assert got.shape == want.shape
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)

    def test_a_side_with_no_survivor_is_an_empty_block(self):
        chi = 3
        weights, ratio, theta = _random_inputs(chi, seed=7)
        factors = _factors(theta)
        for keep in ([0, 1, 2], [3, 4, 5]):
            obtained = BranchingWeightUpdate.apply(weights, ratio, *factors, *_split(keep, chi))
            expected = _dense(weights, ratio, factors, keep)
            np.testing.assert_allclose(obtained.numpy(), expected.numpy(), rtol=0.0, atol=WICK_REASSOCIATION_TOLERANCE)

    def test_the_backward_keeps_the_weights_and_the_cross_blocks_only(self):
        chi, keep = 8, [0, 1, 2, 3, 8, 9, 10, 11]
        weights, ratio, theta = _random_inputs(chi, seed=11)
        weights.requires_grad_()
        ratio.requires_grad_()
        saved = []

        def pack(tensor):
            saved.append(tensor.numel() * tensor.element_size())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            BranchingWeightUpdate.apply(weights, ratio, *_factors(theta), *_split(keep, chi))
        entry = weights.element_size()
        cross = 2 * 4 * 4
        assert sum(saved) <= (chi * chi + cross) * entry + 1024

    def test_a_factor_that_broadcast_into_the_matrix_axes_refuses_its_backward(self):
        weights = torch.ones((1, 1), dtype=torch.complex128, requires_grad=True)
        ratio = torch.zeros((1, 1), dtype=torch.complex128)
        theta = torch.tensor([0.8, 2.6, 1.4], dtype=torch.float64)
        factors = _factors(theta)
        index = torch.zeros(1, dtype=torch.long)
        obtained = BranchingWeightUpdate.apply(weights, ratio, *factors, index, index)
        assert torch.equal(obtained.detach(), _dense_full(weights, ratio, factors).detach())
        with pytest.raises(RuntimeError, match="batched angle"):
            torch.real(obtained.sum()).backward()
