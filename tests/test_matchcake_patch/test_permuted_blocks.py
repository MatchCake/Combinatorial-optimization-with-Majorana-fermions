import numpy as np
import pytest
import torch

pytest.importorskip("matchcake")

from majorana_optimization.graphs import DenseGraphInstance, SparseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch.permuted_blocks import PermutedBlocks  # noqa: E402
from tests.configs import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE  # noqa: E402

GRAPHS = {"dense": DenseGraphInstance, "sparse": SparseGraphInstance}


class TestPermutedBlocks:
    """The X, Y and Z blocks of a batch in per-matrix orders: the three gathers, and their gradient bit for bit."""

    @staticmethod
    def _batch(pairs=5, size=9, seed=0, device="cpu"):
        generator = torch.Generator().manual_seed(seed)
        matrices = torch.complex(
            torch.randn(pairs, size, size, generator=generator, dtype=torch.float64),
            torch.randn(pairs, size, size, generator=generator, dtype=torch.float64),
        )
        order = torch.stack([torch.randperm(size, generator=generator) for _ in range(pairs)])
        return matrices.to(device), order.to(device)

    @staticmethod
    def _gathers(matrices, order, split):
        rows = torch.arange(int(matrices.shape[0]), device=matrices.device)[:, None, None]
        first, rest = order[:, :split], order[:, split:]
        return (
            matrices[rows, first[:, :, None], first[:, None, :]],
            matrices[rows, first[:, :, None], rest[:, None, :]],
            matrices[rows, rest[:, :, None], rest[:, None, :]],
        )

    @classmethod
    def _gradients(cls, matrices, order, split, used, seed=1):
        """The matrices' gradient through PermutedBlocks and through the plain gathers, for the blocks in ``used``."""
        generator = torch.Generator().manual_seed(seed)
        gradients = []
        for permuted in (True, False):
            leaf = matrices.detach().clone().requires_grad_()
            blocks = PermutedBlocks.apply(leaf, order, split) if permuted else cls._gathers(leaf, order, split)
            generator.manual_seed(seed)
            loss = sum(
                torch.real(
                    (
                        block
                        * torch.complex(
                            torch.randn(block.shape, generator=generator, dtype=torch.float64),
                            torch.randn(block.shape, generator=generator, dtype=torch.float64),
                        ).to(block.device)
                    ).sum()
                )
                for index, block in enumerate(blocks)
                if index in used
            )
            gradients.append(torch.autograd.grad(loss, leaf)[0])
        return gradients

    @pytest.mark.parametrize("split", [0, 1, 4, 8, 9])
    def test_the_blocks_are_the_three_gathers(self, split):
        matrices, order = self._batch()
        for block, expected in zip(PermutedBlocks.apply(matrices, order, split), self._gathers(matrices, order, split)):
            assert block.shape == expected.shape
            assert torch.equal(block, expected)

    @pytest.mark.parametrize("split", [0, 1, 4, 8, 9])
    def test_the_gradient_is_the_gathers_bit_for_bit(self, split):
        matrices, order = self._batch(seed=2)
        permuted, plain = self._gradients(matrices, order, split, used={0, 1, 2})
        assert torch.equal(permuted, plain)

    @pytest.mark.parametrize("used", [{0}, {1}, {2}, {0, 2}, {1, 2}])
    def test_a_block_without_a_gradient_contributes_nothing(self, used):
        matrices, order = self._batch(seed=3)
        permuted, plain = self._gradients(matrices, order, 4, used=used)
        assert torch.equal(permuted, plain)

    def test_the_identity_order_with_the_whole_matrix_in_x_is_the_identity(self):
        matrices, _ = self._batch(seed=4)
        order = torch.arange(9).expand(5, 9).contiguous()
        x_block, y_block, z_block = PermutedBlocks.apply(matrices, order, 9)
        assert torch.equal(x_block, matrices)
        assert y_block.shape == (5, 9, 0) and z_block.shape == (5, 0, 0)

    def test_without_a_gradient_nothing_is_recorded(self):
        matrices, order = self._batch(seed=5)
        blocks = PermutedBlocks.apply(matrices, order, 3)
        assert not any(block.requires_grad for block in blocks)

    def test_an_empty_batch(self):
        matrices = torch.zeros((0, 6, 6), dtype=torch.complex128, requires_grad=True)
        order = torch.zeros((0, 6), dtype=torch.long)
        x_block, y_block, z_block = PermutedBlocks.apply(matrices, order, 2)
        assert x_block.shape == (0, 2, 2) and y_block.shape == (0, 2, 4) and z_block.shape == (0, 4, 4)
        (gradient,) = torch.autograd.grad(torch.real(x_block.sum() + y_block.sum() + z_block.sum()), matrices)
        assert gradient.shape == (0, 6, 6)

    @pytest.mark.parametrize(
        "order_shape, split",
        [((5, 8), 2), ((4, 9), 2), ((5, 9), -1), ((5, 9), 10)],
    )
    def test_a_mismatched_order_or_split_is_refused(self, order_shape, split):
        matrices, _ = self._batch()
        with pytest.raises(ValueError):
            PermutedBlocks.apply(matrices, torch.zeros(order_shape, dtype=torch.long), split)

    def test_double_backward_is_refused(self):
        matrices, order = self._batch(seed=6)
        leaf = matrices.clone().requires_grad_()
        x_block, _, _ = PermutedBlocks.apply(leaf, order, 4)
        with pytest.raises(RuntimeError, match="double backward"):
            torch.autograd.grad(torch.real(x_block.sum()), leaf, create_graph=True)

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    @pytest.mark.parametrize("graph", ["dense", "sparse"])
    def test_the_model_energy_and_gradient_are_unchanged_bit_for_bit(self, model_name, graph, monkeypatch):
        import majorana_optimization.models as models
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)
        calls = []
        original_apply = PermutedBlocks.apply

        def counted_apply(*args):
            calls.append(int(args[0].shape[0]))
            return original_apply(*args)

        monkeypatch.setattr(PermutedBlocks, "apply", counted_apply)
        adjacency = torch.as_tensor(GRAPHS[graph](n_nodes=6, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for permuted in (True, False):
            monkeypatch.setattr(MonomialStringEngine, "PERMUTED_BLOCKS", permuted)
            model = getattr(models, model_name)(
                chi_threshold=16, n_layers=2, n_iterations=1, random_state=0
            )
            model._set_parameters(adjacency)
            energy = model()
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
            results[permuted] = (energy.detach(), gradient)
            if permuted:
                assert calls, "the lead elimination never took the permuted blocks"
        assert torch.equal(results[True][0], results[False][0])
        assert torch.equal(results[True][1], results[False][1])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_the_model_energy_and_gradient_are_unchanged_on_cuda(self, model_name, monkeypatch):  # pragma: no cover
        import majorana_optimization.models as models
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        calls = []
        original_apply = PermutedBlocks.apply

        def counted_apply(*args):
            calls.append(int(args[0].shape[0]))
            return original_apply(*args)

        monkeypatch.setattr(PermutedBlocks, "apply", counted_apply)
        adjacency = torch.as_tensor(GRAPHS["dense"](n_nodes=7, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for permuted in (True, False):
            monkeypatch.setattr(MonomialStringEngine, "PERMUTED_BLOCKS", permuted)
            model = getattr(models, model_name)(
                chi_threshold=16, n_layers=2, n_iterations=1, random_state=0
            )
            model.to(torch.device("cuda"))
            model._set_parameters(adjacency.cuda())
            energy = model()
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
            results[permuted] = (float(energy.detach()), gradient.detach().cpu().numpy())
            if permuted:
                assert calls, "the lead elimination never took the permuted blocks"
        assert results[True][0] == pytest.approx(results[False][0], rel=RELATIVE_TOLERANCE, abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(
            results[True][1], results[False][1], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("split", [0, 3, 120, 226])
    def test_the_gradient_is_the_gathers_on_cuda(self, split):  # pragma: no cover
        matrices, order = self._batch(pairs=64, size=266, seed=7, device="cuda")
        for block, expected in zip(PermutedBlocks.apply(matrices, order, split), self._gathers(matrices, order, split)):
            assert torch.equal(block, expected)
        permuted, plain = self._gradients(matrices, order, split, used={0, 1, 2})
        assert torch.equal(permuted, plain)
