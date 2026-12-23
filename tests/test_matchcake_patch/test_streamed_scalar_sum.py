import pytest
import torch

from majorana_optimization.matchcake_patch import StreamedScalarSum


def _blocks(x, w, z):
    """Three blocks of a real scalar mixing real and complex inputs, one input unused by block 2."""

    def block_value(block, leaves):
        x_leaf, w_leaf, z_leaf = leaves
        if block == 0:
            return ((x_leaf @ w_leaf) ** 2).sum()
        if block == 1:
            return (torch.abs(z_leaf * x_leaf[0]) ** 2).sum() + torch.real(z_leaf.sum() ** 2)
        return torch.sin(w_leaf).sum()

    return block_value


class TestStreamedScalarSum:
    """Gradient accumulated during the forward: same value and gradient as plain autograd."""

    @staticmethod
    def _inputs():
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(3, 4, dtype=torch.float64, generator=generator, requires_grad=True)
        w = torch.randn(4, 2, dtype=torch.float64, generator=generator, requires_grad=True)
        z = torch.randn(4, dtype=torch.complex128, generator=generator, requires_grad=True)
        return x, w, z

    def test_value_and_gradient_match_plain_autograd(self):
        x, w, z = self._inputs()
        block_value = _blocks(x, w, z)
        plain = sum(block_value(block, [x, w, z]) for block in range(3))
        expected = torch.autograd.grad(plain, [x, w, z])
        streamed = StreamedScalarSum.evaluate(block_value, 3, [x, w, z])
        assert float(streamed) == pytest.approx(float(plain), abs=1e-12)
        obtained = torch.autograd.grad(2.5 * streamed, [x, w, z])
        for got, want in zip(obtained, expected):
            torch.testing.assert_close(got, 2.5 * want, atol=1e-12, rtol=1e-12)

    def test_inputs_without_grad_are_constants(self):
        x, w, z = self._inputs()
        w = w.detach()
        block_value = _blocks(x, w, z)
        streamed = StreamedScalarSum.evaluate(block_value, 3, [x, w, z])
        plain = sum(block_value(block, [x, w, z]) for block in range(3))
        gx, gz = torch.autograd.grad(streamed, [x, z])
        ex, ez = torch.autograd.grad(plain, [x, z])
        torch.testing.assert_close(gx, ex)
        torch.testing.assert_close(gz, ez)

    def test_no_grad_takes_the_plain_path(self):
        x, w, z = self._inputs()
        with torch.no_grad():
            value = StreamedScalarSum.evaluate(_blocks(x, w, z), 3, [x, w, z])
        assert not value.requires_grad

    def test_zero_blocks_give_zero(self):
        x, w, z = self._inputs()
        value = StreamedScalarSum.evaluate(_blocks(x, w, z), 0, [x, w, z])
        assert float(value) == 0.0

    def test_the_graph_holds_no_block_intermediates(self):
        x, w, z = self._inputs()
        value = StreamedScalarSum.evaluate(_blocks(x, w, z), 3, [x, w, z])
        assert type(value.grad_fn).__name__ == "StreamedScalarSumBackward"
        assert all(type(node).__name__ == "AccumulateGrad" for node, _ in value.grad_fn.next_functions)

    @pytest.mark.parametrize("n_devices", [2, 3, 5])
    def test_a_placement_gives_the_same_value_and_gradient(self, n_devices):
        from majorana_optimization.matchcake_patch import BlockPlacement

        x, w, z = self._inputs()
        block_value = _blocks(x, w, z)
        single = StreamedScalarSum.evaluate(block_value, 3, [x, w, z])
        expected = torch.autograd.grad(single, [x, w, z])
        placement = BlockPlacement(["cpu"] * n_devices)
        placed = StreamedScalarSum.evaluate(block_value, 3, [x, w, z], placement=placement, costs=[3.0, 1.0, 2.0])
        assert float(placed) == pytest.approx(float(single), rel=1e-14)
        for got, want in zip(torch.autograd.grad(placed, [x, w, z]), expected):
            torch.testing.assert_close(got, want, atol=1e-13, rtol=1e-13)

    def test_a_placement_without_grad_sums_the_blocks(self):
        from majorana_optimization.matchcake_patch import BlockPlacement

        x, w, z = self._inputs()
        block_value = _blocks(x, w, z)
        with torch.no_grad():
            single = StreamedScalarSum.evaluate(block_value, 3, [x, w, z])
            placed = StreamedScalarSum.evaluate(block_value, 3, [x, w, z], placement=BlockPlacement(["cpu", "cpu"]))
        assert not placed.requires_grad
        assert float(placed) == pytest.approx(float(single), rel=1e-14)

    def test_a_placement_reports_the_worker_device_to_the_blocks(self):
        from majorana_optimization.matchcake_patch import BlockPlacement

        x, w, z = self._inputs()
        seen = []

        def block_value(block, leaves):
            seen.append(BlockPlacement.current_device())
            return (leaves[0] ** 2).sum()

        StreamedScalarSum.evaluate(block_value, 4, [x, w, z], placement=BlockPlacement(["cpu", "cpu"]))
        assert seen == [torch.device("cpu")] * 4


def _vector_blocks(x, w, z):
    """Three blocks of a real 2-vector; entry 1 of block 2 depends on no input, w feeds only entry 0."""

    def block_value(block, leaves):
        x_leaf, w_leaf, z_leaf = leaves
        if block == 0:
            return torch.stack([((x_leaf @ w_leaf) ** 2).sum(), (torch.abs(z_leaf) ** 2).sum() * x_leaf[0, 0]])
        if block == 1:
            return torch.stack([torch.real(z_leaf.sum() ** 2), torch.cos(x_leaf).sum()])
        return torch.stack([torch.sin(w_leaf).sum(), torch.zeros((), dtype=torch.float64)])

    return block_value


class TestStreamedVectorSum:
    """A short real vector of sums: each entry with the value and gradient of plain autograd."""

    @staticmethod
    def _inputs():
        return TestStreamedScalarSum._inputs()

    @pytest.mark.parametrize("weights", [(1.0, 0.0), (0.0, 1.0), (2.5, -0.75)])
    def test_every_entry_matches_plain_autograd(self, weights):
        x, w, z = self._inputs()
        block_value = _vector_blocks(x, w, z)
        plain = sum(block_value(block, [x, w, z]) for block in range(3))
        upstream = torch.tensor(weights, dtype=torch.float64)
        expected = torch.autograd.grad((upstream * plain).sum(), [x, w, z], allow_unused=True)
        streamed = StreamedScalarSum.evaluate(block_value, 3, [x, w, z], shape=(2,))
        assert streamed.shape == (2,)
        torch.testing.assert_close(streamed, plain.detach(), atol=1e-12, rtol=1e-12)
        obtained = torch.autograd.grad((upstream * streamed).sum(), [x, w, z], allow_unused=True)
        for got, want in zip(obtained, expected):
            if want is None:
                assert got is None or not got.any()
            else:
                torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)

    def test_a_ratio_of_the_entries_has_the_plain_gradient(self):
        x, w, z = self._inputs()
        block_value = _vector_blocks(x, w, z)
        plain = sum(block_value(block, [x, w, z]) for block in range(3))
        expected = torch.autograd.grad(plain[0] / plain[1], [x, w, z])
        streamed = StreamedScalarSum.evaluate(block_value, 3, [x, w, z], shape=(2,))
        obtained = torch.autograd.grad(streamed[0] / streamed[1], [x, w, z])
        for got, want in zip(obtained, expected):
            torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)

    def test_the_graph_is_differentiated_once_per_entry_over_one_forward(self):
        x, w, z = self._inputs()
        calls = []
        inner = _vector_blocks(x, w, z)

        def block_value(block, leaves):
            calls.append(block)
            return inner(block, leaves)

        StreamedScalarSum.evaluate(block_value, 3, [x, w, z], shape=(2,))
        assert calls == [0, 1, 2]

    @pytest.mark.parametrize("n_devices", [2, 3])
    def test_a_placement_gives_the_same_value_and_gradient(self, n_devices):
        from majorana_optimization.matchcake_patch import BlockPlacement

        x, w, z = self._inputs()
        block_value = _vector_blocks(x, w, z)
        upstream = torch.tensor([0.3, -1.7], dtype=torch.float64)
        single = StreamedScalarSum.evaluate(block_value, 3, [x, w, z], shape=(2,))
        expected = torch.autograd.grad((upstream * single).sum(), [x, w, z])
        placed = StreamedScalarSum.evaluate(
            block_value, 3, [x, w, z], placement=BlockPlacement(["cpu"] * n_devices), costs=[3.0, 1.0, 2.0], shape=(2,)
        )
        torch.testing.assert_close(placed, single, atol=1e-14, rtol=1e-14)
        for got, want in zip(torch.autograd.grad((upstream * placed).sum(), [x, w, z]), expected):
            torch.testing.assert_close(got, want, atol=1e-13, rtol=1e-13)

    def test_no_grad_and_zero_blocks_keep_the_shape(self):
        x, w, z = self._inputs()
        with torch.no_grad():
            value = StreamedScalarSum.evaluate(_vector_blocks(x, w, z), 3, [x, w, z], shape=(2,))
        assert value.shape == (2,) and not value.requires_grad
        assert StreamedScalarSum.evaluate(_vector_blocks(x, w, z), 0, [x, w, z], shape=(2,)).tolist() == [0.0, 0.0]

    def test_a_matrix_shape_is_refused(self):
        x, w, z = self._inputs()
        with pytest.raises(ValueError, match="scalars or vectors"):
            StreamedScalarSum.evaluate(_vector_blocks(x, w, z), 3, [x, w, z], shape=(2, 1))
