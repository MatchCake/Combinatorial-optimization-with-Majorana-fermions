import pytest
import torch

from majorana_optimization.thin_qr_retraction import ThinQrRetraction


class TestThinQrRetraction:
    @pytest.mark.parametrize("rows, cols", [(5, 1), (3, 3), (40, 20), (64, 64), (257, 100)])
    def test_forward_is_the_thin_qr_and_the_gradient_matches_autograd(self, rows: int, cols: int) -> None:
        generator = torch.Generator().manual_seed(rows * cols)
        parameter = torch.randn(rows, cols, dtype=torch.float64, generator=generator)
        weights = torch.randn(rows, cols, dtype=torch.float64, generator=generator)
        reference = parameter.clone().requires_grad_(True)
        (torch.linalg.qr(reference, mode="reduced").Q * weights).sum().backward()
        lean = parameter.clone().requires_grad_(True)
        orbitals = ThinQrRetraction.orbitals(lean)
        (orbitals * weights).sum().backward()
        assert torch.equal(orbitals.detach(), torch.linalg.qr(parameter, mode="reduced").Q)
        torch.testing.assert_close(lean.grad, reference.grad, rtol=1e-12, atol=1e-12)

    def test_an_expanded_incoming_gradient_is_handled(self) -> None:
        """``Q.sum()`` hands the backward a stride-0 gradient, which cannot be written in place."""
        generator = torch.Generator().manual_seed(1)
        parameter = torch.randn(12, 5, dtype=torch.float64, generator=generator)
        reference = parameter.clone().requires_grad_(True)
        torch.linalg.qr(reference, mode="reduced").Q.sum().backward()
        lean = parameter.clone().requires_grad_(True)
        ThinQrRetraction.orbitals(lean).sum().backward()
        torch.testing.assert_close(lean.grad, reference.grad, rtol=1e-12, atol=1e-12)

    def test_a_retained_graph_can_be_backpropagated_twice(self) -> None:
        """Q and R are only read by the backward, so a second pass sees them intact."""
        generator = torch.Generator().manual_seed(2)
        parameter = torch.randn(10, 4, dtype=torch.float64, generator=generator, requires_grad=True)
        weights = torch.randn(10, 4, dtype=torch.float64, generator=generator)
        loss = (ThinQrRetraction.orbitals(parameter) * weights).sum()
        loss.backward(retain_graph=True)
        first = parameter.grad.clone()
        parameter.grad = None
        loss.backward()
        torch.testing.assert_close(parameter.grad, first, rtol=0, atol=0)

    def test_the_gradient_returns_on_the_parameter_s_device(self) -> None:
        parameter = torch.randn(8, 3, dtype=torch.float64, requires_grad=True)
        ThinQrRetraction.orbitals(parameter, torch.device("cpu")).sum().backward()
        assert parameter.grad.device == parameter.device

    def test_a_gradient_sink_takes_exactly_what_autograd_would_have_accumulated(self) -> None:
        """The backward copies dL/dX into the sink, in place, and leaves the parameter's ``.grad`` alone."""
        generator = torch.Generator().manual_seed(4)
        parameter = torch.randn(30, 12, dtype=torch.float64, generator=generator)
        weights = torch.randn(30, 12, dtype=torch.float64, generator=generator)
        reference = parameter.clone().requires_grad_(True)
        (ThinQrRetraction.orbitals(reference) * weights).sum().backward()
        sunk = parameter.clone().requires_grad_(True)
        sink = torch.full_like(parameter, float("nan"))
        address = sink.data_ptr()
        (ThinQrRetraction.orbitals(sunk, None, sink) * weights).sum().backward()
        assert sunk.grad is None
        assert sink.data_ptr() == address
        assert torch.equal(sink, reference.grad)

    def test_the_graph_lets_go_of_the_sink_once_it_is_written(self) -> None:
        """The caller frees its sink after the descent; a graph still referenced must not keep it alive."""
        import weakref

        parameter = torch.randn(10, 4, dtype=torch.float64, requires_grad=True)
        sink = torch.zeros_like(parameter)
        watcher = weakref.ref(sink)
        loss = ThinQrRetraction.orbitals(parameter, None, sink).sum()
        loss.backward()
        del sink
        assert watcher() is None
        assert loss.grad_fn is not None

    def test_a_second_backward_into_a_sink_is_refused_rather_than_overwritten(self) -> None:
        """``.grad`` would accumulate over a retained graph; the sink cannot, so it raises."""
        parameter = torch.randn(10, 4, dtype=torch.float64, requires_grad=True)
        sink = torch.zeros_like(parameter)
        loss = ThinQrRetraction.orbitals(parameter, None, sink).sum()
        loss.backward(retain_graph=True)
        first = sink.clone()
        with pytest.raises(RuntimeError, match="one backward per forward"):
            loss.backward()
        assert torch.equal(sink, first)

    def test_a_sink_that_does_not_match_the_parameter_is_refused(self) -> None:
        parameter = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
        for sink in (torch.zeros(3, 6, dtype=torch.float64), torch.zeros(6, 3, dtype=torch.float32)):
            with pytest.raises(ValueError, match="sink"):
                ThinQrRetraction.orbitals(parameter, None, sink)

    def test_a_wide_parameter_is_refused(self) -> None:
        with pytest.raises(ValueError, match="N >= k"):
            ThinQrRetraction.orbitals(torch.zeros(3, 5, dtype=torch.float64))
