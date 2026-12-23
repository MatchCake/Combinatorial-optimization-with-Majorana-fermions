import pytest
import torch
import torch_pfaffian

from majorana_optimization.matchcake_patch import KnownValuePfaffian, PivotedPfaffianGradient


class TestKnownValuePfaffian:
    """The known Pfaffian value, with the pivoted adjugate as its gradient."""

    @staticmethod
    def _antisymmetric(batch, n, seed, corank=0):
        generator = torch.Generator().manual_seed(seed)
        raw = torch.randn(batch, n, n, dtype=torch.complex128, generator=generator)
        matrix = raw - raw.transpose(-1, -2)
        if corank:
            basis = torch.linalg.qr(torch.randn(batch, n, n - corank, dtype=torch.complex128, generator=generator))[0]
            matrix = basis @ (basis.transpose(-1, -2) @ matrix @ basis) @ basis.transpose(-1, -2)
        return matrix

    @pytest.mark.parametrize("n, corank", [(2, 0), (6, 0), (12, 0), (8, 2), (10, 4)])
    def test_the_value_is_returned_and_the_gradient_is_the_pfaffian_gradient(self, n, corank):
        matrix = self._antisymmetric(4, n, seed=n + 10 * corank, corank=corank)
        weights = torch.randn(4, dtype=torch.complex128, generator=torch.Generator().manual_seed(1))
        known = matrix.clone().requires_grad_(True)
        value = torch_pfaffian.pfaffian(matrix.detach(), sign=True)
        got = KnownValuePfaffian.apply(known, value)
        assert torch.equal(got.detach(), value)
        (got_gradient,) = torch.autograd.grad(torch.real((got * weights).sum()), [known])
        reference = matrix.clone().requires_grad_(True)
        want = PivotedPfaffianGradient.apply(reference)
        (want_gradient,) = torch.autograd.grad(torch.real((want * weights).sum()), [reference])
        torch.testing.assert_close(got_gradient, want_gradient, rtol=1e-8, atol=1e-10)

    def test_the_gradient_matches_finite_differences(self):
        matrix = self._antisymmetric(1, 8, seed=3)[0]
        known = matrix.clone().requires_grad_(True)
        value = KnownValuePfaffian.apply(known, torch_pfaffian.pfaffian(matrix, sign=True))
        (gradient,) = torch.autograd.grad(torch.real(value), [known])
        direction = self._antisymmetric(1, 8, seed=4)[0]
        step = 1e-6
        plus = torch_pfaffian.pfaffian(matrix + step * direction, sign=True)
        minus = torch_pfaffian.pfaffian(matrix - step * direction, sign=True)
        finite_difference = torch.real(plus - minus) / (2 * step)
        predicted = torch.real((gradient.conj() * direction).sum())
        assert float(predicted) == pytest.approx(float(finite_difference), rel=1e-6)

    def test_no_gradient_flows_into_the_value(self):
        matrix = self._antisymmetric(2, 4, seed=5).requires_grad_(True)
        value = torch_pfaffian.pfaffian(matrix.detach(), sign=True).requires_grad_(True)
        result = KnownValuePfaffian.apply(matrix, value)
        gradients = torch.autograd.grad(torch.real(result.sum()), [matrix, value], allow_unused=True)
        assert gradients[0] is not None and gradients[1] is None

    def test_an_empty_matrix_has_a_zero_gradient(self):
        matrix = torch.zeros((3, 0, 0), dtype=torch.complex128, requires_grad=True)
        result = KnownValuePfaffian.apply(matrix, torch.ones(3, dtype=torch.complex128))
        (gradient,) = torch.autograd.grad(torch.real(result.sum()), [matrix])
        assert gradient.shape == (3, 0, 0)

    def test_double_backward_is_refused(self):
        matrix = self._antisymmetric(1, 4, seed=6).requires_grad_(True)
        result = KnownValuePfaffian.apply(matrix, torch_pfaffian.pfaffian(matrix.detach(), sign=True))
        with pytest.raises(RuntimeError, match="double backward"):
            torch.autograd.grad(torch.real(result.sum()), [matrix], create_graph=True)

    def test_a_retained_graph_gives_the_same_gradient_twice(self):
        matrix = self._antisymmetric(3, 6, seed=7).requires_grad_(True)
        result = KnownValuePfaffian.apply(matrix, torch_pfaffian.pfaffian(matrix.detach(), sign=True))
        weights = torch.randn(3, dtype=torch.complex128, generator=torch.Generator().manual_seed(8))
        (first,) = torch.autograd.grad(torch.real((result * weights).sum()), [matrix], retain_graph=True)
        (second,) = torch.autograd.grad(torch.imag((result * weights).sum()), [matrix])
        reference = matrix.detach().clone().requires_grad_(True)
        plain = PivotedPfaffianGradient.apply(reference)
        (want_first,) = torch.autograd.grad(torch.real((plain * weights).sum()), [reference], retain_graph=True)
        (want_second,) = torch.autograd.grad(torch.imag((plain * weights).sum()), [reference])
        torch.testing.assert_close(first, want_first, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(second, want_second, rtol=1e-10, atol=1e-12)
