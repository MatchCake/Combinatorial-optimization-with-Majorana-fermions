import numpy as np
import pytest
import torch
import torch_pfaffian

from majorana_optimization.matchcake_patch import MonomialStringEngine, PivotedPfaffianGradient
from majorana_optimization.matchcake_patch.complex_pfaffian import signed_pfaffian_complex
from majorana_optimization.models.saved_tensor_offload import SavedTensorOffload
from tests.configs import ABSOLUTE_TOLERANCE, LOOSE_TOLERANCE


def _skew(batch: int, n: int, seed: int, corank: int = 0) -> torch.Tensor:
    """Random complex antisymmetric matrices, of the given corank when it is positive."""
    generator = torch.Generator().manual_seed(seed)
    if corank:
        rank = n - corank
        factors = torch.randn(batch, n, rank, dtype=torch.complex128, generator=generator)
        core = torch.randn(batch, rank, rank, dtype=torch.complex128, generator=generator)
        return factors @ (core - core.transpose(-1, -2)) @ factors.transpose(-1, -2)
    raw = torch.randn(batch, n, n, dtype=torch.complex128, generator=generator)
    return raw - raw.transpose(-1, -2)


def _torch_pfaffian_gradient(matrix: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    leaf = matrix.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(torch.real((torch_pfaffian.pfaffian(leaf, sign=True) * weights).sum()), [leaf])
    return gradient


class TestPivotedPfaffianGradient:
    """The exact Pfaffian backward from a complete-pivoting elimination, against TorchPfaffian's exact one."""

    @staticmethod
    def _structured_matrices(n: int, seed: int) -> dict:
        """Complex antisymmetric matrices with exact ties, exact zero blocks and exact rank deficiency."""
        generator = torch.Generator().manual_seed(seed)
        upper = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)

        def skew(raw: torch.Tensor) -> torch.Tensor:
            raw = raw.to(torch.complex128) * upper
            return raw - raw.transpose(-1, -2)

        units = torch.tensor([1.0, -1.0, 1.0j, -1.0j], dtype=torch.complex128)[
            torch.randint(0, 4, (n, n), generator=generator)
        ]
        sparse = (torch.rand(n, n, generator=generator) < 0.3) * torch.randint(-2, 3, (n, n), generator=generator)
        phases = torch.exp(1.0j * torch.randint(0, 8, (n, n), generator=generator).to(torch.float64) * (np.pi / 4))
        duplicated = _skew(1, n, seed + 1)[0]
        duplicated[1, :] = duplicated[0, :]
        duplicated[:, 1] = -duplicated[1, :]
        duplicated[0, 1] = duplicated[1, 0] = duplicated[1, 1] = 0.0
        blocks = torch.zeros(n, n, dtype=torch.complex128)
        for block in range(n // 2):
            value = (1.0 + block) * (1.0, 1.0j, 0.0, -1.0)[block % 4]
            blocks[2 * block, 2 * block + 1], blocks[2 * block + 1, 2 * block] = value, -value
        permutation = torch.randperm(n, generator=generator)
        return {
            "units": skew(units),
            "all ones": skew(torch.ones(n, n)),
            "sparse": skew(sparse),
            "equal moduli": skew(phases),
            "duplicated row": duplicated,
            "permuted blocks": blocks[permutation][:, permutation],
        }

    @staticmethod
    def _minor_adjugate(matrix: torch.Tensor) -> torch.Tensor:
        """``adj[i, j] = (-1)^(i + j) Pf(A without rows and columns i and j)`` for ``i < j``, from TorchPfaffian."""
        n = int(matrix.shape[-1])
        adjugate = torch.zeros_like(matrix)
        for first in range(n):
            for second in range(first + 1, n):
                keep = [index for index in range(n) if index not in (first, second)]
                minor = (
                    torch_pfaffian.pfaffian(matrix[keep][:, keep], sign=True)
                    if keep
                    else torch.ones((), dtype=matrix.dtype)
                )
                adjugate[first, second] = (-1) ** (first + second) * minor
                adjugate[second, first] = -adjugate[first, second]
        return adjugate

    @pytest.mark.parametrize("n", [2, 4, 6, 10, 16])
    @pytest.mark.parametrize("corank", [0, 2])
    def test_the_adjugate_is_exact(self, n, corank):
        if corank >= n:
            pytest.skip("no such corank")
        matrix = _skew(6, n, 7 * n + corank, corank)
        expected = 2.0 * _torch_pfaffian_gradient(matrix, torch.ones(6, dtype=torch.complex128)).conj().transpose(
            -1, -2
        )
        obtained = PivotedPfaffianGradient.adjugate(matrix)
        scale = float(expected.abs().max())
        assert float((obtained - expected).abs().max()) <= 1e-12 * scale

    def test_the_adjugate_vanishes_at_corank_four(self):
        matrix = _skew(4, 10, 3, corank=4)
        scale = float(_skew(4, 10, 3, corank=2).abs().max()) ** 4
        assert float(PivotedPfaffianGradient.adjugate(matrix).abs().max()) <= 1e-10 * scale

    def test_the_gradient_matches_torch_pfaffian_and_finite_differences(self):
        matrix = _skew(3, 8, 11, corank=2)
        weights = torch.tensor([0.7 - 0.4j, -1.1 + 0.2j, 0.3 + 0.9j], dtype=torch.complex128)
        leaf = matrix.clone().requires_grad_(True)
        value = torch.real((PivotedPfaffianGradient.apply(leaf) * weights).sum())
        (gradient,) = torch.autograd.grad(value, [leaf])
        torch.testing.assert_close(gradient, _torch_pfaffian_gradient(matrix, weights), rtol=1e-10, atol=1e-12)
        step = 1e-7
        for batch, row, column in [(0, 0, 3), (1, 2, 5), (2, 6, 7)]:
            for direction in (1.0, 1j):
                bump = torch.zeros_like(matrix)
                bump[batch, row, column] = direction * step
                bump[batch, column, row] = -direction * step
                with torch.no_grad():
                    plus = torch.real((torch_pfaffian.pfaffian(matrix + bump, sign=True) * weights).sum())
                    minus = torch.real((torch_pfaffian.pfaffian(matrix - bump, sign=True) * weights).sum())
                finite = float((plus - minus) / (2 * step))
                analytic = float(2 * torch.real(gradient[batch, row, column].conj() * direction))
                assert finite == pytest.approx(analytic, rel=1e-5, abs=1e-6)

    @pytest.mark.parametrize("ratio", [0.0, 10.0, 1e9])
    def test_the_hybrid_adjugate_is_exact_whichever_elements_take_the_inverse(self, ratio, monkeypatch):
        """Scale 0: every element by the inverse where it exists; 1e9: every element by the elimination."""
        monkeypatch.setattr(PivotedPfaffianGradient, "INVERSE_PIVOT_RATIO_SCALE", ratio)
        regular, singular = _skew(3, 8, 21), _skew(3, 8, 22, corank=2)
        matrix = torch.cat([regular, singular]).reshape(2, 3, 8, 8)
        value = torch_pfaffian.pfaffian(matrix, sign=True)
        expected = PivotedPfaffianGradient.adjugate(matrix)
        obtained = PivotedPfaffianGradient.hybrid_adjugate(matrix, value)
        assert torch.isfinite(obtained).all()
        if ratio == 0.0:
            torch.testing.assert_close(obtained[0], expected[0], rtol=1e-10, atol=1e-12)
        else:
            scale = float(expected.abs().max())
            assert float((obtained - expected).abs().max()) <= 1e-10 * scale

    @pytest.mark.parametrize("forward_elimination", [False, True])
    def test_the_forward_is_torch_pfaffians(self, forward_elimination, monkeypatch):
        monkeypatch.setattr(PivotedPfaffianGradient, "FORWARD_ELIMINATION", forward_elimination)
        matrix = _skew(5, 6, 2)
        obtained, expected = PivotedPfaffianGradient.apply(matrix), torch_pfaffian.pfaffian(matrix, sign=True)
        if forward_elimination:
            torch.testing.assert_close(obtained, expected, rtol=1e-12, atol=1e-13)
        else:
            assert torch.equal(obtained, expected)

    @pytest.mark.parametrize("forward_elimination", [False, True])
    def test_a_zero_upstream_gradient_skips_the_adjugate(self, forward_elimination, monkeypatch):
        monkeypatch.setattr(PivotedPfaffianGradient, "FORWARD_ELIMINATION", forward_elimination)
        monkeypatch.delenv("MAJORANA_PFAFFIAN_CACHE_ADJUGATE", raising=False)
        calls = []
        name = "_eliminated_adjugate" if forward_elimination else "hybrid_adjugate"
        original = getattr(PivotedPfaffianGradient, name)

        def spy(*args):
            calls.append(1)
            return original(*args)

        monkeypatch.setattr(PivotedPfaffianGradient, name, staticmethod(spy))
        leaf = _skew(3, 6, 9).requires_grad_(True)
        values = PivotedPfaffianGradient.apply(leaf)
        (zero,) = torch.autograd.grad(torch.real(0.0 * values.sum()), [leaf], retain_graph=True)
        assert not calls and not zero.any()
        weights = torch.randn(3, dtype=torch.complex128, generator=torch.Generator().manual_seed(4))
        (first,) = torch.autograd.grad(torch.real((values * weights).sum()), [leaf], retain_graph=True)
        (second,) = torch.autograd.grad(torch.imag((values * weights).sum()), [leaf])
        assert len(calls) == 1, "a retained graph's second backward reuses the adjugate"
        torch.testing.assert_close(first, _torch_pfaffian_gradient(leaf.detach(), weights), rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(
            second, _torch_pfaffian_gradient(leaf.detach(), -1j * weights), rtol=1e-8, atol=1e-10
        )

    @pytest.mark.parametrize("forward_elimination", [False, True])
    def test_without_the_cache_a_retained_graph_recomputes_the_adjugate_and_keeps_none(
        self, forward_elimination, monkeypatch
    ):
        monkeypatch.setattr(PivotedPfaffianGradient, "FORWARD_ELIMINATION", forward_elimination)
        monkeypatch.setenv("MAJORANA_PFAFFIAN_CACHE_ADJUGATE", "0")
        calls = []
        name = "_eliminated_adjugate" if forward_elimination else "hybrid_adjugate"
        original = getattr(PivotedPfaffianGradient, name)

        def spy(*args):
            calls.append(1)
            return original(*args)

        monkeypatch.setattr(PivotedPfaffianGradient, name, staticmethod(spy))
        leaf = _skew(3, 6, 9).requires_grad_(True)
        values = PivotedPfaffianGradient.apply(leaf)
        weights = torch.randn(3, dtype=torch.complex128, generator=torch.Generator().manual_seed(4))
        (first,) = torch.autograd.grad(torch.real((values * weights).sum()), [leaf], retain_graph=True)
        assert getattr(values.grad_fn, "adjugate", None) is None, "the context keeps no adjugate"
        (second,) = torch.autograd.grad(torch.imag((values * weights).sum()), [leaf])
        assert len(calls) == 2
        torch.testing.assert_close(first, _torch_pfaffian_gradient(leaf.detach(), weights), rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(
            second, _torch_pfaffian_gradient(leaf.detach(), -1j * weights), rtol=1e-8, atol=1e-10
        )

    def test_the_cache_and_chunk_settings_read_the_environment(self, monkeypatch):
        monkeypatch.delenv("MAJORANA_PFAFFIAN_CACHE_ADJUGATE", raising=False)
        monkeypatch.delenv("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK", raising=False)
        assert PivotedPfaffianGradient.cache_adjugate() is PivotedPfaffianGradient.CACHE_ADJUGATE
        assert PivotedPfaffianGradient.adjugate_chunk() == PivotedPfaffianGradient.ADJUGATE_CHUNK
        for word, expected in (("0", False), ("off", False), (" No ", False), ("1", True), ("ON", True)):
            monkeypatch.setenv("MAJORANA_PFAFFIAN_CACHE_ADJUGATE", word)
            assert PivotedPfaffianGradient.cache_adjugate() is expected, word
        monkeypatch.setenv("MAJORANA_PFAFFIAN_CACHE_ADJUGATE", "maybe")
        with pytest.warns(UserWarning, match="MAJORANA_PFAFFIAN_CACHE_ADJUGATE"):
            assert PivotedPfaffianGradient.cache_adjugate() is PivotedPfaffianGradient.CACHE_ADJUGATE
        for word, expected in (("0", 0), ("7", 7), (" 1024 ", 1024)):
            monkeypatch.setenv("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK", word)
            assert PivotedPfaffianGradient.adjugate_chunk() == expected, word
        for word in ("-3", "abc", "2.5"):
            monkeypatch.setenv("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK", word)
            with pytest.warns(UserWarning, match="MAJORANA_PFAFFIAN_ADJUGATE_CHUNK"):
                assert PivotedPfaffianGradient.adjugate_chunk() == PivotedPfaffianGradient.ADJUGATE_CHUNK, word

    @pytest.mark.parametrize("chunk", [1, 2, 5, 11, 12, 100])
    def test_a_chunked_hybrid_adjugate_equals_the_whole_batch(self, chunk, monkeypatch):
        parts = [_skew(4, 8, 31), _skew(3, 8, 32, corank=2), _skew(2, 8, 33, corank=4), _skew(3, 8, 34)]
        matrix = torch.stack([part[i] for i in range(4) for part in parts if i < part.shape[0]]).reshape(3, 4, 8, 8)
        value = torch_pfaffian.pfaffian(matrix, sign=True)
        monkeypatch.delenv("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK", raising=False)
        expected = PivotedPfaffianGradient.hybrid_adjugate(matrix, value)
        monkeypatch.setenv("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK", str(chunk))
        obtained = PivotedPfaffianGradient.hybrid_adjugate(matrix, value)
        assert obtained.shape == expected.shape and obtained.dtype == expected.dtype
        scale = float(expected.abs().max())
        assert float((obtained - expected).abs().max()) <= 1e-12 * scale

    @pytest.mark.parametrize("n_batch, chunk", [(10, 3), (10, 5), (10, 10), (10, 0), (1, 1), (7, 100)])
    def test_the_hybrid_adjugate_runs_in_chunks_of_at_most_the_chunk_size(self, n_batch, chunk, monkeypatch):
        sizes = []
        original = PivotedPfaffianGradient._hybrid_adjugate_flat

        def spy(flat, values):
            sizes.append(int(flat.shape[0]))
            return original(flat, values)

        monkeypatch.setattr(PivotedPfaffianGradient, "_hybrid_adjugate_flat", staticmethod(spy))
        monkeypatch.setenv("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK", str(chunk))
        matrix = _skew(n_batch, 6, 61)
        PivotedPfaffianGradient.hybrid_adjugate(matrix, torch_pfaffian.pfaffian(matrix, sign=True))
        if chunk == 0 or n_batch <= chunk:
            assert sizes == [n_batch]
        else:
            assert sizes == [chunk] * (n_batch // chunk) + ([n_batch % chunk] if n_batch % chunk else [])

    @pytest.mark.parametrize("dtype", [torch.complex128, torch.complex64, torch.float64])
    def test_the_in_place_gradient_equals_the_einsum(self, dtype):
        generator = torch.Generator().manual_seed(71)
        adjugate = torch.randn(2, 3, 6, 6, dtype=dtype, generator=generator)
        grad_output = torch.randn(2, 3, dtype=dtype, generator=generator)
        expected = torch.einsum("...,...ij->...ji", 0.5 * grad_output, adjugate.conj())
        obtained = PivotedPfaffianGradient._scaled_gradient(adjugate.clone(), grad_output)
        assert obtained.dtype == expected.dtype and obtained.shape == expected.shape
        torch.testing.assert_close(obtained, expected, rtol=0, atol=0)
        real = adjugate.real.contiguous() if adjugate.is_complex() else adjugate
        complex_grad = torch.randn(2, 3, dtype=torch.complex128, generator=generator)
        expected = torch.einsum("...,...ij->...ji", 0.5 * complex_grad, real.conj())
        torch.testing.assert_close(PivotedPfaffianGradient._scaled_gradient(real.clone(), complex_grad), expected)

    def test_a_chunked_real_hybrid_adjugate_keeps_its_dtype(self, monkeypatch):
        matrix = _skew(5, 6, 41).real.contiguous()
        matrix = matrix - matrix.transpose(-1, -2)
        value = torch_pfaffian.pfaffian(matrix, sign=True)
        expected = PivotedPfaffianGradient.hybrid_adjugate(matrix, value)
        monkeypatch.setenv("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK", "2")
        obtained = PivotedPfaffianGradient.hybrid_adjugate(matrix, value)
        assert obtained.dtype == expected.dtype == matrix.dtype
        torch.testing.assert_close(obtained, expected, rtol=1e-12, atol=1e-13)

    def test_a_chunked_uncached_gradient_matches_torch_pfaffian(self, monkeypatch):
        monkeypatch.setenv("MAJORANA_PFAFFIAN_CACHE_ADJUGATE", "0")
        monkeypatch.setenv("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK", "3")
        matrix = torch.cat([_skew(6, 8, 51), _skew(4, 8, 52, corank=2)])
        weights = torch.randn(10, dtype=torch.complex128, generator=torch.Generator().manual_seed(53))
        leaf = matrix.clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(torch.real((PivotedPfaffianGradient.apply(leaf) * weights).sum()), [leaf])
        monkeypatch.delenv("MAJORANA_PFAFFIAN_CACHE_ADJUGATE")
        monkeypatch.delenv("MAJORANA_PFAFFIAN_ADJUGATE_CHUNK")
        leaf = matrix.clone().requires_grad_(True)
        (expected,) = torch.autograd.grad(torch.real((PivotedPfaffianGradient.apply(leaf) * weights).sum()), [leaf])
        scale = float(expected.abs().max())
        assert float((gradient - expected).abs().max()) <= 1e-12 * scale

    def test_double_backward_raises(self):
        leaf = _skew(2, 4, 5).requires_grad_(True)
        value = torch.real(PivotedPfaffianGradient.apply(leaf).sum())
        with pytest.raises(RuntimeError, match="double backward"):
            torch.autograd.grad(value, [leaf], create_graph=True)

    def test_the_wrapper_routes_listed_devices_through_it(self, monkeypatch):
        calls = []
        original = PivotedPfaffianGradient.apply

        def spy(matrix):
            calls.append(tuple(matrix.shape))
            return original(matrix)

        monkeypatch.setattr(PivotedPfaffianGradient, "apply", spy)
        matrix = _skew(4, 6, 9).requires_grad_(True)
        signed_pfaffian_complex(matrix)
        assert calls == []
        monkeypatch.setattr(PivotedPfaffianGradient, "DEVICE_TYPES", ("cpu",))
        signed_pfaffian_complex(matrix, chunk_size=3)
        assert calls == [(3, 6, 6), (1, 6, 6)]
        with torch.no_grad():
            signed_pfaffian_complex(matrix)
        assert len(calls) == 2

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_a_model_gradient_is_unchanged(self, model_name, monkeypatch):
        import majorana_optimization.models as models
        from majorana_optimization.graphs import DenseGraphInstance

        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)
        adjacency = torch.as_tensor(DenseGraphInstance(n_nodes=7, seed=0).adjacency, dtype=torch.float64)
        results = []
        for devices in ((), ("cpu",)):
            monkeypatch.setattr(PivotedPfaffianGradient, "DEVICE_TYPES", devices)
            model = getattr(models, model_name)(
                chi_threshold=16, n_layers=2, n_iterations=1, random_state=0
            )
            model._set_parameters(adjacency)
            energy = model()
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
            results.append((float(energy.detach()), gradient.numpy()))
        assert results[1][0] == pytest.approx(results[0][0], rel=1e-13, abs=1e-14)
        np.testing.assert_allclose(results[1][1], results[0][1], rtol=1e-9, atol=1e-11)

    @staticmethod
    def _torch_pfaffian_adjugate(matrix: torch.Tensor) -> torch.Tensor:
        """TorchPfaffian's own adjugate, from its backward (``2 conj(grad)^T`` for a unit upstream gradient)."""
        leaf = matrix.clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(torch.real(torch_pfaffian.pfaffian(leaf, sign=True).sum()), [leaf])
        return 2.0 * gradient.conj().transpose(-1, -2)

    @pytest.mark.parametrize("n, zero_rows", [(2, [0, 1]), (4, [3]), (6, [2]), (8, [0, 7])])
    def test_an_exactly_singular_element_keeps_its_adjugate(self, n, zero_rows):
        matrix = _skew(1, n, 30 + n)
        for row in zero_rows:
            matrix[:, row, :] = 0.0
            matrix[:, :, row] = 0.0
        expected = self._torch_pfaffian_adjugate(matrix)
        obtained = PivotedPfaffianGradient.adjugate(matrix)
        assert float((obtained - expected).abs().max()) <= 1e-12 * float(expected.abs().max())

    @pytest.mark.parametrize(
        "model_name, gamma, beta",
        [
            ("GammaQaoa", [0.0, 0.0], [0.3, 0.2]),
            ("GammaQaoaFswap", [0.0, 0.0], [0.3, 0.2]),
            ("GammaQaoa", [0.4, 0.7], [0.0, 0.0]),
        ],
    )
    def test_the_pivoted_gradient_at_an_exactly_singular_angle_matches_finite_differences(
        self, model_name, gamma, beta, monkeypatch
    ):
        import majorana_optimization.models as models
        from majorana_optimization.graphs import DenseGraphInstance

        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)
        monkeypatch.setattr(PivotedPfaffianGradient, "DEVICE_TYPES", ("cpu",))
        adjacency = torch.as_tensor(DenseGraphInstance(n_nodes=6, seed=3).adjacency, dtype=torch.float64)

        def build(gamma_values, beta_values):
            model = getattr(models, model_name)(
                chi_threshold=8, n_layers=2, n_iterations=1, random_state=0
            )
            model._set_parameters(adjacency)
            model.gamma_ = torch.nn.Parameter(torch.as_tensor(gamma_values, dtype=torch.float64))
            model.beta_ = torch.nn.Parameter(torch.as_tensor(beta_values, dtype=torch.float64))
            return model

        model = build(gamma, beta)
        gradients = torch.autograd.grad(model(), [model.gamma_, model.beta_])
        analytic = torch.cat([gradient.reshape(-1) for gradient in gradients]).numpy()
        step, finite = 1e-6, []
        for which, values in enumerate((np.array(gamma), np.array(beta))):
            for index in range(2):
                energies = []
                for sign in (1.0, -1.0):
                    moved = values.copy()
                    moved[index] += sign * step
                    arguments = (moved, beta) if which == 0 else (gamma, moved)
                    with torch.no_grad():
                        energies.append(float(build(*arguments)()))
                finite.append((energies[0] - energies[1]) / (2 * step))
        np.testing.assert_allclose(analytic, np.array(finite), atol=1e-6)

    def test_a_singular_element_never_leaks_nan_or_inf_into_its_neighbours(self):
        """``lu_solve`` on an exactly singular element is NaN/inf; ``index_copy`` replaces the whole element."""
        good = _skew(1, 6, 40)[0]
        zero_row = _skew(1, 6, 41)[0]
        zero_row[2, :] = 0.0
        zero_row[:, 2] = 0.0
        batch = torch.stack([good, zero_row, torch.zeros(6, 6, dtype=torch.complex128), good])
        value = torch_pfaffian.pfaffian(batch, sign=True)
        obtained = PivotedPfaffianGradient.hybrid_adjugate(batch, value)
        assert torch.isfinite(obtained).all()
        alone = PivotedPfaffianGradient.hybrid_adjugate(good[None], value[:1])
        assert torch.equal(obtained[0], alone[0]) and torch.equal(obtained[3], alone[0])

    def test_the_pivots_and_the_pairing_sign_reproduce_the_pfaffian(self):
        for n in (2, 4, 8, 12):
            matrix = _skew(10, n, 50 + n)
            pivots, pairing, rows = PivotedPfaffianGradient._eliminate(matrix.clone())
            sign = PivotedPfaffianGradient._pairing_sign(pairing).to(torch.complex128)
            expected = torch_pfaffian.pfaffian(matrix, sign=True)
            torch.testing.assert_close(sign * pivots.prod(dim=1), expected, rtol=1e-11, atol=1e-12)
            reduced = rows @ matrix @ rows.transpose(-1, -2)
            blocks = torch.zeros_like(reduced)
            for batch in range(10):
                for pair in range(n // 2):
                    first, second = int(pairing[batch, 2 * pair]), int(pairing[batch, 2 * pair + 1])
                    blocks[batch, first, second], blocks[batch, second, first] = (
                        pivots[batch, pair],
                        -pivots[batch, pair],
                    )
            assert float((reduced - blocks).abs().max()) <= 1e-12 * float(matrix.abs().max())

    def test_leading_dims_views_and_real_valued_inputs_match_torch_pfaffian(self):
        generator = torch.Generator().manual_seed(5)
        big = torch.randn(2, 3, 10, 10, dtype=torch.complex128, generator=generator)
        big = big - big.transpose(-1, -2)
        cases = {
            "leading dims": big[:, :, :6, :6].contiguous(),
            "a strided view": big[:, :, 2:8, 2:8],
            "real-valued": big[:, :, :8, :8].real.to(torch.complex128),
            "purely imaginary": 1j * big[:, :, :8, :8].real,
        }
        for name, matrix in cases.items():
            weights = torch.randn(matrix.shape[:-2], dtype=torch.complex128, generator=generator)
            leaf = matrix.detach().clone().requires_grad_(True)
            (obtained,) = torch.autograd.grad(torch.real((PivotedPfaffianGradient.apply(leaf) * weights).sum()), [leaf])
            torch.testing.assert_close(
                obtained, _torch_pfaffian_gradient(matrix, weights), rtol=1e-10, atol=1e-11, msg=name
            )

    def test_the_inverse_route_keeps_its_documented_accuracy_just_above_the_threshold(self):
        threshold = PivotedPfaffianGradient.inverse_pivot_ratio(torch.complex128)
        generator = torch.Generator().manual_seed(11)
        worst, found = 0.0, 0
        while found < 30:
            n = int(torch.randint(6, 15, (1,), generator=generator)) // 2 * 2
            rank = n - 2
            factors = torch.randn(1, n, rank, dtype=torch.complex128, generator=generator)
            core = torch.randn(1, rank, rank, dtype=torch.complex128, generator=generator)
            noise = torch.randn(1, n, n, dtype=torch.complex128, generator=generator)
            scale = 10.0 ** float(torch.empty(1).uniform_(-9, -5, generator=generator))
            matrix = factors @ (core - core.transpose(-1, -2)) @ factors.transpose(-1, -2) + scale * (
                noise - noise.transpose(-1, -2)
            )
            diagonal = torch.linalg.lu_factor_ex(matrix)[0].diagonal(dim1=-2, dim2=-1).abs()
            ratio = float(diagonal.amin() / diagonal.amax())
            if not threshold < ratio <= 3 * threshold:
                continue
            value = torch_pfaffian.pfaffian(matrix, sign=True)
            obtained = PivotedPfaffianGradient.hybrid_adjugate(matrix, value)
            exact = PivotedPfaffianGradient.adjugate(matrix)
            worst = max(worst, float((obtained - exact).abs().max() / exact.abs().max()))
            found += 1
        assert worst <= 5e-8

    def test_the_inverse_route_threshold_holds_in_single_precision(self):
        generator = torch.Generator().manual_seed(7)
        worst, found = 0.0, 0
        while found < 20:
            n = 2 * int(torch.randint(3, 8, (1,), generator=generator))
            rank = n - 2
            factors = torch.randn(1, n, rank, dtype=torch.complex128, generator=generator)
            core = torch.randn(1, rank, rank, dtype=torch.complex128, generator=generator)
            noise = torch.randn(1, n, n, dtype=torch.complex128, generator=generator)
            scale = 10.0 ** float(torch.empty(1).uniform_(-8, -1, generator=generator))
            matrix = (
                factors @ (core - core.transpose(-1, -2)) @ factors.transpose(-1, -2)
                + scale * (noise - noise.transpose(-1, -2))
            ).to(torch.complex64)
            diagonal = torch.linalg.lu_factor_ex(matrix)[0].diagonal(dim1=-2, dim2=-1).abs()
            ratio = float(diagonal.amin() / diagonal.amax())
            if not 1e-6 < ratio <= 1e-4:
                continue
            exact = PivotedPfaffianGradient.adjugate(matrix.to(torch.complex128))
            obtained = PivotedPfaffianGradient.hybrid_adjugate(matrix, torch_pfaffian.pfaffian(matrix, sign=True))
            worst = max(worst, float((obtained.to(torch.complex128) - exact).abs().max() / exact.abs().max()))
            found += 1
        assert worst <= 1e-2

    @staticmethod
    def _gradients(matrix: torch.Tensor, weights: torch.Tensor) -> tuple:
        """Value and gradient through PivotedPfaffianGradient, for the current FORWARD_ELIMINATION."""
        leaf = matrix.detach().clone().requires_grad_(True)
        value = PivotedPfaffianGradient.apply(leaf)
        (gradient,) = torch.autograd.grad(torch.real((value * weights).sum()), [leaf])
        return value.detach(), gradient

    @pytest.mark.parametrize("dtype", [torch.complex128, torch.complex64])
    def test_the_forward_elimination_gives_the_same_values_and_gradients(self, dtype, monkeypatch):
        """Regular, corank-2, corank-4, exactly zero rows, an all-zero element, leading dims: both modes agree."""
        zero_rows = _skew(2, 8, 61)
        zero_rows[0, 3, :], zero_rows[0, :, 3] = 0.0, 0.0
        zero_rows[1, [0, 5], :], zero_rows[1, :, [0, 5]] = 0.0, 0.0
        cases = [
            _skew(4, 8, 60),
            _skew(4, 8, 62, corank=2),
            _skew(3, 10, 63, corank=4),
            zero_rows,
            torch.zeros(2, 6, 6, dtype=torch.complex128),
            _skew(6, 6, 64).reshape(2, 3, 6, 6),
            _skew(3, 2, 65),
        ]
        generator = torch.Generator().manual_seed(66)
        for index, matrix in enumerate(cases):
            matrix = matrix.to(dtype)
            weights = torch.randn(matrix.shape[:-2], dtype=dtype, generator=generator)
            monkeypatch.setattr(PivotedPfaffianGradient, "FORWARD_ELIMINATION", False)
            expected_value, expected_gradient = self._gradients(matrix, weights)
            monkeypatch.setattr(PivotedPfaffianGradient, "FORWARD_ELIMINATION", True)
            value, gradient = self._gradients(matrix, weights)
            tolerance = 1e-10 if dtype == torch.complex128 else 2e-4
            entry_scale = float(matrix.abs().max()) ** (int(matrix.shape[-1]) // 2)
            value_scale = max(float(expected_value.abs().max()), entry_scale) or 1.0
            gradient_scale = float(expected_gradient.abs().max()) or 1.0
            assert float((value - expected_value).abs().max()) <= tolerance * value_scale, index
            assert float((gradient - expected_gradient).abs().max()) <= tolerance * gradient_scale, index
            assert torch.isfinite(gradient).all(), index

    @pytest.mark.parametrize("n", [2, 6, 10])
    def test_the_pairing_is_a_permutation_even_when_the_remaining_block_vanishes(self, n):
        """An all-zero element and a block-diagonal one whose second block is exactly zero."""
        regular = _skew(1, n // 2 * 2 if n > 2 else 2, 70 + n)[0]
        mixed = torch.zeros(n + 2, n + 2, dtype=torch.complex128)
        mixed[: regular.shape[0], : regular.shape[0]] = regular
        for matrix in (torch.zeros(1, n, n, dtype=torch.complex128), mixed[None]):
            pivots, pairing, rows = PivotedPfaffianGradient._eliminate(matrix.clone())
            size = int(matrix.shape[-1])
            assert torch.equal(pairing.sort(dim=-1).values, torch.arange(size).expand_as(pairing))
            assert torch.isfinite(rows).all() and torch.isfinite(pivots).all()
            torch.testing.assert_close(
                PivotedPfaffianGradient._pairing_sign(pairing).to(pivots.dtype) * pivots.prod(dim=-1),
                torch_pfaffian.pfaffian(matrix, sign=True),
            )

    def test_the_forward_elimination_keeps_only_the_row_operations(self, monkeypatch):
        """The saved tensors are E, the pivots and the pairing: no copy of the input matrix."""
        monkeypatch.setattr(PivotedPfaffianGradient, "FORWARD_ELIMINATION", True)
        leaf = _skew(4, 6, 80).requires_grad_(True)
        value = PivotedPfaffianGradient.apply(leaf)
        saved = value.grad_fn.saved_tensors
        assert [tuple(tensor.shape) for tensor in saved] == [(4, 6, 6), (4, 3), (4, 6)]
        assert not any(tensor.data_ptr() == leaf.data_ptr() for tensor in saved)

    @pytest.mark.parametrize("n", [2, 4, 6, 8])
    def test_the_adjugate_and_the_gradient_match_the_pfaffian_minors_of_structured_matrices(self, n):
        """Exact ties, a zero or duplicated row (corank 2) and permuted zero blocks, against an independent oracle."""
        for seed in range(3):
            for name, matrix in self._structured_matrices(n, 100 * n + seed).items():
                expected = self._minor_adjugate(matrix)
                scale = max(float(matrix.abs().max()), 1.0) ** max(n // 2 - 1, 0)
                obtained = PivotedPfaffianGradient.adjugate(matrix[None])[0]
                assert float((obtained - expected).abs().max()) <= ABSOLUTE_TOLERANCE * scale, (name, seed)
                leaf = matrix[None].clone().requires_grad_(True)
                value = PivotedPfaffianGradient.apply(leaf)
                (gradient,) = torch.autograd.grad(torch.real(value.sum()), [leaf])
                assert float((2 * gradient[0].conj().transpose(-1, -2) - expected).abs().max()) <= (
                    ABSOLUTE_TOLERANCE * scale
                ), (name, seed)
                pfaffian_scale = max(float(matrix.abs().max()), 1.0) ** (n // 2)
                assert abs(complex(value.detach()[0] - torch_pfaffian.pfaffian(matrix, sign=True))) <= (
                    ABSOLUTE_TOLERANCE * pfaffian_scale
                ), (name, seed)

    def test_a_non_finite_element_stays_confined_to_itself_in_the_forward_elimination(self):
        good, other = _skew(1, 6, 90)[0], _skew(1, 6, 91)[0]
        weights = torch.randn(4, dtype=torch.complex128, generator=torch.Generator().manual_seed(92))
        for bad_value in (float("nan"), float("inf")):
            bad = _skew(1, 6, 93)[0]
            bad[1, 3], bad[3, 1] = bad_value, -bad_value
            batch = torch.stack([good, bad, other, good])
            leaf = batch.clone().requires_grad_(True)
            value = PivotedPfaffianGradient.apply(leaf)
            (gradient,) = torch.autograd.grad(torch.real((value * weights).sum()), [leaf])
            assert not torch.isfinite(value[1])
            for index in (0, 2, 3):
                alone = batch[index : index + 1].clone().requires_grad_(True)
                alone_value = PivotedPfaffianGradient.apply(alone)
                (alone_gradient,) = torch.autograd.grad(
                    torch.real((alone_value * weights[index : index + 1]).sum()), [alone]
                )
                assert torch.isfinite(gradient[index]).all()
                torch.testing.assert_close(value.detach()[index], alone_value.detach()[0], rtol=1e-12, atol=1e-14)
                torch.testing.assert_close(gradient[index], alone_gradient[0], rtol=1e-12, atol=1e-14)

    def test_an_empty_matrix_has_pfaffian_one_and_a_zero_gradient(self):
        leaf = torch.zeros(3, 0, 0, dtype=torch.complex128, requires_grad=True)
        value = PivotedPfaffianGradient.apply(leaf)
        assert torch.equal(value.detach(), torch.ones(3, dtype=torch.complex128))
        (gradient,) = torch.autograd.grad(torch.real(value.sum()), [leaf])
        assert gradient.shape == (3, 0, 0)

    @pytest.mark.parametrize("budget", [0, 10**9])
    def test_the_gradient_is_unchanged_under_saved_tensor_offload(self, budget):
        matrix = torch.stack(
            [_skew(1, 8, 95)[0], _skew(1, 8, 96, corank=2)[0], torch.zeros(8, 8, dtype=torch.complex128)]
        )
        weights = torch.randn(3, dtype=torch.complex128, generator=torch.Generator().manual_seed(97))
        expected_value, expected_gradient = self._gradients(matrix, weights)
        leaf = matrix.clone().requires_grad_(True)
        with SavedTensorOffload(budget, device_type="cpu"):
            value = PivotedPfaffianGradient.apply(leaf)
        (gradient,) = torch.autograd.grad(torch.real((value * weights).sum()), [leaf])
        assert torch.equal(value.detach(), expected_value)
        assert torch.equal(gradient, expected_gradient)

    @pytest.mark.parametrize("forward_elimination", [False, True])
    def test_an_empty_batch_and_an_odd_size_behave_as_torch_pfaffian(self, forward_elimination, monkeypatch):
        monkeypatch.setattr(PivotedPfaffianGradient, "FORWARD_ELIMINATION", forward_elimination)
        for shape in [(0, 4, 4), (2, 0, 4, 4), (3, 3, 3), (2, 5, 5), (2, 1, 1)]:
            raw = torch.randn(shape, dtype=torch.complex128, generator=torch.Generator().manual_seed(len(shape)))
            leaf = (raw - raw.transpose(-1, -2)).requires_grad_(True)
            value = PivotedPfaffianGradient.apply(leaf)
            expected = torch_pfaffian.pfaffian(leaf.detach(), sign=True)
            assert value.shape == expected.shape, shape
            torch.testing.assert_close(value.detach(), expected, msg=str(shape))
            (gradient,) = torch.autograd.grad(torch.real(value.sum()), [leaf])
            assert gradient.shape == leaf.shape and torch.isfinite(gradient).all(), shape

    def test_the_public_elimination_leaves_its_input_unchanged(self):
        matrix = _skew(5, 8, 110)
        kept = matrix.clone()
        obtained = PivotedPfaffianGradient.eliminate(matrix)
        expected = PivotedPfaffianGradient._eliminate(kept.clone())
        assert torch.equal(matrix, kept)
        for value, reference in zip(obtained, expected):
            assert torch.equal(value, reference)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a CUDA device")
    @pytest.mark.filterwarnings("error:CUDA graph capture failed")
    @pytest.mark.parametrize("dtype", [torch.complex128, torch.complex64])
    def test_the_graphed_elimination_matches_the_eager_one(self, dtype, monkeypatch):  # pragma: no cover
        """Random, corank-2, zero and structured elements, batches across buckets: the same Pfaffians and adjugates."""
        monkeypatch.setattr(PivotedPfaffianGradient, "_ELIMINATION_REPLAY", None)
        monkeypatch.setattr(PivotedPfaffianGradient, "GRAPH_ELIMINATION", True)
        structured = self._structured_matrices(8, 111)
        cases = [
            _skew(1, 2, 112),
            _skew(15, 8, 113),
            _skew(17, 8, 114, corank=2),
            torch.cat(
                [
                    _skew(30, 8, 115),
                    torch.zeros(3, 8, 8, dtype=torch.complex128),
                    *[m[None] for m in structured.values()],
                ]
            ),
            _skew(256, 20, 116),
            _skew(300, 20, 118),
            _skew(40, 64, 117, corank=2),
        ]
        for index, matrix in enumerate(cases):
            matrix = matrix.to(dtype).cuda()
            kept = matrix.clone()
            graphed = PivotedPfaffianGradient.eliminate(matrix)
            assert torch.equal(matrix, kept), index
            eager = PivotedPfaffianGradient._eliminate(matrix.clone())
            if index != 3:
                assert torch.equal(graphed[1], eager[1]), index
            tolerance = ABSOLUTE_TOLERANCE if dtype == torch.complex128 else LOOSE_TOLERANCE
            half = int(matrix.shape[-1]) // 2
            entry_scale = max(float(matrix.abs().max()), 1.0)
            widened = [
                (pivots.to(torch.complex128), pairing, rows.to(torch.complex128))
                for pivots, pairing, rows in (graphed, eager)
            ]
            values = [
                PivotedPfaffianGradient._pairing_sign(pairing).to(pivots.dtype) * pivots.prod(dim=-1)
                for pivots, pairing, _ in widened
            ]
            adjugates = [PivotedPfaffianGradient._eliminated_adjugate(*elimination) for elimination in widened]
            assert float((values[0] - values[1]).abs().max()) <= tolerance * entry_scale**half, index
            assert float((adjugates[0] - adjugates[1]).abs().max()) <= tolerance * entry_scale ** (half - 1), index
        assert PivotedPfaffianGradient._ELIMINATION_REPLAY.n_graphs > 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a CUDA device")
    @pytest.mark.filterwarnings("error:CUDA graph capture failed")
    @pytest.mark.parametrize("forward_elimination", [False, True])
    def test_values_and_gradients_are_the_same_with_and_without_the_graphs(
        self, forward_elimination, monkeypatch
    ):  # pragma: no cover
        monkeypatch.setattr(PivotedPfaffianGradient, "_ELIMINATION_REPLAY", None)
        monkeypatch.setattr(PivotedPfaffianGradient, "FORWARD_ELIMINATION", forward_elimination)
        matrix = torch.cat([_skew(50, 10, 120), _skew(20, 10, 121, corank=2), _skew(5, 10, 122, corank=4)]).cuda()
        weights = torch.randn(75, dtype=torch.complex128, generator=torch.Generator().manual_seed(123)).cuda()
        monkeypatch.setattr(PivotedPfaffianGradient, "GRAPH_ELIMINATION", False)
        expected_value, expected_gradient = self._gradients(matrix, weights)
        monkeypatch.setattr(PivotedPfaffianGradient, "GRAPH_ELIMINATION", True)
        value, gradient = self._gradients(matrix, weights)
        assert float((value - expected_value).abs().max()) <= ABSOLUTE_TOLERANCE * float(expected_value.abs().max())
        assert float((gradient - expected_gradient).abs().max()) <= ABSOLUTE_TOLERANCE * float(
            expected_gradient.abs().max()
        )
        assert PivotedPfaffianGradient._ELIMINATION_REPLAY.n_graphs > 0
