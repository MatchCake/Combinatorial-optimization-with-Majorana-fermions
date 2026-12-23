import numpy as np
import pytest
import scipy.linalg
import torch
from matchcake.devices.swap_injection import branch_observables
from matchcake.devices.swap_injection.branch_observables import transition_cov as matchcake_transition_cov

from majorana_optimization.matchcake_patch import RobustTransitionCovariance

from ..configs import ABSOLUTE_TOLERANCE, LOOSE_TOLERANCE, RELATIVE_TOLERANCE


class TestRobustTransitionCovariance:
    """Oracle tests for the LAPACK-hardened branch-pair transition covariance."""

    @staticmethod
    def random_orthogonal_covariance(n_modes: int, seed: int) -> torch.Tensor:
        """A real antisymmetric orthogonal covariance ``M`` (``M^T = -M``, ``M M^T = I``).

        :param n_modes: number of fermionic modes (the matrix is ``2 n_modes`` square).
        :param seed: RNG seed.
        :return: the covariance of shape ``(2 n_modes, 2 n_modes)``.
        :rtype: torch.Tensor
        """
        generator = np.random.default_rng(seed)
        orthogonal, _ = np.linalg.qr(generator.normal(size=(2 * n_modes, 2 * n_modes)))
        symplectic = np.zeros((2 * n_modes, 2 * n_modes))
        for mode in range(n_modes):
            symplectic[2 * mode, 2 * mode + 1] = 1.0
            symplectic[2 * mode + 1, 2 * mode] = -1.0
        return torch.as_tensor(orthogonal @ symplectic @ orthogonal.T, dtype=torch.float64)

    def test_inverted_matrix_is_hermitian_positive_semidefinite(self) -> None:
        """The claim the fallback rests on: ``bar P_a + P_b`` is Hermitian PSD with spectrum in ``[0, 2]``."""
        cov_a = self.random_orthogonal_covariance(4, seed=0).to(torch.complex128)
        cov_b = self.random_orthogonal_covariance(4, seed=1).to(torch.complex128)
        eye = torch.eye(cov_a.shape[-1], dtype=torch.complex128)
        matrix = (eye - 1j * cov_a) / 2 + (eye + 1j * cov_b) / 2
        np.testing.assert_allclose(
            matrix.numpy(),
            matrix.conj().T.resolve_conj().numpy(),
            atol=ABSOLUTE_TOLERANCE,
            rtol=RELATIVE_TOLERANCE,
        )
        eigenvalues = torch.linalg.eigvalsh(0.5 * (matrix + matrix.conj().T))
        assert eigenvalues.min().item() > -ABSOLUTE_TOLERANCE
        assert eigenvalues.max().item() < 2.0 + ABSOLUTE_TOLERANCE

    def test_matches_matchcake_on_a_well_conditioned_pair(self) -> None:
        """Where plain ``pinv`` already works, the robust version reproduces matchcake exactly."""
        cov_a = self.random_orthogonal_covariance(4, seed=2)
        cov_b = self.random_orthogonal_covariance(4, seed=3)
        expected = matchcake_transition_cov(cov_a, cov_b)
        obtained = RobustTransitionCovariance.transition_cov(cov_a, cov_b)
        np.testing.assert_allclose(obtained.numpy(), expected.numpy(), atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE)

    def test_matches_matchcake_on_a_batched_pair_grid_with_marker(self) -> None:
        """Batching and the lifted-path marker rescaling behave identically to matchcake."""
        batch = torch.stack([self.random_orthogonal_covariance(3, seed=seed) for seed in range(4)])
        expected = matchcake_transition_cov(batch[:, None], batch[None, :], marker=5)
        obtained = RobustTransitionCovariance.transition_cov(batch[:, None], batch[None, :], marker=5)
        np.testing.assert_allclose(obtained.numpy(), expected.numpy(), atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE)

    def test_reproduces_the_identity_transition_covariance(self) -> None:
        """``transition_cov(M, M) = M``: the identity the whole branch calculus is anchored on."""
        cov = self.random_orthogonal_covariance(4, seed=4)
        obtained = RobustTransitionCovariance.transition_cov(cov, cov)
        np.testing.assert_allclose(obtained.numpy().real, cov.numpy(), atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE)

    def test_spectrum_is_structurally_doubly_degenerate(self) -> None:
        """The eigenvalues come in exact pairs, so the backward of ``eigh`` is unusable."""
        cov_a = self.random_orthogonal_covariance(3, seed=14).to(torch.complex128)
        cov_b = self.random_orthogonal_covariance(3, seed=15).to(torch.complex128)
        eye = torch.eye(cov_a.shape[-1], dtype=torch.complex128)
        matrix = (eye - 1j * cov_a) / 2 + (eye + 1j * cov_b) / 2
        eigenvalues = torch.linalg.eigvalsh(0.5 * (matrix + matrix.conj().T)).numpy()
        np.testing.assert_allclose(
            eigenvalues[0::2], eigenvalues[1::2], atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE
        )

    def test_tikhonov_route_matches_pinv_on_a_healthy_matrix(self) -> None:
        """The fallback is not merely a safety net: it agrees with ``pinv`` to well under the energy tolerance."""
        cov_a = self.random_orthogonal_covariance(4, seed=5).to(torch.complex128)
        cov_b = self.random_orthogonal_covariance(4, seed=6).to(torch.complex128)
        eye = torch.eye(cov_a.shape[-1], dtype=torch.complex128)
        matrix = (eye - 1j * cov_a) / 2 + (eye + 1j * cov_b) / 2
        np.testing.assert_allclose(
            RobustTransitionCovariance._tikhonov_pinv(matrix).numpy(),
            torch.linalg.pinv(matrix).numpy(),
            atol=ABSOLUTE_TOLERANCE,
            rtol=RELATIVE_TOLERANCE,
        )

    def test_tikhonov_route_annihilates_the_null_space_of_an_orthogonal_pair(self) -> None:
        """Orthogonal branches make ``bar P_a + P_b`` singular; the damped inverse must stay finite there."""
        cov_a = self.random_orthogonal_covariance(3, seed=7).to(torch.complex128)
        eye = torch.eye(cov_a.shape[-1], dtype=torch.complex128)
        matrix = (eye - 1j * cov_a) / 2 + (eye + 1j * (-cov_a)) / 2
        obtained = RobustTransitionCovariance._tikhonov_pinv(matrix)
        assert torch.isfinite(obtained).all()
        np.testing.assert_allclose(
            (matrix @ obtained @ matrix).numpy(), matrix.numpy(), atol=LOOSE_TOLERANCE, rtol=LOOSE_TOLERANCE
        )

    def test_gesvd_rung_reproduces_gesdd_on_well_conditioned_input(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Rung 2 must return the same answer as gesdd, not merely *an* answer."""
        RobustTransitionCovariance.fallback_count = 0
        cov_a = self.random_orthogonal_covariance(4, seed=10)
        cov_b = self.random_orthogonal_covariance(4, seed=11)
        expected = matchcake_transition_cov(cov_a, cov_b)

        def failing_pinv(*args, **kwargs):
            raise torch.linalg.LinAlgError("linalg.svd: failed to converge")

        monkeypatch.setattr(torch.linalg, "pinv", failing_pinv)
        obtained = RobustTransitionCovariance.transition_cov(cov_a, cov_b)
        np.testing.assert_allclose(obtained.numpy(), expected.numpy(), atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE)

    def test_gesvd_rung_only_pays_for_the_elements_gesdd_cannot_do(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Localization: with one poisoned batch element, gesvd is called once, not once per element."""
        batch = torch.stack([self.random_orthogonal_covariance(3, seed=seed) for seed in range(8)])
        expected = matchcake_transition_cov(batch[:, None], batch[None, :])
        healthy_pinv = torch.linalg.pinv
        eye = torch.eye(batch.shape[-1], dtype=torch.complex128)
        poisoned_element = (eye - 1j * batch[0]) / 2 + (eye + 1j * batch[1]) / 2
        calls = {"gesvd": 0, "poisoned": True}

        def flaky_pinv(matrix, *args, **kwargs):
            if calls["poisoned"] and matrix.ndim > 2:
                raise torch.linalg.LinAlgError("simulated gesdd failure on a batch")
            if calls["poisoned"] and matrix.ndim == 2 and torch.allclose(matrix, poisoned_element):
                raise torch.linalg.LinAlgError("simulated gesdd failure on one element")
            return healthy_pinv(matrix, *args, **kwargs)

        def counting_gesvd(matrix):
            calls["gesvd"] += 1
            calls["poisoned"] = False
            try:
                return healthy_pinv(matrix)
            finally:
                calls["poisoned"] = True

        monkeypatch.setattr(torch.linalg, "pinv", flaky_pinv)
        monkeypatch.setattr(RobustTransitionCovariance, "_single_gesvd_pinv", staticmethod(counting_gesvd))
        obtained = RobustTransitionCovariance.transition_cov(batch[:, None], batch[None, :])
        assert 0 < calls["gesvd"] < batch.shape[0] ** 2
        np.testing.assert_allclose(obtained.numpy(), expected.numpy(), atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE)

    def test_widespread_gesvd_failure_bails_out_to_the_damped_rung(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A sick batch must not degrade into one LAPACK call per element; rung 3 takes the whole thing."""
        base = self.random_orthogonal_covariance(3, seed=24)
        batch = base.expand(4 * RobustTransitionCovariance.GESVD_PROBE_CHUNK, -1, -1)
        expected = matchcake_transition_cov(batch, batch)
        healthy_pinv = torch.linalg.pinv

        def failing_pinv(*args, **kwargs):
            raise torch.linalg.LinAlgError("simulated widespread gesdd failure")

        def failing_gesvd(matrix):
            raise torch.linalg.LinAlgError("gesvd also fails")

        monkeypatch.setattr(torch.linalg, "pinv", failing_pinv)
        monkeypatch.setattr(RobustTransitionCovariance, "_single_gesvd_pinv", staticmethod(failing_gesvd))
        with caplog.at_level("WARNING", logger="majorana_optimization.matchcake_patch.robust_transition_cov"):
            obtained = RobustTransitionCovariance.transition_cov(batch, batch)
        assert "rung 3" in " | ".join(record.message for record in caplog.records)
        np.testing.assert_allclose(obtained.numpy(), expected.numpy(), atol=LOOSE_TOLERANCE, rtol=LOOSE_TOLERANCE)

    def test_numpy_linalg_error_from_scipy_does_not_escape_the_ladder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """scipy raises NumPy's LinAlgError, which is not a subclass of torch's."""
        assert not issubclass(np.linalg.LinAlgError, torch.linalg.LinAlgError)
        cov_a = self.random_orthogonal_covariance(3, seed=25)
        cov_b = self.random_orthogonal_covariance(3, seed=26)
        expected = matchcake_transition_cov(cov_a, cov_b)

        def failing_torch(*args, **kwargs):
            raise torch.linalg.LinAlgError("simulated gesdd failure")

        def failing_scipy(*args, **kwargs):
            raise np.linalg.LinAlgError("SVD did not converge")

        monkeypatch.setattr(torch.linalg, "pinv", failing_torch)
        monkeypatch.setattr(scipy.linalg, "svd", failing_scipy)
        obtained = RobustTransitionCovariance.transition_cov(cov_a, cov_b)
        np.testing.assert_allclose(obtained.numpy(), expected.numpy(), atol=LOOSE_TOLERANCE, rtol=LOOSE_TOLERANCE)

    def test_installed_rebinds_every_matchcake_consumer_module(self) -> None:
        """each consumer binds ``transition_cov`` as its own module global at import time."""
        from matchcake.devices.swap_injection import branch_state, string_engine

        modules = [branch_observables, branch_state, string_engine]
        originals = [module.transition_cov for module in modules]
        with RobustTransitionCovariance.installed():
            for module in modules:
                assert module.transition_cov is RobustTransitionCovariance.transition_cov, module.__name__
        for module, original in zip(modules, originals):
            assert module.transition_cov is original

    def test_ladder_logs_every_escalation(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The log must say which rung fired."""
        cov_a = self.random_orthogonal_covariance(3, seed=18)
        cov_b = self.random_orthogonal_covariance(3, seed=19)

        def failing_pinv(*args, **kwargs):
            raise torch.linalg.LinAlgError("simulated gesdd failure")

        monkeypatch.setattr(torch.linalg, "pinv", failing_pinv)
        with caplog.at_level("WARNING", logger="majorana_optimization.matchcake_patch.robust_transition_cov"):
            RobustTransitionCovariance.transition_cov(cov_a, cov_b)
        messages = " | ".join(record.message for record in caplog.records)
        assert "rung 1 (gesdd) failed" in messages
        assert "rung 2 (gesvd)" in messages

    def test_gradient_carrying_input_skips_the_non_differentiable_rung(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A optimization batch must not be routed through the NumPy round-trip that would drop its gradient."""
        cov_a = self.random_orthogonal_covariance(3, seed=20)
        cov_b = self.random_orthogonal_covariance(3, seed=21)
        scale = torch.ones((), dtype=torch.float64, requires_grad=True)

        def failing_pinv(*args, **kwargs):
            raise torch.linalg.LinAlgError("simulated gesdd failure")

        monkeypatch.setattr(torch.linalg, "pinv", failing_pinv)
        with caplog.at_level("WARNING", logger="majorana_optimization.matchcake_patch.robust_transition_cov"):
            gamma = RobustTransitionCovariance.transition_cov(scale * cov_a, cov_b)
            gamma.abs().square().sum().backward()
        messages = " | ".join(record.message for record in caplog.records)
        assert "rung 2 (gesvd) skipped" in messages
        assert "rung 3" in messages
        assert np.isfinite(scale.grad.item())

    def test_exhausted_ladder_reraises_the_original_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When every rung fails the job gets the original gesdd error, not a confusing downstream one."""
        cov_a = self.random_orthogonal_covariance(3, seed=22)
        cov_b = self.random_orthogonal_covariance(3, seed=23)

        def failing(*args, **kwargs):
            raise torch.linalg.LinAlgError("original gesdd failure")

        monkeypatch.setattr(torch.linalg, "pinv", failing)
        monkeypatch.setattr(torch.linalg, "solve", failing)
        monkeypatch.setattr(RobustTransitionCovariance, "_gesvd_pinv", staticmethod(failing))
        with pytest.raises(torch.linalg.LinAlgError, match="original gesdd failure"):
            RobustTransitionCovariance.transition_cov(cov_a, cov_b)

    def test_gradients_flow_through_the_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A optimization job that trips the fallback keeps a finite gradient (matched against the healthy path)."""
        cov_a = self.random_orthogonal_covariance(3, seed=14)
        cov_b = self.random_orthogonal_covariance(3, seed=15)

        def loss(scale: torch.Tensor) -> torch.Tensor:
            gamma = RobustTransitionCovariance.transition_cov(scale * cov_a, cov_b)
            return gamma.abs().square().sum()

        healthy_scale = torch.ones((), dtype=torch.float64, requires_grad=True)
        loss(healthy_scale).backward()
        healthy_grad = healthy_scale.grad.item()

        def failing_pinv(*args, **kwargs):
            raise torch.linalg.LinAlgError("simulated gesdd failure")

        monkeypatch.setattr(torch.linalg, "pinv", failing_pinv)
        fallback_scale = torch.ones((), dtype=torch.float64, requires_grad=True)
        loss(fallback_scale).backward()
        assert np.isfinite(fallback_scale.grad.item())
        np.testing.assert_allclose(
            fallback_scale.grad.item(), healthy_grad, atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE
        )

    def test_installed_swaps_and_restores_the_module_binding(self) -> None:
        """The context manager is reentrant and leaves matchcake exactly as it found it."""
        original = branch_observables.transition_cov
        with RobustTransitionCovariance.installed():
            assert branch_observables.transition_cov is RobustTransitionCovariance.transition_cov
            with RobustTransitionCovariance.installed():
                assert branch_observables.transition_cov is RobustTransitionCovariance.transition_cov
            assert branch_observables.transition_cov is RobustTransitionCovariance.transition_cov
        assert branch_observables.transition_cov is original

    def test_installed_hardens_the_branched_expectation_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """End-to-end: ``hamiltonian_expval`` survives a ``gesdd`` failure under ``installed()``."""
        import pennylane as qml

        branch = torch.stack([self.random_orthogonal_covariance(3, seed=seed) for seed in (16, 17)])
        weights = torch.eye(2, dtype=torch.complex128) / 2
        observable = qml.Z(0) @ qml.Z(1)
        expected = branch_observables.hamiltonian_expval(branch, weights, observable, list(range(3)))

        def failing_pinv(*args, **kwargs):
            raise torch.linalg.LinAlgError("simulated gesdd failure")

        monkeypatch.setattr(torch.linalg, "pinv", failing_pinv)
        with pytest.raises(torch.linalg.LinAlgError):
            branch_observables.hamiltonian_expval(branch, weights, observable, list(range(3)))
        with RobustTransitionCovariance.installed():
            obtained = branch_observables.hamiltonian_expval(branch, weights, observable, list(range(3)))
        np.testing.assert_allclose(float(obtained), float(expected), atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE)


class TestTransitionCovBlock:
    """The support block of the transition covariance from one real solve, against the projector form."""

    @staticmethod
    def _pairs(n_modes: int, n_pairs: int):
        covariance = TestRobustTransitionCovariance.random_orthogonal_covariance
        cov_a = torch.stack([covariance(n_modes, seed) for seed in range(n_pairs)])
        cov_b = torch.stack([covariance(n_modes, 100 + seed) for seed in range(n_pairs)])
        return cov_a, cov_b

    @pytest.mark.parametrize("support", [[0, 1, 2, 3], [1, 2, 3, 4, 5, 6], list(range(10))])
    def test_the_block_matches_the_projector_form(self, support) -> None:
        cov_a, cov_b = self._pairs(5, 6)
        index = torch.as_tensor(support)
        block, failed = RobustTransitionCovariance.transition_cov_block(cov_a, cov_b, index)
        full = RobustTransitionCovariance.transition_cov(cov_a, cov_b)
        np.testing.assert_allclose(block.numpy(), full[..., index, :][..., :, index].numpy(), atol=1e-10)
        assert not bool(failed.any())

    def test_the_marker_is_rescaled_like_the_projector_form(self) -> None:
        cov_a, cov_b = self._pairs(6, 4)
        index = torch.as_tensor([2, 3, 10, 11])
        block, _ = RobustTransitionCovariance.transition_cov_block(cov_a, cov_b, index, marker=11)
        full = RobustTransitionCovariance.transition_cov(cov_a, cov_b, marker=11)
        np.testing.assert_allclose(block.numpy(), full[..., index, :][..., :, index].numpy(), atol=1e-10)

    def test_a_singular_pair_is_flagged(self) -> None:
        cov_a, _ = self._pairs(4, 2)
        block, failed = RobustTransitionCovariance.transition_cov_block(cov_a, -cov_a, torch.as_tensor([0, 1]))
        assert bool(failed.all())

    def test_gradients_along_a_physical_rotation_match_the_projector_form(self) -> None:
        cov_a, cov_b = self._pairs(4, 3)
        index = torch.as_tensor([1, 2, 3, 4])
        generator = torch.Generator().manual_seed(7)
        skew = torch.randn(8, 8, dtype=torch.float64, generator=generator)
        skew = skew - skew.T
        probe = torch.randn(3, 4, 4, dtype=torch.complex128, generator=generator)
        gradients = []
        for route in ("block", "full"):
            theta = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
            rotation = torch.linalg.matrix_exp(theta * skew)
            left = rotation @ cov_a @ rotation.T
            if route == "block":
                value, _ = RobustTransitionCovariance.transition_cov_block(left, cov_b, index)
            else:
                value = RobustTransitionCovariance.transition_cov(left, cov_b)[..., index, :][..., :, index]
            (value * probe).real.sum().backward()
            gradients.append(float(theta.grad))
        assert gradients[0] == pytest.approx(gradients[1], rel=1e-8, abs=1e-10)
