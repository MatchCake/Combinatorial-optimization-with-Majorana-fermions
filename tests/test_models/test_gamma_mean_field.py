from typing import Any, List, Optional, Tuple
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402

from majorana_optimization.maxcut import DenseMaxCutInstance  # noqa: E402
from majorana_optimization.maxcut.fused_symmetric_wick import FusedSymmetricWick  # noqa: E402
from majorana_optimization.models import GammaMeanField  # noqa: E402
from majorana_optimization.orbital_sptm import orthonormal_orbitals  # noqa: E402
from tests.configs import (  # noqa: E402
    ABSOLUTE_TOLERANCE,
    FINITE_DIFFERENCE_TOLERANCE,
)

N_MODES = 4
FILLING = 2


class TestGammaMeanField:

    def test_mean_field_orbital_gradient_matches_finite_differences(self):
        rng = np.random.RandomState(8)
        triangle = np.triu(rng.uniform(size=(N_MODES, N_MODES)), 1)
        adjacency = torch.as_tensor(triangle + triangle.T, dtype=torch.float64)
        generator = torch.Generator().manual_seed(41)
        orbital_param = torch.randn(N_MODES, N_MODES, dtype=torch.float64, generator=generator)
        orbital_param.requires_grad_(True)
        energy = GammaMeanField._zz_energy(adjacency, orthonormal_orbitals(orbital_param), FILLING)
        energy.backward()
        gradient = float(orbital_param.grad[0, 1])

        step = 1e-6

        def shifted_energy(shift: float) -> float:
            shifted = orbital_param.detach().clone()
            shifted[0, 1] += shift
            return float(GammaMeanField._zz_energy(adjacency, orthonormal_orbitals(shifted), FILLING))

        finite_difference = (shifted_energy(step) - shifted_energy(-step)) / (2 * step)
        np.testing.assert_allclose(gradient, finite_difference, atol=FINITE_DIFFERENCE_TOLERANCE)

    def test_the_descent_records_a_learning_curve_per_restart(self) -> None:
        """The mean-field trajectory is kept, not discarded."""
        import numpy as np

        from majorana_optimization.maxcut import DenseMaxCutInstance
        from majorana_optimization.models import GammaMeanField

        n_nodes, n_restarts, ceiling = 8, 3, 40
        adjacency = DenseMaxCutInstance(n_nodes, 0).adjacency
        model = GammaMeanField(
            n_iterations=ceiling,
            n_restarts=n_restarts,
            n_round_hyperplanes=8,
            random_state=0,
        )
        model.fit(adjacency)

        assert sorted(model.loss_history_) == list(range(n_restarts)), "keyed by true restart index"
        for curve in model.loss_history_.values():
            assert 0 < len(curve) <= ceiling, "a restart cannot exceed its ceiling, and must record something"
            assert all(np.isfinite(value) for value in curve)
            assert curve[-1] < curve[0]
        assert float(model.energy()) <= min(min(c) for c in model.loss_history_.values()) + ABSOLUTE_TOLERANCE

        model.fit(adjacency)
        assert sorted(model.loss_history_) == list(range(n_restarts)), "a refit replaces the record"

    @staticmethod
    def _dense_adjacency(n_nodes: int, seed: int):
        """The adjacency of a dense MaxCut instance."""
        from majorana_optimization.maxcut import DenseMaxCutInstance

        return DenseMaxCutInstance(n_nodes, seed).adjacency

    def test_the_thin_qr_reproduces_the_leading_columns_of_the_full_one(self) -> None:
        from majorana_optimization.orbital_sptm import orthonormal_orbitals

        n_nodes, filling = 24, 12
        parameter = torch.randn(n_nodes, n_nodes, dtype=torch.float64)
        full = orthonormal_orbitals(parameter)[:, :filling]
        thin = orthonormal_orbitals(parameter[:, :filling])
        assert torch.allclose(full, thin, atol=1e-14, rtol=0.0)

    @pytest.mark.parametrize("n_nodes,seed", [(10, 1), (16, 7)])
    def test_the_thin_parametrization_reproduces_the_full_one(self, n_nodes: int, seed: int) -> None:
        """The solve on ``N x k`` lands where the solve on ``N x N`` landed, to double precision."""
        adjacency = self._dense_adjacency(n_nodes, seed)

        def solve(full_width: bool):
            model = GammaMeanField(n_iterations=300, n_restarts=3, random_state=0)
            if full_width:
                model._orbital_parameter_width = lambda: n_nodes
            model.fit(adjacency)
            return float(model.energy()), model.cut_size(), model.cut_size_1opt()

        full_energy, full_cut, full_refined = solve(True)
        thin_energy, thin_cut, thin_refined = solve(False)
        assert abs(thin_energy - full_energy) <= 1e-12 * max(abs(full_energy), 1.0)
        assert thin_cut == full_cut
        assert thin_refined == full_refined

    def test_the_thin_draw_is_the_full_draw_sliced(self) -> None:
        """Restart 0 starts at the same orbital either way, because the full matrix is drawn and sliced."""
        n_nodes = 12
        adjacency = self._dense_adjacency(n_nodes, 3)

        def first_loss(full_width: bool):
            model = GammaMeanField(n_iterations=5, n_restarts=2, random_state=0)
            if full_width:
                model._orbital_parameter_width = lambda: n_nodes
            model.fit(adjacency)
            return [curve[0] for _, curve in sorted(model.loss_history_.items())]

        assert first_loss(False) == pytest.approx(first_loss(True), rel=1e-13, abs=1e-15)

    def test_the_initial_parameter_is_the_scaled_slice_of_the_full_draw(self) -> None:
        """Every restart starts exactly where ``(0.1 * seeded_randn(n, n))[:, :k]`` did, with no N x N drawn."""
        from majorana_optimization.models import gamma_mean_field as module
        from majorana_optimization.torch_device import seeded_randn, seeded_randn_leading_columns

        n_nodes, filling, random_state = 40, 20, 5
        adjacency = self._dense_adjacency(n_nodes, 3)
        starts: List[torch.Tensor] = []
        real_adam = torch.optim.Adam

        def capturing_adam(params: Any, **kwargs: Any) -> torch.optim.Adam:
            params = list(params)
            starts.append(params[0].detach().clone())
            return real_adam(params, **kwargs)

        def small_chunks(*args: Any, **kwargs: Any) -> torch.Tensor:
            return seeded_randn_leading_columns(*args, chunk_elements=64, **kwargs)

        model = GammaMeanField(n_iterations=2, n_restarts=2, random_state=random_state)
        with (
            mock.patch.object(torch.optim, "Adam", capturing_adam),
            mock.patch.object(module, "seeded_randn_leading_columns", small_chunks),
        ):
            model.fit(adjacency)
        assert len(starts) == 2
        for restart, start in enumerate(starts):
            full = seeded_randn(n_nodes, n_nodes, seed=random_state * 1000 + restart, dtype=torch.float64)
            assert torch.equal(start, (0.1 * full)[:, :filling])

    def test_each_evaluation_runs_one_qr_and_the_best_is_banked_on_the_host(self) -> None:
        """The best-of reuses the orbitals the energy was computed from; it does not run a second QR."""
        from majorana_optimization.models import gamma_mean_field as module

        n_nodes = 12
        adjacency = self._dense_adjacency(n_nodes, 3)
        real_qr = module.orthonormal_orbitals
        calls: List[Tuple[int, ...]] = []

        def counting_qr(parameter: torch.Tensor) -> torch.Tensor:
            calls.append(tuple(parameter.shape))
            return real_qr(parameter)

        model = GammaMeanField(n_iterations=15, n_restarts=2, random_state=0)
        with mock.patch.object(module, "orthonormal_orbitals", counting_qr):
            model.fit(adjacency)
        n_evaluations = sum(len(curve) for curve in model.loss_history_.values()) + model.n_restarts
        assert len(calls) == n_evaluations
        assert model._orbital_matrix.device.type == "cpu"
        reference = real_qr(torch.randn(n_nodes, n_nodes // 2, dtype=torch.float64))
        assert model._orbital_matrix.stride() == reference.stride()
        assert not model._orbital_matrix.requires_grad

    def test_the_dead_gradient_is_freed_before_the_end_of_restart_evaluation(self) -> None:
        """No gradient is allocated underneath the post-descent evaluation."""
        n_nodes = 10
        adjacency = self._dense_adjacency(n_nodes, 3)
        model = GammaMeanField(n_iterations=6, n_restarts=2, random_state=0)
        real_energy = model._meanfield_energy_and_orbitals
        gradients_seen: List[Optional[torch.Tensor]] = []

        def recording_energy(orbital_param: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            if not torch.is_grad_enabled():
                gradients_seen.append(orbital_param.grad)
            return real_energy(orbital_param)

        model._meanfield_energy_and_orbitals = recording_energy
        model.fit(adjacency)
        assert len(gradients_seen) == model.n_restarts
        assert all(gradient is None for gradient in gradients_seen)

    def test_the_orbital_bank_is_one_host_buffer_overwritten_in_place(self) -> None:
        """The bank is allocated once, holds a copy rather than a view, and never carries a graph."""
        first = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
        second = torch.randn(6, 3, dtype=torch.float64)
        bank = GammaMeanField._bank_orbitals(None, first)
        pointer = bank.data_ptr()
        assert bank.device.type == "cpu"
        assert not bank.requires_grad
        assert torch.equal(bank, first.detach())
        assert pointer != first.data_ptr()
        bank = GammaMeanField._bank_orbitals(bank, second)
        assert bank.data_ptr() == pointer
        assert torch.equal(bank, second)
        second.add_(1.0)
        assert not torch.equal(bank, second)

    @pytest.mark.parametrize("n_nodes", [24, 40])
    def test_lean_memory_agrees_with_the_dense_path_to_rounding(self, n_nodes: int) -> None:
        """The lean path is a different summation order, not a different model: same energy and cut to rounding."""
        adjacency = DenseMaxCutInstance(n_nodes, 2).adjacency
        settings = dict(n_iterations=150, n_restarts=2, random_state=1, n_round_hyperplanes=300)
        dense = GammaMeanField(lean_memory=False, **settings).fit(adjacency)
        lean = GammaMeanField(lean_memory=True, **settings).fit(adjacency)
        assert not dense.lean_memory_ and lean.lean_memory_
        np.testing.assert_allclose(lean.energy_, dense.energy_, rtol=1e-12)
        np.testing.assert_allclose(lean.cut_size_1opt_, dense.cut_size_1opt_, rtol=1e-12)

    def test_lean_memory_switches_on_strictly_above_the_threshold(self) -> None:
        """Automatic by default: dense at and below the threshold, lean above it."""
        settings = dict(n_iterations=3, n_restarts=1, n_round_hyperplanes=8)
        with mock.patch.object(GammaMeanField, "LEAN_MEMORY_MIN_NODES", 20):
            at = GammaMeanField(**settings).fit(DenseMaxCutInstance(20, 0).adjacency)
            above = GammaMeanField(**settings).fit(DenseMaxCutInstance(21, 0).adjacency)
        assert at.lean_memory_ is False and at._adjacency_blocks is None
        assert above.lean_memory_ is True and above._adjacency_blocks is not None
        assert GammaMeanField.LEAN_MEMORY_MIN_NODES == 40000

    def test_a_streamed_read_out_matches_the_resident_one(self) -> None:
        """The GPU read-out multiplies a streamed W tile by tile; on the host the same code must give the same cut."""
        from majorana_optimization.maxcut.host_streamed_adjacency_blocks import (
            HostStreamedAdjacencyBlocks,
        )

        adjacency = DenseMaxCutInstance(30, 4).adjacency
        settings = dict(n_iterations=80, n_restarts=1, random_state=2, n_round_hyperplanes=3000)
        resident = GammaMeanField(lean_memory=True, **settings).fit(adjacency)
        with (
            mock.patch.object(
                GammaMeanField,
                "_build_adjacency_blocks",
                lambda model: HostStreamedAdjacencyBlocks(model.adjacency_, "cpu"),
            ),
            mock.patch.object(FusedSymmetricWick, "DEFAULT_CUDA_BLOCK_SIZE", 7),
        ):
            streamed = GammaMeanField(lean_memory=True, **settings).fit(adjacency)
        assert isinstance(streamed._adjacency_blocks, HostStreamedAdjacencyBlocks)
        assert streamed.energy_ == resident.energy_
        np.testing.assert_allclose(streamed.cut_size_, resident.cut_size_, rtol=1e-12)
        np.testing.assert_allclose(streamed.cut_size_1opt_, resident.cut_size_1opt_, rtol=1e-12)

    def test_lean_memory_steps_adam_on_the_host_with_the_fused_kernel(self) -> None:
        """Lean mode asks for the fused Adam, which allocates no N x k temporaries; dense keeps torch's default."""
        real_adam = torch.optim.Adam
        requested: List[Any] = []

        def recording_adam(params: Any, **kwargs: Any) -> torch.optim.Adam:
            requested.append(kwargs.get("fused"))
            return real_adam(params, **kwargs)

        adjacency = DenseMaxCutInstance(12, 0).adjacency
        settings = dict(n_iterations=4, n_restarts=1, n_round_hyperplanes=8)
        with mock.patch.object(torch.optim, "Adam", recording_adam):
            GammaMeanField(lean_memory=True, **settings).fit(adjacency)
            GammaMeanField(lean_memory=False, **settings).fit(adjacency)
        assert requested == [True, None]

    def test_the_lean_descent_takes_every_gradient_in_one_host_buffer(self) -> None:
        """One dE/dX buffer per restart, installed as ``.grad``, and released before the end-of-restart evaluation."""
        real_step = torch.optim.Adam.step
        buffers: List[int] = []

        def recording_step(optimizer: torch.optim.Adam, *args: Any, **kwargs: Any) -> Any:
            buffers.append(optimizer.param_groups[0]["params"][0].grad.data_ptr())
            return real_step(optimizer, *args, **kwargs)

        adjacency = DenseMaxCutInstance(16, 3).adjacency
        settings = dict(n_iterations=5, n_restarts=2, random_state=0, n_round_hyperplanes=8)
        with mock.patch.object(torch.optim.Adam, "step", recording_step):
            model = GammaMeanField(lean_memory=True, gradient_tolerance=0.0, **settings).fit(adjacency)
        assert len(buffers) == 10
        assert len(set(buffers[:5])) == 1 and len(set(buffers[5:])) == 1
        assert model._gradient_sink is None

    def test_the_orbital_bank_keeps_the_column_major_layout_of_a_qr_factor(self) -> None:
        """A row-major copy of the same values moves the post-fit energy by one ulp, so the layout is kept."""
        column_major = torch.linalg.qr(torch.randn(8, 4, dtype=torch.float64)).Q
        row_major = torch.randn(8, 4, dtype=torch.float64)
        bank = GammaMeanField._bank_orbitals(None, row_major)
        assert bank.stride() == row_major.stride()
        bank = GammaMeanField._bank_orbitals(bank, column_major)
        assert bank.stride() == column_major.stride()
        assert torch.equal(bank, column_major)
        sliced = torch.randn(8, 8, dtype=torch.float64)[:, :4]
        bank = GammaMeanField._bank_orbitals(None, sliced)
        assert bank.is_contiguous()
        assert torch.equal(bank, sliced)
