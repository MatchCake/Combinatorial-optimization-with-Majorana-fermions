from typing import List, Tuple

import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
import torch  # noqa: E402
from matchcake.devices.swap_injection.string_engine import CzStringEngine  # noqa: E402
from matchcake.operations import Rxx  # noqa: E402
from matchcake.operations.state_preparation.product_state import (  # noqa: E402
    ProductState,
)

from majorana_optimization.matchcake_patch import (  # noqa: E402
    LongRangeRxx,
    MonomialStringEngine,
    RobustTransitionCovariance,
    SwapAugmentedFermionicDevicePatch,
)
from majorana_optimization.matchcake_patch.pair_ratio import (  # noqa: E402
    _transition_cov_support_block,
)
from tests.configs import ABSOLUTE_TOLERANCE  # noqa: E402
from tests.test_matchcake_patch.test_batched_exact_expvals import (  # noqa: E402
    _ran_device,
)
from tests.test_matchcake_patch.test_swap_augmented_fermionic_device_patch import (  # noqa: E402
    _statevector_expval,
)


class TestHermitianHalvingMasks:
    """The halved masked-pair sum against matchcake's un-halved loop, on masks the device never builds itself."""

    @staticmethod
    def _masked_state() -> Tuple[object, object, List[Tuple[int, ...]], qml.operation.Operator]:
        _, device = _ran_device("dense", 5, 2, 4)
        branch = device.branch_state
        observable = qml.sum(*[(1.0 + 0.2 * index) * (qml.X(0) @ qml.X(index)) for index in range(1, 5)])
        return device, device.string_engine, branch.histories, observable

    @staticmethod
    def _ours_and_stock(
        device: object, engine: object, histories: list, observable: object, mask: np.ndarray, track_grad: bool
    ) -> tuple:
        wires = list(device.wires)
        with torch.set_grad_enabled(track_grad):
            ours = float(torch.as_tensor(engine.branch_pair_hamiltonian_expval(observable, wires, histories, mask)))
        stock = float(
            torch.as_tensor(CzStringEngine.branch_pair_hamiltonian_expval(engine, observable, wires, histories, mask))
        )
        return ours, stock

    @pytest.mark.parametrize("track_grad", [True, False])
    def test_a_symmetric_mask_with_a_masked_diagonal_matches_the_stock_loop(self, track_grad):
        device, engine, histories, observable = self._masked_state()
        chi = len(histories)
        generator = np.random.default_rng(0)
        mask = generator.random((chi, chi)) < 0.5
        mask = mask | mask.T
        np.fill_diagonal(mask, True)
        ours, stock = self._ours_and_stock(device, engine, histories, observable, mask, track_grad)
        assert ours == pytest.approx(stock, abs=ABSOLUTE_TOLERANCE)

    @pytest.mark.parametrize("track_grad", [True, False])
    def test_an_asymmetric_mask_is_not_halved(self, track_grad):
        device, engine, histories, observable = self._masked_state()
        chi = len(histories)
        for mask in (np.triu(np.ones((chi, chi), dtype=bool), 1), np.random.default_rng(1).random((chi, chi)) < 0.5):
            ours, stock = self._ours_and_stock(device, engine, histories, observable, mask, track_grad)
            assert ours == pytest.approx(stock, abs=ABSOLUTE_TOLERANCE)

    def test_odd_weight_observables_on_a_masked_state_match_the_statevector(self):
        n_qubits = 4
        amplitudes = np.array([[1, 0], [0.6, 0.8j], [0, 1], [0.8, 0.6]], dtype=complex)
        ops = [
            ProductState(amplitudes, wires=range(n_qubits)),
            LongRangeRxx(0.9, wires=[0, 2]),
            Rxx(0.7, wires=[1, 2]),
            LongRangeRxx(0.6, wires=[1, 3]),
            qml.RZ(0.5, wires=3),
        ]
        initial = np.array([1.0 + 0j])
        for amplitude in amplitudes:
            initial = np.kron(initial, amplitude)
        device = SwapAugmentedFermionicDevicePatch(wires=n_qubits, prune_tol=0.0)
        device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
        assert device.branch_state.string_pair_mask.any()
        for observable in (qml.Y(1), qml.X(3), qml.Y(3), qml.Z(1)):
            reference = self._dense_expval(ops[1:], observable, n_qubits, initial)
            assert abs(reference) > 1e-3, "the case must have a nonzero expectation to be testing anything"
            obtained = float(qml.math.real(device.exact_expval(observable)))
            assert obtained == pytest.approx(reference, abs=ABSOLUTE_TOLERANCE)

    @staticmethod
    def _dense_expval(ops: list, observable: object, n_qubits: int, initial: np.ndarray) -> float:
        dense = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dense)
        def circuit():
            qml.StatePrep(initial, wires=range(n_qubits))
            for op in ops:
                if isinstance(op, LongRangeRxx):
                    qml.IsingXX(op.theta, wires=op.wires)
                else:
                    qml.apply(op)
            return qml.expval(observable)

        return float(circuit())


class TestFrameRunsAcrossCzEvents:
    """A CZ between two monomial events of one frame is a barrier: the two cannot be multiplied out."""

    @staticmethod
    def _ops() -> list:
        return [
            qml.BasisState(np.zeros(4, dtype=int), wires=range(4)),
            Rxx(0.8, wires=[0, 1]),
            Rxx(0.6, wires=[2, 3]),
            LongRangeRxx(0.9, wires=[0, 2]),
            qml.CZ(wires=[0, 1]),
            LongRangeRxx(0.7, wires=[1, 3]),
            qml.CZ(wires=[2, 3]),
            LongRangeRxx(0.5, wires=[0, 3]),
        ]

    @pytest.mark.parametrize("compress", [True, False])
    def test_the_energy_is_exact_with_and_without_compression(self, compress):
        ops = self._ops()
        observable = qml.sum(*[(1.0 + 0.1 * index) * (qml.X(0) @ qml.X(index)) for index in range(1, 4)], qml.Z(2))
        original = MonomialStringEngine.COMPRESS_FRAME_RUNS
        try:
            MonomialStringEngine.COMPRESS_FRAME_RUNS = compress
            device = SwapAugmentedFermionicDevicePatch(wires=4, prune_tol=0.0)
            device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
            assert device.branch_state.string_pair_mask.any(), "the masked (string-engine) path must be engaged"
            obtained = float(qml.math.real(device.exact_expval(observable)))
        finally:
            MonomialStringEngine.COMPRESS_FRAME_RUNS = original
        assert obtained == pytest.approx(_statevector_expval(ops, observable, 4), abs=ABSOLUTE_TOLERANCE)


class TestTransitionBlockFailureHandling:
    """One singular pair in a batch must be recomputed, and must not poison the gradient of its healthy neighbours."""

    @staticmethod
    def _covariance(n_modes: int, seed: int) -> torch.Tensor:
        generator = np.random.default_rng(seed)
        orthogonal, _ = np.linalg.qr(generator.normal(size=(2 * n_modes, 2 * n_modes)))
        symplectic = np.zeros((2 * n_modes, 2 * n_modes))
        for mode in range(n_modes):
            symplectic[2 * mode, 2 * mode + 1], symplectic[2 * mode + 1, 2 * mode] = 1.0, -1.0
        return torch.as_tensor(orthogonal @ symplectic @ orthogonal.T)

    @classmethod
    def _pairs(cls) -> Tuple[torch.Tensor, torch.Tensor]:
        cov_a = torch.stack([cls._covariance(4, seed) for seed in range(3)])
        cov_b = torch.stack([cls._covariance(4, 40 + seed) for seed in range(3)])
        cov_b[1] = -cov_a[1]
        return cov_a, cov_b

    def test_a_failed_pair_is_recomputed_through_the_projector_form(self):
        cov_a, cov_b = self._pairs()
        support = torch.as_tensor([0, 1, 2, 3])
        obtained = _transition_cov_support_block(cov_a, cov_b, support, None)
        expected = RobustTransitionCovariance.transition_cov(cov_a, cov_b)[..., support, :][..., :, support]
        assert bool(torch.isfinite(obtained).all())
        np.testing.assert_allclose(obtained.numpy(), expected.numpy(), atol=1e-10)

    def test_a_failed_pair_does_not_poison_the_gradient_of_the_healthy_ones(self):
        cov_a, cov_b = self._pairs()
        support = torch.as_tensor([0, 1, 2, 3])
        healthy = [0, 2]
        probe = torch.randn(3, 4, 4, dtype=torch.complex128, generator=torch.Generator().manual_seed(3))
        batch = cov_a.clone().requires_grad_(True)
        block = _transition_cov_support_block(batch, cov_b, support, None)
        (block[healthy] * probe[healthy]).real.sum().backward()
        alone = cov_a[healthy].clone().requires_grad_(True)
        block = _transition_cov_support_block(alone, cov_b[healthy], support, None)
        (block * probe[healthy]).real.sum().backward()
        assert bool(torch.isfinite(batch.grad).all())
        np.testing.assert_allclose(batch.grad[healthy].numpy(), alone.grad.numpy(), atol=1e-12)
