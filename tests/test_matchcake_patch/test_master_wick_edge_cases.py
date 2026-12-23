from typing import Dict, List, Tuple

import numpy as np
import pennylane as qml
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402
from matchcake.operations import Rxx  # noqa: E402
from matchcake.operations.state_preparation.product_state import (  # noqa: E402
    ProductState,
)
from matchcake.utils._pfaffian import signed_pfaffian_complex  # noqa: E402

from majorana_optimization.graphs import DenseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch import (  # noqa: E402
    LongRangeRxx,
    MonomialStringEngine,
    SwapAugmentedFermionicDevicePatch,
)
from majorana_optimization.models import GammaQaoa, GammaQaoaFswap  # noqa: E402
from tests.configs import ABSOLUTE_TOLERANCE  # noqa: E402
from tests.test_matchcake_patch.test_batched_exact_expvals import (  # noqa: E402
    _ran_device,
)


def _random_complex(generator: np.random.Generator, *shape: int) -> torch.Tensor:
    return torch.as_tensor(generator.normal(size=shape) + 1j * generator.normal(size=shape))


class TestMasterBlockSum:
    """The master Wick matrix against the per-sandwich Wick sum, on random factors and a random contraction."""

    @pytest.fixture(autouse=True)
    def _master_on_cpu(self, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)

    @pytest.fixture(scope="class")
    def engine(self):
        _, device = _ran_device("dense", 5, 2, 4)
        return device.string_engine

    @staticmethod
    def _supports(engine: MonomialStringEngine, generator: np.random.Generator, term_modes: List[Tuple[int, ...]]):
        owned = [
            (
                0,
                complex(generator.normal(), generator.normal()),
                engine._vectors_to_tensor([engine._eye[mode] for mode in modes]),
            )
            for modes in term_modes
        ]
        return engine._termwise_supports(owned)

    def _compare(self, engine, term_modes, bra_length, ket_length, shape, pad, monkeypatch, zero_ket_row=False):
        monkeypatch.setattr(MonomialStringEngine, "PAD_PFAFFIANS", pad)
        generator = np.random.default_rng(0)
        n_jobs, n_bras, n_kets = shape
        dim = engine.dim
        contraction = _random_complex(generator, dim, dim)
        bras = _random_complex(generator, n_jobs, n_bras, bra_length, dim)
        kets = _random_complex(generator, n_jobs, n_kets, ket_length, dim)
        if zero_ket_row:
            kets[:, :, 0, :] = 0.0
        bra_coefficients, ket_coefficients = _random_complex(generator, n_jobs, n_bras), _random_complex(
            generator, n_jobs, n_kets
        )
        supports = self._supports(engine, generator, term_modes)
        lengths = {
            size: bra_length + size + ket_length for size in supports if (bra_length + size + ket_length) % 2 == 0
        }
        plan = engine._master_plan(supports, lengths)
        assert plan is not None
        obtained = engine._master_block_sum(
            bra_coefficients,
            bras,
            ket_coefficients,
            kets,
            supports,
            lengths,
            plan,
            lambda tensor: tensor,
            contraction,
            1,
        )
        expected = torch.zeros(1, dtype=obtained.dtype)
        for size, length in lengths.items():
            owners, weights, stacked = supports[size]
            if length == 0:
                pair_weights = (torch.conj(bra_coefficients)[:, :, None] * ket_coefficients[:, None, :]).sum()
                expected = expected.index_add(0, owners, weights * pair_weights)
            else:
                expected = expected + engine._termwise_block_sum(
                    bra_coefficients, bras, ket_coefficients, kets, owners, weights, stacked, contraction, 1
                )
        scale = max(1.0, float(expected.abs().max()))
        assert float((obtained - expected).abs().max()) / scale < 1e-10

    @pytest.mark.parametrize("pad", [True, False])
    @pytest.mark.parametrize("shape", [(1, 1, 1), (3, 2, 3), (2, 4, 1)])
    @pytest.mark.parametrize(
        "term_modes, bra_length, ket_length",
        [
            ([(1, 2, 3, 4)], 2, 2),
            ([(0, 1), (1, 2, 3, 4), (0, 1, 2, 3, 4, 5)], 2, 2),
            ([(0, 1, 11), (2, 11), (0, 2, 3, 11)], 1, 1),
            ([(11,)], 1, 2),
            ([(), (0, 1), (2, 3, 4, 5)], 2, 4),
            ([(), (0, 1)], 0, 0),
            ([(0, 1), (0, 1), (1, 2), (0, 2)], 2, 2),
            ([(0, 1), (2, 3), (4, 5)], 3, 1),
            ([(1, 2, 3)], 0, 3),
        ],
    )
    def test_the_master_matches_the_per_sandwich_wick_sum(
        self, engine, term_modes, bra_length, ket_length, shape, pad, monkeypatch
    ):
        self._compare(engine, term_modes, bra_length, ket_length, shape, pad, monkeypatch)

    @pytest.mark.parametrize("pad", [True, False])
    def test_a_singular_sandwich_keeps_its_value(self, engine, pad, monkeypatch):
        self._compare(engine, [(0, 1), (1, 2, 3, 4)], 2, 2, (2, 2, 3), pad, monkeypatch, zero_ket_row=True)

    @staticmethod
    def _plan(engine: MonomialStringEngine, factors: List[List[torch.Tensor]], requires_grad: bool = False):
        owned = [(0, 1.0 + 0j, engine._vectors_to_tensor(vectors)) for vectors in factors]
        supports: Dict[int, tuple] = engine._termwise_supports(owned)
        if requires_grad:
            size = next(iter(supports))
            owners, weights, stacked = supports[size]
            supports[size] = (owners, weights, stacked.clone().requires_grad_(True))
        return engine._master_plan(supports, {size: 4 + size for size in supports})

    def test_the_planner_declines_everything_but_ascending_unit_vectors(self, engine):
        eye = engine._eye
        assert self._plan(engine, [[eye[1], eye[2]]]) is not None
        assert self._plan(engine, [[eye[3], eye[1]]]) is None
        assert self._plan(engine, [[eye[2], eye[2]]]) is None
        assert self._plan(engine, [[2 * eye[1], eye[2]]]) is None
        assert self._plan(engine, [[(eye[1] + eye[2]) / 2**0.5, eye[3]]]) is None
        assert self._plan(engine, [[1j * eye[1], eye[2]]]) is None
        assert self._plan(engine, [[eye[1], eye[2]]], requires_grad=True) is None
        assert self._plan(engine, [[]]) is None


class TestPaddedPfaffian:
    """Padding a term with copies of ``[[0, 1], [-1, 0]]`` must leave its Pfaffian and its gradient alone."""

    @staticmethod
    def _skew(generator: np.random.Generator, size: int) -> torch.Tensor:
        matrix = _random_complex(generator, size, size)
        return matrix - matrix.T

    @staticmethod
    def _padded(matrix: torch.Tensor, copies: int) -> torch.Tensor:
        pad = torch.zeros(2 * copies, 2 * copies, dtype=matrix.dtype)
        for index in range(copies):
            pad[2 * index, 2 * index + 1], pad[2 * index + 1, 2 * index] = 1.0, -1.0
        return torch.block_diag(matrix, pad)

    @pytest.mark.parametrize("size", [2, 4, 6])
    @pytest.mark.parametrize("copies", [1, 2, 3, 5])
    def test_the_padding_has_pfaffian_plus_one(self, size, copies):
        matrix = self._skew(np.random.default_rng(size), size)
        expected = signed_pfaffian_complex(matrix[None])
        obtained = signed_pfaffian_complex(self._padded(matrix, copies)[None])
        torch.testing.assert_close(obtained, expected, atol=1e-12, rtol=1e-12)

    def test_the_padding_leaves_the_gradient_of_a_singular_matrix_alone(self):
        generator = np.random.default_rng(3)
        singular = self._skew(generator, 6)
        singular[:, 2] = 0.0
        singular[2, :] = 0.0
        gradients = []
        for copies in (0, 2):
            leaf = singular.clone().requires_grad_(True)
            matrix = leaf - leaf.transpose(-1, -2)
            value = signed_pfaffian_complex((self._padded(matrix, copies) if copies else matrix)[None])
            gradients.append(torch.autograd.grad(torch.real(value).sum(), leaf)[0])
        torch.testing.assert_close(gradients[1], gradients[0], atol=1e-10, rtol=1e-8)


class TestMasterWickOnMaskedProductStates:
    """Odd-weight and complex-weighted observables through the master path, against the dense statevector."""

    @pytest.fixture(autouse=True)
    def _master_on_cpu(self, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)

    def test_odd_and_mixed_observables_match_the_statevector(self):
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
        dense = qml.device("default.qubit", wires=n_qubits)
        observables = [
            qml.Y(1),
            qml.X(3),
            qml.Y(3),
            qml.Z(1),
            qml.X(0) @ qml.X(3),
            qml.sum(2.0 * qml.Identity(0), qml.X(0) @ qml.X(2)),
            qml.sum(0.4 * qml.Y(1), 0.7 * (qml.Y(1) @ qml.Z(2) @ qml.Y(3)), qml.Z(1), 0.3 * qml.X(3)),
        ]
        device = SwapAugmentedFermionicDevicePatch(wires=n_qubits, prune_tol=0.0)
        device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
        assert device.branch_state.string_pair_mask.any()
        for observable in observables:

            @qml.qnode(dense)
            def circuit():
                qml.StatePrep(initial, wires=range(n_qubits))
                for op in ops[1:]:
                    if isinstance(op, LongRangeRxx):
                        qml.IsingXX(op.theta, wires=op.wires)
                    else:
                        qml.apply(op)
                return qml.expval(observable)

            assert float(qml.math.real(device.exact_expval(observable))) == pytest.approx(float(circuit()), abs=1e-9)


class TestMasterJobBlock:
    """The block planner's master-Wick candidate: never empty, never a change of value, and only where it applies."""

    @pytest.fixture(scope="class")
    def engine(self) -> MonomialStringEngine:
        _, device = _ran_device("dense", 5, 2, 4)
        return device.string_engine

    @staticmethod
    def _energy_and_gradient(model_class: type, n_nodes: int = 6, chi_threshold: int = 8) -> Tuple[float, np.ndarray]:
        """The optimization energy and its gradient with respect to the angles of a small dense instance.

        :param model_class: the gammaQAOA model class.
        :param n_nodes: graph size.
        :param chi_threshold: Gaussian-rank budget.
        :return: the energy and the concatenated ``gamma``, ``beta`` gradient.
        :rtype: Tuple[float, np.ndarray]
        """
        model = model_class(
            chi_threshold=chi_threshold, n_layers=2, n_iterations=1, random_state=0
        )
        model._set_parameters(
            torch.as_tensor(DenseGraphInstance(n_nodes=n_nodes, seed=3).adjacency, dtype=torch.float64)
        )
        generator = np.random.RandomState(0)
        model.gamma_ = torch.nn.Parameter(torch.as_tensor(generator.uniform(0.1, 0.9, 2)))
        model.beta_ = torch.nn.Parameter(torch.as_tensor(generator.uniform(0.1, 0.9, 2)))
        energy = model()
        gradients = torch.autograd.grad(energy, [model.gamma_, model.beta_])
        return float(energy.detach()), torch.cat([gradient.reshape(-1) for gradient in gradients]).numpy()

    @pytest.mark.parametrize("budget", [0, -5, 1, 1000, 2 * 1024**3])
    @pytest.mark.parametrize("n_pair_rows", [0, 1, 10**6])
    @pytest.mark.parametrize("lead_length", [0, 1, 80])
    def test_the_block_is_at_least_one_job_for_any_budget(
        self, engine, budget, n_pair_rows, lead_length, monkeypatch
    ) -> None:
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", budget)
        block = engine._master_job_block(n_pair_rows, lead_length)
        assert isinstance(block, int) and block >= 1

    def test_the_block_shrinks_with_the_strings_and_grows_with_the_budget(self, engine, monkeypatch) -> None:
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 1024**3)
        assert engine._master_job_block(1, 8) >= engine._master_job_block(4, 8) >= engine._master_job_block(64, 8)
        assert engine._master_job_block(2, 4) >= engine._master_job_block(2, 40)
        smaller_budget = engine._master_job_block(2, 40)
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 2 * 1024**3)
        assert engine._master_job_block(2, 40) >= smaller_budget

    @pytest.mark.parametrize(
        "fraction, expected", [(0.25, 20 * 10**9), (0.5, 40 * 10**9), (1.0, 80 * 10**9), (None, 7)]
    )
    def test_the_block_target_is_a_share_of_the_card_on_a_gpu_and_the_constant_elsewhere(
        self, engine, fraction, expected, monkeypatch
    ) -> None:
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 7)
        monkeypatch.setattr(MonomialStringEngine, "GPU_TARGET_FRACTION", fraction)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda device: type("Card", (), {"total_memory": 80 * 10**9})()
        )
        assert engine._target_bytes() == 7
        monkeypatch.setattr(engine, "_device", torch.device("cuda", 0))
        assert engine._target_bytes() == expected
        if fraction is not None:
            assert engine._termwise_job_block(1, 1, 8) == max(
                1, expected // (engine.LIVE_SANDWICH_TENSORS * 8 * max(8, engine.dim) * 16)
            )
            assert engine._master_job_block(1, 8) >= 1

    @pytest.mark.parametrize("model_class", [GammaQaoa, GammaQaoaFswap])
    def test_blocks_of_one_job_change_neither_the_energy_nor_the_gradient(self, model_class, monkeypatch) -> None:
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)
        sizes: List[int] = []
        original = MonomialStringEngine._termwise_blocks

        def spy(self, jobs, supports):
            plan = original(self, jobs, supports)
            sizes.extend(min(stop, len(lists[0])) - start for lists, start, stop, _ in plan)
            return plan

        monkeypatch.setattr(MonomialStringEngine, "_termwise_blocks", spy)
        wide_energy, wide_gradient = self._energy_and_gradient(model_class)
        wide_sizes, sizes[:] = list(sizes), []
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 1)
        narrow_energy, narrow_gradient = self._energy_and_gradient(model_class)
        assert set(sizes) == {1} and max(wide_sizes) > 1, "the two jobs must really differ in their blocks"
        assert narrow_energy == pytest.approx(wide_energy, abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(narrow_gradient, wide_gradient, atol=ABSOLUTE_TOLERANCE)

    def test_a_call_that_never_takes_the_master_path_is_not_throttled_by_its_budget(self, monkeypatch) -> None:
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)
        monkeypatch.setattr(MonomialStringEngine, "MERGE_SIGNATURES", False)
        monkeypatch.setattr(SwapAugmentedFermionicDevicePatch, "JOINT_STATE_NORM", False)
        captured: List[tuple] = []
        original = MonomialStringEngine._termwise_blocks

        def spy(self, jobs, supports):
            if tuple(supports) == (0,):
                captured.append((self, jobs, supports))
            return original(self, jobs, supports)

        monkeypatch.setattr(MonomialStringEngine, "_termwise_blocks", spy)
        self._energy_and_gradient(GammaQaoa)
        engine, jobs, supports = captured[0]
        assert engine._master_plan(supports, {0: 4}) is None, "an identity-only call is evaluated per sandwich"
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 1024**2)
        with_master_candidate = len(original(engine, jobs, supports))
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK", False)
        without_master_candidate = len(original(engine, jobs, supports))
        assert with_master_candidate == without_master_candidate
