import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
import torch  # noqa: E402
from matchcake.devices.swap_injection.branch_observables import transition_cov as matchcake_transition_cov  # noqa: E402

from majorana_optimization.matchcake_patch import (  # noqa: E402
    SwapAugmentedFermionicDevicePatch,
    pair_ratio_matrix,
)
from majorana_optimization.matchcake_patch.pair_ratio import pair_chunk_size  # noqa: E402
from tests.configs import ABSOLUTE_TOLERANCE, LOOSE_TOLERANCE  # noqa: E402


def _prepared_device(n: int, ops: list) -> SwapAugmentedFermionicDevicePatch:
    device = SwapAugmentedFermionicDevicePatch(wires=n)
    device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops) + 4)
    device.branch_state
    return device


def _statevector(ops: list, n: int) -> np.ndarray:
    device = qml.device("default.qubit", wires=n)

    @qml.qnode(device)
    def circuit():
        for op in ops:
            qml.apply(op)
        return qml.state()

    return np.asarray(circuit())


def _swap_branch_statevectors(base_ops: list, histories: list, event_wires: list, n: int) -> list:
    from matchcake.operations import fSWAP

    wire_order = list(range(n))
    base = np.asarray(qml.math.toarray(_statevector(base_ops, n))).astype(complex)
    occupied = np.asarray(
        qml.math.toarray(qml.matrix(qml.Projector(np.array([1, 1]), wires=list(event_wires)), wire_order=wire_order))
    ).astype(complex)
    fswap_matrix = np.asarray(
        qml.math.toarray(qml.matrix(fSWAP(wires=list(event_wires)), wire_order=wire_order))
    ).astype(complex)
    branches = []
    for history in histories:
        state = occupied @ base if history[0] == 1 else base
        branches.append(fswap_matrix @ state)
    return branches


def _orthogonal_covariance(n_modes: int, seed: int) -> torch.Tensor:
    """A real antisymmetric orthogonal covariance ``Q J Q^T`` -- the structure branch covariances carry.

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


class TestPairRatioMatrix:
    def test_single_branch_ratio_equals_statevector_expectation(self):
        n = 5
        from matchcake.operations import Rxx

        ops = [qml.BasisState(np.array([0, 1, 0, 1, 0]), wires=range(n))]
        ops += [Rxx(0.4, wires=[1, 2]), Rxx(-0.9, wires=[3, 4])]
        device = _prepared_device(n, ops)
        state = _statevector(
            [qml.BasisState(np.array([0, 1, 0, 1, 0]), wires=range(n))]
            + [qml.IsingXX(0.4, wires=[1, 2]), qml.IsingXX(-0.9, wires=[3, 4])],
            n,
        )
        for wire_i, wire_j in ((0, 3), (0, 4), (2, 4), (1, 2)):
            observable = qml.prod(qml.X(wire_i), qml.X(wire_j))
            matrix = observable.matrix(wire_order=list(range(n)))
            expected = np.real_if_close(np.conj(state) @ (matrix @ state))
            branch_state = device.branch_state
            ratio = pair_ratio_matrix(branch_state.cov, observable, list(range(n)), marker=branch_state.marker)
            np.testing.assert_allclose(
                complex(torch.as_tensor(ratio)[0, 0]), complex(expected), atol=ABSOLUTE_TOLERANCE
            )

    def test_ratio_matrix_is_hermitian_over_branches(self):
        from matchcake.operations import Rxx

        n = 4
        ops = [
            qml.BasisState(np.array([1, 0, 1, 0]), wires=range(n)),
            Rxx(0.5, wires=[0, 1]),
            Rxx(0.7, wires=[2, 3]),
            qml.SWAP(wires=[1, 2]),
        ]
        device = _prepared_device(n, ops)
        branch_state = device.branch_state
        assert branch_state.chi >= 2
        observable = qml.prod(qml.X(0), qml.X(3))
        ratio = torch.as_tensor(
            pair_ratio_matrix(branch_state.cov, observable, list(range(n)), marker=branch_state.marker)
        )
        np.testing.assert_allclose(ratio, ratio.conj().transpose(0, 1).resolve_conj(), atol=ABSOLUTE_TOLERANCE)

    def test_off_diagonal_ratios_match_statevector(self):
        from matchcake.operations import Rxx

        n = 4
        base_ops = [
            qml.BasisState(np.array([1, 0, 1, 0]), wires=range(n)),
            Rxx(1.0, wires=[0, 1]),
            Rxx(0.7, wires=[2, 3]),
            Rxx(0.3, wires=[1, 2]),
        ]
        device = _prepared_device(n, base_ops + [qml.SWAP(wires=[1, 2])])
        branch_state = device.branch_state
        chi = branch_state.chi
        assert chi >= 2
        assert not branch_state.string_pair_mask.any()
        branches = _swap_branch_statevectors(base_ops, branch_state.histories, [1, 2], n)

        largest_off_diagonal = 0.0
        for wire_i, wire_j in ((0, 1), (1, 2), (2, 3), (0, 2), (1, 3)):
            observable = qml.prod(qml.X(wire_i), qml.X(wire_j))
            matrix = np.asarray(qml.math.toarray(observable.matrix(wire_order=list(range(n))))).astype(complex)
            expected = np.zeros((chi, chi), dtype=complex)
            for index_a in range(chi):
                for index_b in range(chi):
                    overlap = np.conj(branches[index_a]) @ branches[index_b]
                    expected[index_a, index_b] = (np.conj(branches[index_a]) @ (matrix @ branches[index_b])) / overlap
            ratio = torch.as_tensor(
                pair_ratio_matrix(branch_state.cov, observable, list(range(n)), marker=branch_state.marker)
            )
            np.testing.assert_allclose(np.asarray(ratio.resolve_conj()), expected, atol=ABSOLUTE_TOLERANCE)
            largest_off_diagonal = max(largest_off_diagonal, abs(expected[0, 1]))
        assert largest_off_diagonal > LOOSE_TOLERANCE

    def test_survives_a_gesdd_failure_without_the_installed_context(self, monkeypatch):
        covariances = torch.stack([_orthogonal_covariance(3, seed=seed) for seed in (30, 31)])
        wires = list(range(3))
        observable = qml.prod(qml.X(0), qml.X(1))
        expected = pair_ratio_matrix(covariances, observable, wires)

        def failing_pinv(*args, **kwargs):
            raise torch.linalg.LinAlgError("linalg.svd: failed to converge")

        monkeypatch.setattr(torch.linalg, "pinv", failing_pinv)
        with pytest.raises(torch.linalg.LinAlgError):
            matchcake_transition_cov(covariances[:, None], covariances[None, :])
        obtained = pair_ratio_matrix(covariances, observable, wires)
        np.testing.assert_allclose(
            np.asarray(obtained.resolve_conj()), np.asarray(expected.resolve_conj()), atol=ABSOLUTE_TOLERANCE
        )

    def test_a_fully_masked_grid_keeps_the_covariance_batch_axes(self):
        wires = list(range(3))
        observable = qml.prod(qml.X(0), qml.X(2))
        stacked = torch.stack([_orthogonal_covariance(3, seed=seed) for seed in (50, 51, 52, 53, 54, 55)])
        batched = stacked.reshape(2, 3, 6, 6)
        evaluated = pair_ratio_matrix(batched, observable, wires)
        masked = pair_ratio_matrix(batched, observable, wires, pair_mask=np.ones((2, 2), dtype=bool))
        assert tuple(evaluated.shape) == (2, 2, 3)
        assert tuple(masked.shape) == (2, 2, 3)
        np.testing.assert_array_equal(masked.numpy(), 0.0)
        unbatched = pair_ratio_matrix(stacked[:2], observable, wires, pair_mask=np.ones((2, 2), dtype=bool))
        assert tuple(unbatched.shape) == (2, 2)


class TestPairRatioChunking:
    """The pair axis is walked in blocks; the result must not depend on the block size."""

    @staticmethod
    def _covariances(n_branches, n_qubits=3):
        return torch.stack([_orthogonal_covariance(n_qubits, seed=seed) for seed in range(40, 40 + n_branches)])

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 1000])
    def test_every_chunk_size_reproduces_the_single_grid_build(self, chunk_size):
        covariances = self._covariances(6)
        wires = list(range(3))
        observable = qml.prod(qml.X(0), qml.X(1))
        expected = pair_ratio_matrix(covariances, observable, wires, chunk_size=10**6)
        obtained = pair_ratio_matrix(covariances, observable, wires, chunk_size=chunk_size)
        np.testing.assert_allclose(
            np.asarray(obtained.resolve_conj()), np.asarray(expected.resolve_conj()), atol=ABSOLUTE_TOLERANCE
        )

    def test_the_default_matches_an_explicit_single_grid(self):
        covariances = self._covariances(5)
        wires = list(range(3))
        observable = qml.prod(qml.X(0), qml.X(1))
        np.testing.assert_allclose(
            np.asarray(pair_ratio_matrix(covariances, observable, wires).resolve_conj()),
            np.asarray(pair_ratio_matrix(covariances, observable, wires, chunk_size=10**6).resolve_conj()),
            atol=ABSOLUTE_TOLERANCE,
        )

    def test_chunking_preserves_hermiticity(self):
        covariances = self._covariances(5)
        obtained = pair_ratio_matrix(covariances, qml.prod(qml.X(0), qml.X(1)), list(range(3)), chunk_size=2)
        np.testing.assert_allclose(
            np.asarray(obtained.resolve_conj()),
            np.asarray(obtained.conj().T.resolve_conj()),
            atol=ABSOLUTE_TOLERANCE,
        )

    def test_a_single_branch_still_works(self):
        covariances = self._covariances(1)
        obtained = pair_ratio_matrix(covariances, qml.prod(qml.X(0), qml.X(1)), list(range(3)), chunk_size=1)
        assert tuple(obtained.shape) == (1, 1)

    @pytest.mark.parametrize(
        "dim, target, expected",
        [
            (10, 160_000, 10),
            (10, 16_000, 1),
            (30, 2 * 1024**3, 14_913),
            (0, 1024, 6),
        ],
    )
    def test_pair_chunk_size_tracks_the_memory_target(self, dim, target, expected):
        assert pair_chunk_size(dim, target) == expected

    def test_pair_chunk_size_halves_when_the_target_halves(self):
        assert pair_chunk_size(22, 2 * 1024**3) == 2 * pair_chunk_size(22, 1024**3)

    def test_pair_chunk_size_is_never_zero(self):
        assert pair_chunk_size(4096, 1) == 1
