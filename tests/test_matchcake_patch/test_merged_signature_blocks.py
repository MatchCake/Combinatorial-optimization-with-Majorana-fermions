from typing import List

import numpy as np
import pennylane as qml
import pytest

pytest.importorskip("matchcake")

import torch  # noqa: E402
from matchcake.operations import Rxx  # noqa: E402
from matchcake.operations.state_preparation.product_state import (  # noqa: E402
    ProductState,
)

import majorana_optimization.models as models  # noqa: E402
from majorana_optimization.graphs import DenseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch import (  # noqa: E402
    LongRangeRxx,
    MonomialStringEngine,
    PaddedLeadMaster,
    SwapAugmentedFermionicDevicePatch,
)
from tests.configs import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE  # noqa: E402
from tests.test_matchcake_patch.test_batched_exact_expvals import (  # noqa: E402
    _correlation_observables,
    _ran_device,
)


class TestMergedSignatureBlocks:
    """String pairs of different lengths in the same block (``MERGE_SIGNATURES``): the same values and gradients as the
    per-signature plan, in fewer blocks.
    """

    @pytest.fixture(autouse=True)
    def _master_on_cpu(self, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)

    @staticmethod
    def _energy_and_gradient(model_name: str, n_nodes: int = 7, n_layers: int = 2, chi: int = 16):
        adjacency = torch.as_tensor(DenseGraphInstance(n_nodes=n_nodes, seed=0).adjacency, dtype=torch.float64)
        model = getattr(models, model_name)(
            chi_threshold=chi, n_layers=n_layers, n_iterations=1, random_state=0
        )
        model._set_parameters(adjacency)
        energy = model()
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
        return float(energy.detach()), gradient.numpy()

    @staticmethod
    def _termwise(device, observables) -> np.ndarray:
        branch, engine = device.branch_state, device.string_engine
        with torch.no_grad():
            values = engine.branch_pair_termwise_expvals(
                observables, list(device.wires), branch.histories, branch.string_pair_mask
            )
        return np.asarray(qml.math.toarray(values), dtype=float)

    @pytest.mark.parametrize("lead, pad", [(True, True), (False, True), (False, False)])
    @pytest.mark.parametrize(
        "graph, n_nodes, n_layers, chi",
        [("dense", 6, 2, 8), ("sparse", 6, 2, 8), ("dense", 5, 3, 16), ("dense", 7, 2, 32), ("dense", 8, 2, 16)],
    )
    def test_termwise_values_match_the_per_signature_plan(self, graph, n_nodes, n_layers, chi, lead, pad, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "LEAD_ELIMINATION", lead)
        monkeypatch.setattr(MonomialStringEngine, "PAD_PFAFFIANS", pad)
        _, device = _ran_device(graph, n_nodes, n_layers, chi)
        observables = _correlation_observables(device.num_wires) + [
            qml.Z(0),
            qml.Y(1),
            qml.X(device.num_wires - 1),
            qml.Identity(0),
            qml.X(0) @ qml.Y(1),
            qml.sum(0.4 * qml.Y(1), 0.7 * (qml.X(0) @ qml.X(2)), 2.0 * qml.Identity(0)),
        ]
        merged_blocks: List[int] = []
        original = MonomialStringEngine._merged_block_sum

        def spy(self, lists, start, stop, *args):
            merged_blocks.append(min(stop, len(lists[0])) - start)
            return original(self, lists, start, stop, *args)

        monkeypatch.setattr(MonomialStringEngine, "_merged_block_sum", spy)
        values = {}
        for merged in (False, True):
            monkeypatch.setattr(MonomialStringEngine, "MERGE_SIGNATURES", merged)
            values[merged] = self._termwise(device, observables)
        assert merged_blocks, "no block was merged, so this test would prove nothing"
        np.testing.assert_allclose(values[True], values[False], atol=ABSOLUTE_TOLERANCE)

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_the_model_energy_and_gradient_match_the_per_signature_plan(self, model_name, monkeypatch):
        results = {}
        for merged in (False, True):
            monkeypatch.setattr(MonomialStringEngine, "MERGE_SIGNATURES", merged)
            results[merged] = self._energy_and_gradient(model_name)
        assert results[True][0] == pytest.approx(results[False][0], abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(
            results[True][1], results[False][1], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )

    def test_the_merged_plan_covers_every_pair_once_in_fewer_blocks(self, monkeypatch):
        _, device = _ran_device("dense", 7, 2, 32)
        branch, engine = device.branch_state, device.string_engine
        observables = _correlation_observables(device.num_wires)
        owned = [
            (owner, weight, engine._vectors_to_tensor(vectors))
            for owner, observable in enumerate(observables)
            for weight, vectors in engine._hamiltonian_weighted_observables(observable, list(device.wires))
        ]
        supports = engine._termwise_supports(owned)
        jobs = engine._jobs(branch.histories, np.triu(branch.string_pair_mask, 1))
        plans = {}
        for merged in (False, True):
            monkeypatch.setattr(MonomialStringEngine, "MERGE_SIGNATURES", merged)
            plans[merged] = engine._termwise_blocks(jobs, supports)
        counts = {
            merged: sum(min(stop, len(lists[0])) - start for lists, start, stop, _ in plan)
            for merged, plan in plans.items()
        }
        assert counts[True] == counts[False] > 0
        assert len(plans[True]) < len(plans[False])
        merged_groups = {id(lists): (lists, lengths) for lists, _, _, lengths in plans[True] if len(lists) == 6}
        assert merged_groups, "the plan holds no merged group"
        for lists, lengths in merged_groups.values():
            totals = [bra + ket for bra, ket in zip(lists[4], lists[5])]
            assert totals == sorted(totals), "a block pads its pairs to a length close to their own"
            assert len({total % 2 for total in totals}) == 1
            assert lengths == {size: max(totals) + size for size in lengths}, "the budget reads the longest lead"
            assert (
                len({tuple(item.shape) for item in lists[1]}) == 1
                and len({tuple(item.shape) for item in lists[3]}) == 1
            )

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_blocks_of_one_job_change_neither_the_energy_nor_the_gradient(self, model_name, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "MERGE_SIGNATURES", True)
        sizes: List[int] = []
        original = MonomialStringEngine._merged_block_sum

        def spy(self, lists, start, stop, *args):
            sizes.append(min(stop, len(lists[0])) - start)
            return original(self, lists, start, stop, *args)

        monkeypatch.setattr(MonomialStringEngine, "_merged_block_sum", spy)
        wide_energy, wide_gradient = self._energy_and_gradient(model_name)
        wide_sizes, sizes[:] = list(sizes), []
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 1)
        narrow_energy, narrow_gradient = self._energy_and_gradient(model_name)
        assert set(sizes) == {1} and max(wide_sizes) > 1, "the two jobs must really differ in their blocks"
        assert narrow_energy == pytest.approx(wide_energy, abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(narrow_gradient, wide_gradient, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)

    def test_a_single_bound_merges_every_length_and_keeps_the_values(self, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "MERGE_LEAD_BOUNDS", (2, 4096))
        leads: List[int] = []
        original = PaddedLeadMaster.__init__

        def spy(self, bras, kets, bra_lengths, ket_lengths, contraction, modes):
            leads.append(int((bra_lengths + ket_lengths).max()) - int((bra_lengths + ket_lengths).min()))
            original(self, bras, kets, bra_lengths, ket_lengths, contraction, modes)

        monkeypatch.setattr(PaddedLeadMaster, "__init__", spy)
        results = {}
        for merged in (False, True):
            monkeypatch.setattr(MonomialStringEngine, "MERGE_SIGNATURES", merged)
            results[merged] = self._energy_and_gradient("GammaQaoa", n_nodes=7, n_layers=3, chi=16)
        assert max(leads) >= 4, "the block must pad some pair by at least two pad blocks"
        assert results[True][0] == pytest.approx(results[False][0], abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(
            results[True][1], results[False][1], rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )

    @pytest.mark.parametrize(
        "length, expected", [(1, 4), (4, 4), (5, 8), (30, 32), (33, 40), (128, 128), (129, 144), (145, 160), (400, 400)]
    )
    def test_the_lead_bound_is_the_first_bound_that_holds_the_length(self, length, expected):
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        assert engine._lead_bound(length) == expected

    @pytest.mark.parametrize("bounds, expected", [((), 16), ((4,), 12), ((4, 4, 4), 10), ((4, 8), 12)])
    def test_the_lead_bound_survives_degenerate_bounds(self, bounds, expected, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "MERGE_LEAD_BOUNDS", bounds)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        assert engine._lead_bound(10) == expected

    @pytest.mark.parametrize("lead", [True, False])
    def test_the_merged_block_shrinks_with_the_lead_and_never_empties(self, lead, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "LEAD_ELIMINATION", lead)
        _, device = _ran_device("dense", 5, 2, 4)
        engine = device.string_engine
        owned = [
            (owner, weight, engine._vectors_to_tensor(vectors))
            for owner, observable in enumerate(_correlation_observables(device.num_wires))
            for weight, vectors in engine._hamiltonian_weighted_observables(observable, list(device.wires))
        ]
        supports = engine._termwise_supports(owned)
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 64 * 1024**2)
        blocks = [
            engine._merged_job_block(1, lead_length, supports, {size: lead_length + size for size in supports})
            for lead_length in (8, 32, 96)
        ]
        assert blocks[0] > blocks[1] > blocks[2] >= 1
        assert engine._merged_job_block(3, 32, supports, {size: 32 + size for size in supports}) < blocks[1]
        monkeypatch.setattr(MonomialStringEngine, "SANDWICH_TARGET_BYTES", 1)
        assert engine._merged_job_block(1, 96, supports, {size: 96 + size for size in supports}) == 1

    @pytest.mark.parametrize("lead, pad", [(True, True), (False, True), (False, False)])
    @pytest.mark.parametrize("kind", ["windows", "odd", "mixed"])
    def test_hand_made_strings_of_any_count_and_parity_match_the_per_sandwich_path(
        self, kind, lead, pad, monkeypatch
    ):
        """No QAOA circuit has an odd ``|bra| + |ket|`` or several strings per branch, so the signs of the odd terms and
        the string-pair grid of a merged block are pinned here, on random factors.
        """
        _, device = _ran_device("dense", 5, 2, 4)
        engine = device.string_engine
        dim = engine.dim
        generator = np.random.default_rng(3)

        def random_complex(*shape: int) -> torch.Tensor:
            return torch.as_tensor(generator.normal(size=shape) + 1j * generator.normal(size=shape))

        def groups(lengths: List[int]):
            return {
                length: (random_complex(count), random_complex(count, length, dim))
                for length, count in zip(lengths, generator.integers(1, 4, size=len(lengths)).tolist())
            }

        jobs = [
            (groups(bra_lengths), groups(ket_lengths))
            for bra_lengths, ket_lengths in [
                ([0, 3], [1, 4]),
                ([2], [1, 2, 5]),
                ([1, 5], [3]),
                ([4], [0, 2]),
                ([3, 6], [2, 3]),
            ]
        ]
        terms = {
            "windows": [
                (owner, modes) for owner, modes in enumerate([(1, 2), (3, 4), (1, 2, 3, 4), (3, 4, 5, 6), (5, 6)])
            ],
            "odd": [(0, (1,)), (0, (4,)), (1, (2, dim - 1)), (1, (1, 2, 3)), (0, (dim - 1,))],
            "mixed": [(0, ()), (0, (2,)), (1, (3, 5)), (1, (1, 2, 3, 4)), (0, (2, 6, dim - 1)), (1, (4, 5))],
        }[kind]
        eye = torch.eye(dim, dtype=torch.complex128)
        owned = [
            (owner % 2, complex(generator.normal(), generator.normal()), eye[list(modes)]) for owner, modes in terms
        ]
        contraction = 0.3 * random_complex(dim, dim)
        merged_grids, odd_totals = [], []
        original = PaddedLeadMaster.__init__

        def spy(self, bras, kets, bra_lengths, ket_lengths, contraction, modes):
            merged_grids.append(int(bras.shape[1]) * int(kets.shape[1]))
            odd_totals.append(int((bra_lengths + ket_lengths)[0]) % 2)
            original(self, bras, kets, bra_lengths, ket_lengths, contraction, modes)

        monkeypatch.setattr(PaddedLeadMaster, "__init__", spy)
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK", False)
        with torch.no_grad():
            reference = engine._termwise_jobs_sum(jobs, owned, contraction, 2).numpy()
        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK", True)
        monkeypatch.setattr(MonomialStringEngine, "MERGE_SIGNATURES", True)
        monkeypatch.setattr(MonomialStringEngine, "LEAD_ELIMINATION", lead)
        monkeypatch.setattr(MonomialStringEngine, "PAD_PFAFFIANS", pad)
        with torch.no_grad():
            obtained = engine._termwise_jobs_sum(jobs, owned, contraction, 2).numpy()
        assert max(merged_grids) > 1, "no merged block held several strings per branch"
        assert set(odd_totals) == {len(modes) % 2 for _, modes in terms}, "a parity of |bra| + |ket| was never merged"
        np.testing.assert_allclose(obtained, reference, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)

    def test_odd_and_mixed_observables_match_the_statevector(self, monkeypatch):
        monkeypatch.setattr(MonomialStringEngine, "MERGE_SIGNATURES", True)
        n_qubits = 4
        amplitudes = np.array([[1, 0], [0.6, 0.8j], [0, 1], [0.8, 0.6]], dtype=complex)
        ops = [
            ProductState(amplitudes, wires=range(n_qubits)),
            LongRangeRxx(0.9, wires=[0, 2]),
            Rxx(0.7, wires=[1, 2]),
            LongRangeRxx(0.6, wires=[1, 3]),
            qml.RZ(0.5, wires=3),
            LongRangeRxx(0.4, wires=[0, 3]),
        ]
        initial = np.array([1.0 + 0j])
        for amplitude in amplitudes:
            initial = np.kron(initial, amplitude)
        dense = qml.device("default.qubit", wires=n_qubits)
        observables = [
            qml.Y(1),
            qml.X(3),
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

            assert float(qml.math.real(device.exact_expval(observable))) == pytest.approx(
                float(circuit()), abs=ABSOLUTE_TOLERANCE
            )
