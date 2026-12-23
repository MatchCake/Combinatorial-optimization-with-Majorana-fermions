import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
import torch  # noqa: E402
from matchcake.devices.swap_injection.string_engine import CzStringEngine  # noqa: E402

from majorana_optimization.graphs import DenseGraphInstance, SparseGraphInstance
from majorana_optimization.models import GammaQaoa  # noqa: E402
from tests.configs import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE  # noqa: E402
from tests.graph_helpers import CycleGraphInstance, PathGraphInstance

GRAPHS = {
    "dense": DenseGraphInstance,
    "sparse": SparseGraphInstance,
    "cycle": CycleGraphInstance,
    "path": PathGraphInstance,
}


def _ran_device(graph, n_nodes, n_layers, chi_threshold, seed=0):
    """A device whose circuit has run, so its branch state is a realistic one."""
    instance = GRAPHS[graph](n_nodes=n_nodes, seed=seed)
    model = GammaQaoa(
        chi_threshold=chi_threshold,
        n_layers=n_layers,
        n_iterations=1,
        n_shots=8,
        readout="rounding",
        random_state=seed,
    )
    model._set_parameters(torch.as_tensor(instance.adjacency, dtype=torch.float64))
    n_edges = len(model._bare_edge_list())
    device = model.get_new_nif_device()
    with torch.no_grad():
        device.execute_generator(
            model._core_circuit_gen(),
            reset=True,
            apply=True,
            n_ops=model.n_layers * (n_edges * (2 * model.n_qubits) + model.n_qubits) + 2,
            gc_op=True,
        )
    return model, device


def _correlation_observables(n_qubits):
    return [qml.X(first) @ qml.X(second) for first in range(n_qubits) for second in range(first + 1, n_qubits)]


class TestExactExpvals:
    """The device's batched read-out, against the per-observable calls it replaces."""

    @pytest.mark.parametrize(
        "graph, n_nodes, n_layers, chi",
        [
            ("dense", 5, 2, 4),
            ("dense", 6, 2, 8),
            ("sparse", 6, 2, 4),
            ("sparse", 8, 3, 16),
            ("cycle", 6, 2, 4),
            ("path", 6, 2, 4),
            ("dense", 4, 2, 4096),
        ],
    )
    def test_the_batch_matches_the_per_observable_values(self, graph, n_nodes, n_layers, chi):
        _, device = _ran_device(graph, n_nodes, n_layers, chi)
        observables = _correlation_observables(device.num_wires)
        with torch.no_grad():
            expected = np.array([float(qml.math.real(device.exact_expval(one))) for one in observables])
            obtained = np.asarray(qml.math.toarray(device.exact_expvals(observables)), dtype=float)
        np.testing.assert_allclose(obtained, expected, atol=ABSOLUTE_TOLERANCE)

    def test_the_wrap_edge_pair_is_among_the_batched_values(self):
        _, device = _ran_device("cycle", 8, 2, 8)
        wrap = qml.X(0) @ qml.X(device.num_wires - 1)
        with torch.no_grad():
            expected = float(qml.math.real(device.exact_expval(wrap)))
            obtained = np.asarray(qml.math.toarray(device.exact_expvals([wrap])), dtype=float)
        np.testing.assert_allclose(obtained, np.array([expected]), atol=ABSOLUTE_TOLERANCE)

    @pytest.mark.parametrize("batch_size", [1, 2, 3, 7])
    def test_the_values_do_not_depend_on_how_the_batch_is_split(self, batch_size):
        _, device = _ran_device("dense", 6, 2, 8)
        observables = _correlation_observables(device.num_wires)
        with torch.no_grad():
            reference = np.asarray(qml.math.toarray(device.exact_expvals(observables)), dtype=float)
            pieces = [
                np.asarray(qml.math.toarray(device.exact_expvals(observables[start : start + batch_size])), dtype=float)
                for start in range(0, len(observables), batch_size)
            ]
        np.testing.assert_allclose(np.concatenate(pieces), reference, atol=ABSOLUTE_TOLERANCE)

    def test_an_empty_batch_returns_an_empty_vector(self):
        _, device = _ran_device("dense", 5, 2, 4)
        with torch.no_grad():
            values = device.exact_expvals([])
        assert tuple(values.shape) == (0,)

    def test_mixed_observables_keep_their_order(self):
        _, device = _ran_device("dense", 6, 2, 8)
        observables = [
            qml.X(0) @ qml.X(5),
            qml.Z(1) @ qml.Z(2),
            qml.X(2) @ qml.X(3),
            qml.Identity(0),
            qml.sum(qml.prod(qml.Z(0), qml.Z(1)), qml.prod(qml.X(1), qml.X(4))),
        ]
        with torch.no_grad():
            expected = np.array([float(qml.math.real(device.exact_expval(one))) for one in observables])
            obtained = np.asarray(qml.math.toarray(device.exact_expvals(observables)), dtype=float)
        np.testing.assert_allclose(obtained, expected, atol=ABSOLUTE_TOLERANCE)

    def test_an_observable_the_branch_path_cannot_route_falls_back(self):
        _, device = _ran_device("dense", 5, 2, 4)
        projector = qml.Projector(np.zeros(device.num_wires, dtype=int), wires=device.wires)
        with torch.no_grad():
            expected = float(qml.math.real(device.exact_expval(projector)))
            obtained = np.asarray(qml.math.toarray(device.exact_expvals([projector])), dtype=float)
        np.testing.assert_allclose(obtained, np.array([expected]), atol=ABSOLUTE_TOLERANCE)


class TestBranchPairTermwiseExpvals:
    """The string engine's masked-pair half, against matchcake's per-(pair, term) loop it batches and halves."""

    @pytest.mark.parametrize("graph, n_nodes, n_layers, chi", [("dense", 5, 2, 4), ("sparse", 6, 2, 4)])
    def test_every_entry_matches_the_single_observable_method(self, graph, n_nodes, n_layers, chi):
        _, device = _ran_device(graph, n_nodes, n_layers, chi)
        branch = device.branch_state
        mask = branch.string_pair_mask
        assert bool(np.any(mask)), "the case must actually have masked pairs to be testing anything"
        observables = _correlation_observables(device.num_wires)
        engine = device.string_engine
        with torch.no_grad():
            expected = np.array(
                [
                    float(
                        qml.math.toarray(
                            CzStringEngine.branch_pair_hamiltonian_expval(
                                engine, one, list(device.wires), branch.histories, mask
                            )
                        )
                    )
                    for one in observables
                ]
            )
            obtained = np.asarray(
                qml.math.toarray(
                    engine.branch_pair_termwise_expvals(observables, list(device.wires), branch.histories, mask)
                ),
                dtype=float,
            )
        np.testing.assert_allclose(obtained, expected, atol=ABSOLUTE_TOLERANCE)

    def test_the_job_block_size_does_not_change_the_sum(self):
        _, device = _ran_device("dense", 6, 2, 8)
        branch = device.branch_state
        mask = branch.string_pair_mask
        observables = _correlation_observables(device.num_wires)
        engine = device.string_engine
        with torch.no_grad():
            reference = np.asarray(
                qml.math.toarray(
                    engine.branch_pair_termwise_expvals(observables, list(device.wires), branch.histories, mask)
                ),
                dtype=float,
            )
            original = engine.SANDWICH_TARGET_BYTES
            try:
                engine.SANDWICH_TARGET_BYTES = 1
                obtained = np.asarray(
                    qml.math.toarray(
                        engine.branch_pair_termwise_expvals(observables, list(device.wires), branch.histories, mask)
                    ),
                    dtype=float,
                )
            finally:
                engine.SANDWICH_TARGET_BYTES = original
        np.testing.assert_allclose(obtained, reference, atol=ABSOLUTE_TOLERANCE)


def _ran_device_with_grad(graph, n_nodes, n_layers, chi_threshold, seed=0):
    """As :func:`_ran_device`, but the circuit runs under autograd so gradients reach the angles."""
    instance = GRAPHS[graph](n_nodes=n_nodes, seed=seed)
    model = GammaQaoa(
        chi_threshold=chi_threshold, n_layers=n_layers, n_iterations=1, random_state=seed
    )
    model._set_parameters(torch.as_tensor(instance.adjacency, dtype=torch.float64))
    n_edges = len(model._bare_edge_list())
    device = model.get_new_nif_device()
    device.execute_generator(
        model._core_circuit_gen(),
        reset=True,
        apply=True,
        n_ops=model.n_layers * (n_edges * (2 * model.n_qubits) + model.n_qubits) + 2,
        gc_op=True,
    )
    return model, device


class TestMaskedHamiltonianRoute:
    """The optimization energy's masked half: batched and halved, same value and same gradient as matchcake's loop."""

    @pytest.mark.parametrize("graph, n_nodes, n_layers, chi", [("dense", 5, 2, 4), ("sparse", 6, 2, 8)])
    def test_value_and_gradient_match_the_stock_loop(self, graph, n_nodes, n_layers, chi):
        model, device = _ran_device_with_grad(graph, n_nodes, n_layers, chi)
        branch = device.branch_state
        mask = branch.string_pair_mask
        assert bool(np.any(mask)), "the case must actually have masked pairs to be testing anything"
        pairs = [(first, second) for first in range(n_nodes) for second in range(first + 1, n_nodes)]
        hamiltonian = qml.Hamiltonian(
            [1.0 + 0.1 * index for index in range(len(pairs))],
            [qml.X(first) @ qml.X(second) for first, second in pairs],
        )
        engine = device.string_engine
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        values, gradients = [], []
        for route in ("ours", "stock"):
            if route == "ours":
                value = engine.branch_pair_hamiltonian_expval(hamiltonian, list(device.wires), branch.histories, mask)
            else:
                value = CzStringEngine.branch_pair_hamiltonian_expval(
                    engine, hamiltonian, list(device.wires), branch.histories, mask
                )
            value = torch.as_tensor(value)
            values.append(float(value.detach()))
            gradients.append(
                torch.cat([g.reshape(-1) for g in torch.autograd.grad(value, parameters, retain_graph=True)])
            )
        assert values[0] == pytest.approx(values[1], abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(gradients[0].numpy(), gradients[1].numpy(), atol=1e-9)


def _majorana_matrices(n_modes):
    """Explicit Jordan-Wigner Majorana matrices c_0 .. c_{2n-1} as dense numpy arrays."""
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.diag([1.0, -1.0]).astype(complex)
    identity = np.eye(2, dtype=complex)
    matrices = []
    for mode in range(n_modes):
        for local in (pauli_x, pauli_y):
            factors = [pauli_z] * mode + [local] + [identity] * (n_modes - mode - 1)
            matrix = factors[0]
            for factor in factors[1:]:
                matrix = np.kron(matrix, factor)
            matrices.append(matrix)
    return matrices


class TestFrameRunCompression:
    """Same-frame runs of monomial events multiplied out: shorter strings, identical values and gradients."""

    def test_the_reduction_matches_explicit_majorana_products(self):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        majoranas = _majorana_matrices(3)
        generator = np.random.default_rng(3)
        for _ in range(40):
            indices = list(generator.integers(0, 6, size=generator.integers(0, 9)))
            reduced, sign = MonomialStringEngine._reduce_majorana_product(indices)
            assert reduced == sorted(set(reduced))
            product = np.eye(8, dtype=complex)
            for index in indices:
                product = product @ majoranas[index]
            expected = sign * np.eye(8, dtype=complex)
            for index in reduced:
                expected = expected @ majoranas[index]
            np.testing.assert_allclose(product, expected, atol=1e-12)

    @pytest.mark.parametrize(
        "graph, n_nodes, n_layers, chi", [("dense", 6, 2, 8), ("sparse", 6, 2, 8), ("dense", 5, 3, 16)]
    )
    def test_values_gradients_and_lengths(self, graph, n_nodes, n_layers, chi):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        results = {}
        for compress in (False, True):
            original = MonomialStringEngine.COMPRESS_FRAME_RUNS
            try:
                MonomialStringEngine.COMPRESS_FRAME_RUNS = compress
                model, device = _ran_device_with_grad(graph, n_nodes, n_layers, chi)
                branch = device.branch_state
                mask = branch.string_pair_mask
                assert bool(np.any(mask))
                pairs = [(first, second) for first in range(n_nodes) for second in range(first + 1, n_nodes)]
                hamiltonian = qml.Hamiltonian(
                    [1.0] * len(pairs), [qml.X(first) @ qml.X(second) for first, second in pairs]
                )
                engine = device.string_engine
                value = torch.as_tensor(
                    engine.branch_pair_hamiltonian_expval(hamiltonian, list(device.wires), branch.histories, mask)
                )
                parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
                gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(value, parameters)])
                longest = max(
                    max(engine._get_history_groups(history)[1].keys(), default=0) for history in branch.histories
                )
                results[compress] = (float(value.detach()), gradient.numpy(), longest)
            finally:
                MonomialStringEngine.COMPRESS_FRAME_RUNS = original
        assert results[True][0] == pytest.approx(results[False][0], abs=ABSOLUTE_TOLERANCE)
        np.testing.assert_allclose(results[True][1], results[False][1], atol=1e-9)
        assert results[True][2] <= results[False][2]


class TestHalvingNeedsHermitianObservables:
    """A complex-weighted observable is not Hermitian: no halving, matchcake's loop's value."""

    def test_complex_weighted_observable_matches_the_stock_loop(self):
        _, device = _ran_device("dense", 5, 2, 4)
        branch = device.branch_state
        mask = branch.string_pair_mask
        assert bool(np.any(mask))
        engine = device.string_engine
        for observable in (qml.s_prod(1j, qml.X(0) @ qml.X(1)), qml.X(0) @ qml.X(1) + 1j * qml.Y(0) @ qml.Y(1)):
            with torch.no_grad():
                ours = float(
                    qml.math.toarray(
                        engine.branch_pair_hamiltonian_expval(observable, list(device.wires), branch.histories, mask)
                    )
                )
                stock = float(
                    qml.math.toarray(
                        CzStringEngine.branch_pair_hamiltonian_expval(
                            engine, observable, list(device.wires), branch.histories, mask
                        )
                    )
                )
            assert ours == pytest.approx(stock, abs=ABSOLUTE_TOLERANCE)


class TestMasterWickMatrix:
    """Every sandwich as a principal submatrix of one master Wick matrix: same values, same gradients."""

    @pytest.fixture(autouse=True)
    def _master_on_cpu(self, monkeypatch):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)

    @staticmethod
    def _toggle(engine_class, value):
        original = engine_class.MASTER_WICK
        engine_class.MASTER_WICK = value
        return original

    @pytest.mark.parametrize(
        "graph, n_nodes, n_layers, chi", [("dense", 6, 2, 8), ("sparse", 6, 2, 8), ("dense", 5, 3, 16)]
    )
    def test_termwise_values_match_the_per_sandwich_path(self, graph, n_nodes, n_layers, chi):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        _, device = _ran_device(graph, n_nodes, n_layers, chi)
        branch = device.branch_state
        mask = branch.string_pair_mask
        assert bool(np.any(mask))
        observables = _correlation_observables(device.num_wires) + [qml.Z(0), qml.Identity(0), qml.X(0) @ qml.Y(1)]
        engine = device.string_engine
        values = {}
        for master in (False, True):
            original = self._toggle(MonomialStringEngine, master)
            try:
                with torch.no_grad():
                    values[master] = np.asarray(
                        qml.math.toarray(
                            engine.branch_pair_termwise_expvals(observables, list(device.wires), branch.histories, mask)
                        ),
                        dtype=float,
                    )
            finally:
                MonomialStringEngine.MASTER_WICK = original
        np.testing.assert_allclose(values[True], values[False], atol=1e-11)

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_model_energy_and_gradient_match(self, model_name):
        import majorana_optimization.models as models
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        adjacency = torch.as_tensor(GRAPHS["dense"](n_nodes=6, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for master in (False, True):
            original = self._toggle(MonomialStringEngine, master)
            try:
                model = getattr(models, model_name)(
                    chi_threshold=8, n_layers=2, n_iterations=1, random_state=0
                )
                model._set_parameters(adjacency)
                energy = model()
                parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
                gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
                results[master] = (float(energy.detach()), gradient.numpy())
            finally:
                MonomialStringEngine.MASTER_WICK = original
        assert results[True][0] == pytest.approx(results[False][0], abs=1e-11)
        np.testing.assert_allclose(results[True][1], results[False][1], atol=1e-9)


class TestPaddedPfaffians:
    """All of a block's terms in one padded Pfaffian call: same values and gradients as one call per length."""

    @pytest.fixture(autouse=True)
    def _master_on_cpu(self, monkeypatch):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)

    def test_values_and_model_gradient_match(self):
        import majorana_optimization.models as models
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        _, device = _ran_device("dense", 6, 2, 8)
        branch, engine = device.branch_state, device.string_engine
        observables = _correlation_observables(device.num_wires) + [qml.Z(0), qml.Identity(0), qml.X(0) @ qml.Y(1)]
        adjacency = torch.as_tensor(GRAPHS["dense"](n_nodes=6, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for padded in (False, True):
            original = MonomialStringEngine.PAD_PFAFFIANS
            try:
                MonomialStringEngine.PAD_PFAFFIANS = padded
                with torch.no_grad():
                    values = np.asarray(
                        qml.math.toarray(
                            engine.branch_pair_termwise_expvals(
                                observables, list(device.wires), branch.histories, branch.string_pair_mask
                            )
                        ),
                        dtype=float,
                    )
                model = models.GammaQaoa(
                    chi_threshold=8, n_layers=2, n_iterations=1, random_state=0
                )
                model._set_parameters(adjacency)
                energy = model()
                parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
                gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
                results[padded] = (values, float(energy.detach()), gradient.numpy())
            finally:
                MonomialStringEngine.PAD_PFAFFIANS = original
        np.testing.assert_allclose(results[True][0], results[False][0], atol=1e-11)
        assert results[True][1] == pytest.approx(results[False][1], abs=1e-11)
        np.testing.assert_allclose(results[True][2], results[False][2], atol=1e-9)


class TestLeadElimination:
    """The shared bra+ket block eliminated once per string pair: same values and gradients as the full master."""

    @staticmethod
    def _reference_pivot_order(lead, scale, tolerance):
        """The reference pivot ordering: one host check and boolean indexing per step."""
        pairs, m = int(lead.shape[0]), int(lead.shape[-1])
        work, device = lead.clone(), lead.device
        alive = torch.ones((pairs, m), dtype=torch.bool, device=device)
        active = torch.ones((pairs,), dtype=torch.bool, device=device)
        scale = scale.to(work.real.dtype).clamp_min(torch.finfo(torch.float64).tiny)
        chosen, arange = [], torch.arange(pairs, device=device)
        for _ in range(m // 2):
            magnitude = work.abs() * (alive[:, :, None] & alive[:, None, :])
            value, flat_index = magnitude.reshape(pairs, -1).max(dim=-1)
            p, q = flat_index // m, flat_index % m
            accept = active & (value > tolerance * scale)
            if not bool(accept.any()):
                break
            active = accept
            pivot = torch.where(accept, work[arange, p, q], torch.ones_like(work[arange, p, q]))
            column_p, column_q = work[arange, :, p], work[arange, :, q]
            row_p, row_q = work[arange, p, :], work[arange, q, :]
            update = (column_p[:, :, None] * row_q[:, None, :] - column_q[:, :, None] * row_p[:, None, :]) / pivot[
                :, None, None
            ]
            work = work + torch.where(accept[:, None, None], update, torch.zeros_like(update))
            alive[arange[accept], p[accept]] = False
            alive[arange[accept], q[accept]] = False
            chosen.append(
                torch.where(
                    accept[:, None], torch.stack([p, q], dim=-1), torch.full_like(torch.stack([p, q], dim=-1), -1)
                )
            )
        eliminated = 2 * (int((~alive).sum(dim=-1).min()) // 2) if pairs else 0
        sequence = torch.cat(chosen, dim=-1) if chosen else torch.zeros((pairs, 0), dtype=torch.long, device=device)
        first = sequence[:, :eliminated]
        in_first = torch.zeros((pairs, m), dtype=torch.bool, device=device)
        if eliminated:
            in_first[arange[:, None], first] = True
        rest = torch.arange(m, device=device).expand(pairs, m)[~in_first].reshape(pairs, m - eliminated)
        return torch.cat([first, rest], dim=-1), m - eliminated

    @staticmethod
    def _low_rank_leads(pairs, m, ranks, seed):
        """Antisymmetric ``(pairs, m, m)`` blocks, pair ``i`` of rank at most ``ranks[i % len(ranks)]``."""
        generator = torch.Generator().manual_seed(seed)
        blocks = []
        for index in range(pairs):
            rank = ranks[index % len(ranks)]
            factors = torch.randn(m, max(rank, 1), dtype=torch.complex128, generator=generator) * (rank > 0)
            core = torch.randn(max(rank, 1), max(rank, 1), dtype=torch.complex128, generator=generator)
            blocks.append(factors @ (core - core.transpose(-1, -2)) @ factors.transpose(-1, -2))
        lead = torch.stack(blocks)
        lead[::3] = lead[::3] + 1e-9 * torch.randn(lead[::3].shape, dtype=torch.complex128, generator=generator)
        lead = 0.5 * (lead - lead.transpose(-1, -2))
        return lead, lead.abs().reshape(pairs, -1).amax(dim=-1) + 1.0

    @staticmethod
    def _unitary_conjugated_leads(pairs, m, zero_blocks, seed):
        """``U D U^T`` with ``U`` unitary and ``D`` block diagonal of unit-modulus pivots, ``zero_blocks`` of them zero."""
        generator = torch.Generator().manual_seed(seed)
        blocks = []
        for _ in range(pairs):
            pivots = torch.exp(2j * np.pi * torch.rand(m // 2, generator=generator).to(torch.complex128))
            pivots[:zero_blocks] = 0.0
            core = torch.zeros(m, m, dtype=torch.complex128)
            for index in range(m // 2):
                core[2 * index, 2 * index + 1], core[2 * index + 1, 2 * index] = pivots[index], -pivots[index]
            unitary = torch.linalg.qr(torch.randn(m, m, dtype=torch.complex128, generator=generator))[0]
            blocks.append(unitary @ core @ unitary.transpose(-1, -2))
        lead = torch.stack(blocks)
        return lead, lead.abs().reshape(pairs, -1).amax(dim=-1)

    @staticmethod
    def _assert_same_pivots(lead, order, expected_order, deferred):
        pairs, m = int(lead.shape[0]), int(lead.shape[-1])
        eliminated = m - deferred
        for got, want in ((order, expected_order),):
            got_pivots = got[:, :eliminated].reshape(pairs, -1, 2).sort(dim=-1).values
            want_pivots = want[:, :eliminated].reshape(pairs, -1, 2).sort(dim=-1).values
            assert torch.equal(got_pivots, want_pivots)
            assert torch.equal(got[:, eliminated:], want[:, eliminated:])
        if eliminated:
            np.testing.assert_allclose(
                TestLeadElimination._signed_lead_pfaffian(lead, order, eliminated).numpy(),
                TestLeadElimination._signed_lead_pfaffian(lead, expected_order, eliminated).numpy(),
                rtol=RELATIVE_TOLERANCE,
                atol=0.0,
            )

    @staticmethod
    def _assert_pivot_pfaffian(lead, order, deferred, pfaffian):
        """The search's pivot product is Pf(A[rho, rho]) with rho in pivot order (1 when nothing is eliminated)."""
        import torch_pfaffian

        pairs, m = int(lead.shape[0]), int(lead.shape[-1])
        eliminated = m - deferred
        assert pfaffian.shape == (pairs,) and pfaffian.dtype == lead.dtype
        if not eliminated:
            assert torch.equal(pfaffian, torch.ones_like(pfaffian))
            return
        rho = order[:, :eliminated]
        block = lead[torch.arange(pairs)[:, None, None], rho[:, :, None], rho[:, None, :]]
        expected = torch_pfaffian.pfaffian(block)
        np.testing.assert_allclose(
            pfaffian.numpy(), expected.numpy(), rtol=1e-9, atol=1e-12 * float(expected.abs().max())
        )



    @pytest.mark.parametrize("fraction", [None, 0.75, 0.3])
    @pytest.mark.parametrize("interval", [1, 3, 4, 7])
    @pytest.mark.parametrize("m, rank", [(12, 12), (12, 8), (13, 6), (20, 4), (6, 0)])
    def test_the_pivot_order_does_not_depend_on_how_often_it_checks_the_exit(
        self, interval, m, rank, fraction, monkeypatch
    ):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        pairs = 9
        lead, scale = self._low_rank_leads(pairs, m, [rank], seed=m * 31 + rank)
        monkeypatch.setattr(MonomialStringEngine, "PIVOT_SYNC_INTERVAL", interval)
        monkeypatch.setattr(MonomialStringEngine, "PIVOT_COMPACT_FRACTION", fraction)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        order, deferred, pfaffian = engine._lead_pivot_order(lead, scale)
        expected_order, expected_deferred = self._reference_pivot_order(
            lead, scale, MonomialStringEngine.LEAD_PIVOT_TOLERANCE
        )
        assert deferred == expected_deferred
        self._assert_same_pivots(lead, order, expected_order, deferred)
        self._assert_pivot_pfaffian(lead, order, deferred, pfaffian)

    @pytest.mark.parametrize("interval", [1, 4])
    @pytest.mark.parametrize("fraction", [None, 0.9, 0.75, 0.3])
    @pytest.mark.parametrize(
        "m, ranks", [(16, [16, 14, 12]), (16, [16, 14, 8, 2, 0]), (21, [20, 18, 12]), (30, [30, 28, 20, 4])]
    )
    def test_pairs_that_stop_at_different_steps_keep_the_reference_pivots(
        self, m, ranks, fraction, interval, monkeypatch
    ):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        monkeypatch.setattr(MonomialStringEngine, "PIVOT_SYNC_INTERVAL", interval)

        pairs = 2 * len(ranks) + 1
        lead, scale = self._low_rank_leads(pairs, m, ranks, seed=m + 7 * len(ranks))
        monkeypatch.setattr(MonomialStringEngine, "PIVOT_COMPACT_FRACTION", fraction)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        order, deferred, pfaffian = engine._lead_pivot_order(lead, scale)
        expected_order, expected_deferred = self._reference_pivot_order(
            lead, scale, MonomialStringEngine.LEAD_PIVOT_TOLERANCE
        )
        assert deferred == expected_deferred == m - 2 * (min(ranks) // 2)
        self._assert_same_pivots(lead, order, expected_order, deferred)
        self._assert_pivot_pfaffian(lead, order, deferred, pfaffian)

    @pytest.mark.parametrize("fraction", [None, 0.75])
    @pytest.mark.parametrize(
        "m, ranks", [(12, [12]), (16, [16, 14, 12]), (16, [16, 14, 8, 2, 0]), (21, [20, 18, 12]), (30, [30, 28, 4])]
    )
    def test_the_reduced_precision_search_keeps_the_pivots_and_a_full_precision_pfaffian(
        self, m, ranks, fraction, monkeypatch
    ):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        pairs = 2 * len(ranks) + 1
        lead, scale = self._low_rank_leads(pairs, m, ranks, seed=3 * m + len(ranks))
        monkeypatch.setattr(MonomialStringEngine, "PIVOT_COMPACT_FRACTION", fraction)
        results = {}
        for dtype in (None, torch.complex64):
            monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_SEARCH_DTYPE", dtype)
            engine = MonomialStringEngine.__new__(MonomialStringEngine)
            results[dtype] = engine._lead_pivot_order(lead, scale)
            assert engine.n_lead_search_fallbacks_ == 0
        (order, deferred, pfaffian), (full_order, full_deferred, _) = results[torch.complex64], results[None]
        assert deferred == full_deferred
        self._assert_same_pivots(lead, order, full_order, deferred)
        self._assert_pivot_pfaffian(lead, order, deferred, pfaffian)

    def test_a_round_off_pivot_of_the_reduced_precision_search_is_searched_again(self, monkeypatch):
        """Exact corank 2 at a tolerance under single-precision round-off: the complex64 search accepts the vanishing
        pivot, the full-precision Pfaffian of its block disagrees, and the block is searched again.
        """
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        generator = torch.Generator().manual_seed(17)
        pairs, m = 4, 10
        factors = torch.randn(pairs, m, m - 2, dtype=torch.complex128, generator=generator)
        core = torch.randn(pairs, m - 2, m - 2, dtype=torch.complex128, generator=generator)
        lead = factors @ (core - core.transpose(-1, -2)) @ factors.transpose(-1, -2)
        lead = 0.5 * (lead - lead.transpose(-1, -2))
        scale = lead.abs().reshape(pairs, -1).amax(dim=-1)
        monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_TOLERANCE", 1e-12)
        monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_SEARCH_DTYPE", None)
        full = MonomialStringEngine.__new__(MonomialStringEngine)._lead_pivot_order(lead, scale)
        assert full[1] == 2, "the full-precision search must defer the exactly singular pair"
        monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_SEARCH_DTYPE", torch.complex64)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        single = engine._lead_pivot_search(lead, scale, torch.complex64)
        assert single[1] < 2, "the single-precision search was meant to accept the round-off pivot"
        order, deferred, pfaffian = engine._lead_pivot_order(lead, scale)
        assert engine.n_lead_search_fallbacks_ == 1
        assert deferred == full[1] and torch.equal(order, full[0]) and torch.equal(pfaffian, full[2])

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_the_model_energy_and_gradient_do_not_depend_on_the_search_precision(self, model_name, monkeypatch):
        import majorana_optimization.models as models
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)
        searched = []
        original = MonomialStringEngine._lead_pivot_search

        def spy(self, lead, scale, dtype):
            searched.append(dtype)
            return original(self, lead, scale, dtype)

        monkeypatch.setattr(MonomialStringEngine, "_lead_pivot_search", spy)
        adjacency = torch.as_tensor(GRAPHS["dense"](n_nodes=7, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for dtype in (None, torch.complex64):
            monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_SEARCH_DTYPE", dtype)
            model = getattr(models, model_name)(
                chi_threshold=16, n_layers=2, n_iterations=1, random_state=0
            )
            model._set_parameters(adjacency)
            energy = model()
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
            results[dtype] = (float(energy.detach()), gradient.numpy())
        assert torch.complex64 in searched, "the reduced-precision search never ran, so this test would prove nothing"
        assert results[torch.complex64][0] == pytest.approx(results[None][0], rel=1e-12, abs=1e-13)
        np.testing.assert_allclose(results[torch.complex64][1], results[None][1], rtol=1e-9, atol=1e-11)

    @pytest.mark.parametrize("m, zero_blocks", [(240, 1), (340, 0)])
    def test_the_reduced_precision_search_is_exact_at_large_lead_sizes(self, m, zero_blocks, monkeypatch):
        """At ``m >= ~200`` the single-precision round-off of a singular direction exceeds the pivot tolerance."""
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        lead, scale = self._unitary_conjugated_leads(2, m, zero_blocks, seed=m)
        results = {}
        for dtype in (None, torch.complex64):
            monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_SEARCH_DTYPE", dtype)
            results[dtype] = MonomialStringEngine.__new__(MonomialStringEngine)._lead_pivot_order(lead, scale)
        order, deferred, pfaffian = results[torch.complex64]
        assert deferred == results[None][1] == 2 * zero_blocks
        self._assert_pivot_pfaffian(lead, order, deferred, pfaffian)
        self._assert_pivot_pfaffian(lead, results[None][0], results[None][1], results[None][2])

    def test_a_pair_that_disagrees_sends_the_whole_batch_to_the_full_precision_search(self, monkeypatch):
        """One exactly singular pair among regular ones: the single-precision search accepts its round-off pivot."""
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        generator = torch.Generator().manual_seed(23)
        pairs, m = 4, 10
        lead = torch.randn(pairs, m, m, dtype=torch.complex128, generator=generator)
        factors = torch.randn(m, m - 2, dtype=torch.complex128, generator=generator)
        core = torch.randn(m - 2, m - 2, dtype=torch.complex128, generator=generator)
        lead[2] = factors @ (core - core.transpose(-1, -2)) @ factors.transpose(-1, -2)
        lead = 0.5 * (lead - lead.transpose(-1, -2))
        scale = lead.abs().reshape(pairs, -1).amax(dim=-1)
        monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_TOLERANCE", 1e-12)
        monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_SEARCH_DTYPE", None)
        full = MonomialStringEngine.__new__(MonomialStringEngine)._lead_pivot_order(lead, scale)
        assert full[1] == 2
        monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_SEARCH_DTYPE", torch.complex64)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        assert engine._lead_pivot_search(lead, scale, torch.complex64)[1] < 2
        order, deferred, pfaffian = engine._lead_pivot_order(lead, scale)
        assert engine.n_lead_search_fallbacks_ == 1
        assert deferred == 2 and torch.equal(order, full[0]) and torch.equal(pfaffian, full[2])

    @pytest.mark.parametrize(
        "total_phase",
        [0.0, 0.7, np.pi / 2 - 1e-3, np.pi / 2 + 1e-3, np.pi - 1e-3, -np.pi + 1e-3, -np.pi / 2 + 1e-3, 3.0],
    )
    def test_the_pfaffian_branch_follows_the_pivot_phase_at_every_total_phase(self, total_phase):
        """Permuted block-diagonal leads, whose Pfaffian in pivot order is the product of the pivots' entries."""
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        generator = torch.Generator().manual_seed(int(1000 * (total_phase + 4)))
        pairs, blocks = 3, 12
        m = 2 * blocks
        leads = []
        for _ in range(pairs):
            phases = 2 * np.pi * torch.rand(blocks, generator=generator).to(torch.float64)
            phases[-1] = total_phase - phases[:-1].sum()
            magnitudes = torch.linspace(1.0, 0.2, blocks, dtype=torch.float64)
            pivots = magnitudes * torch.exp(1j * phases)
            core = torch.zeros(m, m, dtype=torch.complex128)
            for index in range(blocks):
                core[2 * index, 2 * index + 1], core[2 * index + 1, 2 * index] = pivots[index], -pivots[index]
            permutation = torch.randperm(m, generator=generator)
            leads.append(core[permutation][:, permutation])
        lead = torch.stack(leads)
        scale = lead.abs().reshape(pairs, -1).amax(dim=-1)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        order, deferred, pfaffian = engine._lead_pivot_order(lead, scale)
        assert deferred == 0 and engine.n_lead_search_fallbacks_ == 0
        rows = torch.arange(pairs)[:, None]
        entries = lead[rows, order[:, 0::2], order[:, 1::2]]
        torch.testing.assert_close(pfaffian, entries.prod(dim=-1), rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize(
        "log_shift, phase_shift, agrees", [(0.0, 0.0, True), (0.01, 0.01, True), (0.2, 0.0, False), (0.0, 0.3, False)]
    )
    def test_the_search_pivots_are_cross_checked_in_log_magnitude_and_in_phase(self, log_shift, phase_shift, agrees):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        lead, scale = self._unitary_conjugated_leads(3, 16, 0, seed=31)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        order, deferred, pivots, _ = engine._lead_pivot_search(lead, scale, torch.complex64)
        assert deferred == 0
        pivots = pivots.clone()
        pivots[1, 2] = pivots[1, 2] * np.exp(log_shift + 1j * phase_shift)
        pfaffian = engine._pfaffian_in_order(lead, order, pivots)
        assert (pfaffian is not None) == agrees
        if agrees:
            self._assert_pivot_pfaffian(lead, order, deferred, pfaffian)

    def test_a_real_lead_is_searched_in_its_own_precision(self, monkeypatch):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        generator = torch.Generator().manual_seed(29)
        raw = torch.randn(5, 12, 12, dtype=torch.float64, generator=generator)
        lead = raw - raw.transpose(-1, -2)
        scale = lead.abs().reshape(5, -1).amax(dim=-1)
        searched = []
        original = MonomialStringEngine._lead_pivot_search

        def spy(self, lead, scale, dtype):
            searched.append(dtype)
            return original(self, lead, scale, dtype)

        monkeypatch.setattr(MonomialStringEngine, "_lead_pivot_search", spy)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        order, deferred, pfaffian = engine._lead_pivot_order(lead, scale)
        assert searched == [torch.float64] and engine.n_lead_search_fallbacks_ == 0
        assert pfaffian.dtype == torch.float64 and torch.isfinite(pfaffian).all()
        self._assert_pivot_pfaffian(lead, order, deferred, pfaffian)

    def test_the_search_reports_each_pairs_first_rejected_entry_as_its_noise_floor(self):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        generator = torch.Generator().manual_seed(41)
        m = 12
        factors = torch.randn(2, m, m - 2, dtype=torch.complex128, generator=generator)
        core = torch.randn(2, m - 2, m - 2, dtype=torch.complex128, generator=generator)
        singular = factors @ (core - core.transpose(-1, -2)) @ factors.transpose(-1, -2)
        raw = torch.randn(1, m, m, dtype=torch.complex128, generator=generator)
        lead = torch.cat([0.5 * (singular - singular.transpose(-1, -2)), raw - raw.transpose(-1, -2)])
        scale = lead.abs().reshape(3, -1).amax(dim=-1)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        _, deferred, pivots, floor = engine._lead_pivot_search(lead, scale, torch.complex64)
        assert deferred == 2
        assert bool((floor[:2] > 0).all()) and bool((floor[:2] < 1e-4 * scale[:2].float()).all())
        assert float(floor[2]) == 0.0
        assert bool((pivots.abs().amin(dim=-1) >= MonomialStringEngine.LEAD_SEARCH_NOISE_MARGIN * floor).all())

    def test_a_kept_pivot_within_the_noise_margin_sends_the_block_to_the_full_precision_search(self, monkeypatch):
        """The branch of Pf(X) comes from the single-precision pivot phase: a pivot whose round-off could reach its own
        size must not decide it.
        """
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        lead, scale = self._low_rank_leads(5, 14, [12], seed=43)
        original = MonomialStringEngine._lead_pivot_search

        def noisy(self, lead, scale, dtype):
            order, deferred, pivots, floor = original(self, lead, scale, dtype)
            if dtype == torch.complex64:
                floor = floor.clone()
                floor[3] = 0.3 * pivots[3].abs().amin()
            return order, deferred, pivots, floor

        monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_SEARCH_DTYPE", None)
        expected = MonomialStringEngine.__new__(MonomialStringEngine)._lead_pivot_order(lead, scale)
        monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_SEARCH_DTYPE", torch.complex64)
        monkeypatch.setattr(MonomialStringEngine, "_lead_pivot_search", noisy)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        order, deferred, pfaffian = engine._lead_pivot_order(lead, scale)
        assert engine.n_lead_search_fallbacks_ == 1
        assert deferred == expected[1] and torch.equal(order, expected[0]) and torch.equal(pfaffian, expected[2])

    def test_a_compacted_block_keeps_the_alive_entries_in_order_and_pads_with_zeros(self):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        generator = torch.Generator().manual_seed(5)
        pairs, width, m = 3, 6, 8
        local = torch.tensor([[0, 1, 2, 4, 5, 7], [1, 2, 3, 4, 6, 7], [0, 2, 3, 5, 6, 7]])
        alive = torch.zeros((pairs, m), dtype=torch.bool)
        alive[0, [1, 4, 7]] = True
        alive[1, [2, 3, 6, 7]] = True
        alive[2, [5]] = True
        work = torch.randn(pairs, width, width, dtype=torch.complex128, generator=generator)
        dead = ~torch.gather(alive, 1, local)
        work = work.masked_fill(dead[:, :, None] | dead[:, None, :], 0.0)
        compacted, new_local = MonomialStringEngine._compacted_lead(work, local, alive)
        assert compacted.shape == (pairs, 4, 4)
        assert new_local.tolist() == [[1, 4, 7, 0], [2, 3, 6, 7], [5, 0, 2, 3]]
        for pair in range(pairs):
            alive_positions = [position for position in range(width) if not bool(dead[pair, position])]
            count = len(alive_positions)
            index = torch.tensor(alive_positions)
            assert torch.equal(compacted[pair, :count, :count], work[pair][index[:, None], index[None, :]])
            assert not compacted[pair, count:, :].any() and not compacted[pair, :, count:].any()
        same, same_local = MonomialStringEngine._compacted_lead(work, local, torch.ones((pairs, m), dtype=torch.bool))
        assert same is work and same_local is local

    @staticmethod
    def _signed_lead_pfaffian(lead, order, eliminated):
        """``sgn(pi) Pf(A[rho, rho])`` of an order, as _lead_eliminated_pfaffians forms it."""
        import torch_pfaffian

        pairs = int(lead.shape[0])
        rho = order[:, :eliminated]
        inversions = (order[:, :, None] > order[:, None, :]).triu(diagonal=1).sum(dim=(-1, -2))
        block = lead[torch.arange(pairs)[:, None, None], rho[:, :, None], rho[:, None, :]]
        return (1 - 2 * (inversions % 2)) * torch_pfaffian.pfaffian(block)

    @pytest.fixture(autouse=True)
    def _master_on_cpu(self, monkeypatch):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        monkeypatch.setattr(MonomialStringEngine, "MASTER_WICK_ON_CPU", True)

    @pytest.mark.parametrize(
        "graph, n_nodes, n_layers, chi",
        [("dense", 6, 2, 8), ("sparse", 6, 2, 8), ("dense", 5, 3, 16), ("dense", 7, 2, 32)],
    )
    def test_termwise_values_match(self, graph, n_nodes, n_layers, chi):
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        _, device = _ran_device(graph, n_nodes, n_layers, chi)
        branch, engine = device.branch_state, device.string_engine
        observables = _correlation_observables(device.num_wires) + [
            qml.Z(0),
            qml.Identity(0),
            qml.Identity(1),
            qml.X(0) @ qml.Y(1),
        ]
        values = {}
        for lead in (False, True):
            original = MonomialStringEngine.LEAD_ELIMINATION
            try:
                MonomialStringEngine.LEAD_ELIMINATION = lead
                with torch.no_grad():
                    values[lead] = np.asarray(
                        qml.math.toarray(
                            engine.branch_pair_termwise_expvals(
                                observables, list(device.wires), branch.histories, branch.string_pair_mask
                            )
                        ),
                        dtype=float,
                    )
            finally:
                MonomialStringEngine.LEAD_ELIMINATION = original
        np.testing.assert_allclose(values[True], values[False], atol=1e-10)

    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_model_energy_and_gradient_match(self, model_name):
        import majorana_optimization.models as models
        from majorana_optimization.matchcake_patch import MonomialStringEngine

        adjacency = torch.as_tensor(GRAPHS["dense"](n_nodes=6, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for lead in (False, True):
            original = MonomialStringEngine.LEAD_ELIMINATION
            try:
                MonomialStringEngine.LEAD_ELIMINATION = lead
                model = getattr(models, model_name)(
                    chi_threshold=16, n_layers=2, n_iterations=1, random_state=0
                )
                model._set_parameters(adjacency)
                energy = model()
                parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
                gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
                results[lead] = (float(energy.detach()), gradient.numpy())
            finally:
                MonomialStringEngine.LEAD_ELIMINATION = original
        assert results[True][0] == pytest.approx(results[False][0], abs=1e-10)
        np.testing.assert_allclose(results[True][1], results[False][1], atol=1e-8)

