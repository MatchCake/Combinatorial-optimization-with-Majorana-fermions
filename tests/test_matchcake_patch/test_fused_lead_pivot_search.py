import numpy as np
import pytest
import torch

import tests.test_matchcake_patch.test_batched_exact_expvals as lead_tests
from majorana_optimization.matchcake_patch import FusedLeadPivotSearch, MonomialStringEngine
from majorana_optimization.matchcake_patch import fused_lead_pivot_search as fused_module
from tests.configs import LOOSE_TOLERANCE

GPU_ONLY = pytest.mark.skipif(
    not (torch.cuda.is_available() and fused_module.TRITON_AVAILABLE), reason="the fused search needs CUDA and Triton"
)
HELPERS = lead_tests.TestLeadElimination


@pytest.mark.filterwarnings("error:fused lead pivot search failed")
class TestFusedLeadPivotSearch:
    @staticmethod
    def _searches(lead, scale, monkeypatch):
        """The single-precision search of the same CUDA blocks, fused and unfused, as CPU tensors."""
        results = {}
        for fused in (True, False):
            monkeypatch.setattr(MonomialStringEngine, "FUSED_LEAD_SEARCH", fused)
            engine = MonomialStringEngine.__new__(MonomialStringEngine)
            order, deferred, pivots, floor = engine._lead_pivot_search(lead.cuda(), scale.cuda(), torch.complex64)
            results[fused] = (order.cpu(), deferred, pivots.cpu(), floor.cpu())
        return results[True], results[False]

    @staticmethod
    def _oriented_pivots(order, pivots):
        """The pivots ``A[p, q]`` of an order, each as ``A[min, max]`` of its two indices."""
        steps = int(pivots.shape[-1])
        first, second = order[:, 0 : 2 * steps : 2], order[:, 1 : 2 * steps : 2]
        return torch.where(first < second, pivots, -pivots)

    @staticmethod
    def _full_search(lead, scale, fraction, tolerance=MonomialStringEngine.LEAD_PIVOT_TOLERANCE):
        """Every pair searched to its own stop (no exit check), with the given compaction, as CPU tensors."""
        search = FusedLeadPivotSearch(tolerance, 10**6, fraction, MonomialStringEngine._compacted_lead)
        return tuple(tensor.cpu() for tensor in search.search(lead.cuda(), scale.cuda()))

    @staticmethod
    def _graded_leads(small_blocks, blocks, seed):
        """Permuted block-diagonal leads, one pair per entry of ``small_blocks``: pivot magnitudes from 1 down to 0.2, the
        last ``small_blocks[pair]`` of them 1e-6 (under the tolerance).
        """
        generator = torch.Generator().manual_seed(seed)
        m = 2 * blocks
        leads = []
        for count in small_blocks:
            magnitudes = torch.linspace(1.0, 0.2, blocks, dtype=torch.float64)
            if count:
                magnitudes[-count:] = 1e-6
            phases = 2 * np.pi * torch.rand(blocks, generator=generator).to(torch.float64)
            core = torch.zeros(m, m, dtype=torch.complex128)
            for index in range(blocks):
                pivot = magnitudes[index] * torch.exp(1j * phases[index])
                core[2 * index, 2 * index + 1], core[2 * index + 1, 2 * index] = pivot, -pivot
            permutation = torch.randperm(m, generator=generator)
            leads.append(core[permutation][:, permutation])
        lead = torch.stack(leads)
        return lead, lead.abs().reshape(len(small_blocks), -1).amax(dim=-1)

    @staticmethod
    def _padded_leads(pairs, m_true, n_pads, true_scale, seed):
        """A merged block's lead: a corank-2 true part of the given scale plus ``[[0, 1], [-1, 0]]`` pad blocks,
        symmetrically permuted, with the scale of the true part only (as ``PaddedLeadMaster`` reports it).
        """
        true, _ = HELPERS._unitary_conjugated_leads(pairs, m_true, 1, seed=seed)
        true = true / true.abs().reshape(pairs, -1).amax(dim=-1)[:, None, None] * true_scale
        m = m_true + 2 * n_pads
        lead = torch.zeros(pairs, m, m, dtype=torch.complex128)
        lead[:, :m_true, :m_true] = true
        for index in range(n_pads):
            row = m_true + 2 * index
            lead[:, row, row + 1], lead[:, row + 1, row] = 1.0, -1.0
        generator = torch.Generator().manual_seed(seed + 1)
        for pair in range(pairs):
            permutation = torch.randperm(m, generator=generator)
            lead[pair] = lead[pair][permutation][:, permutation]
        return lead, torch.full((pairs,), float(true_scale), dtype=torch.float64)

    @staticmethod
    def _counted_searches(monkeypatch):
        calls = []
        original = FusedLeadPivotSearch.search

        def counted(self, lead, scale):
            calls.append(int(lead.shape[-1]))
            return original(self, lead, scale)

        monkeypatch.setattr(FusedLeadPivotSearch, "search", counted)
        return calls

    def test_it_supports_only_single_precision_complex_cuda_searches(self):
        lead = torch.zeros((2, 4, 4), dtype=torch.complex128)
        assert not FusedLeadPivotSearch.supports(lead, torch.complex64)
        if torch.cuda.is_available():  # pragma: no cover
            on_device = lead.cuda()
            assert FusedLeadPivotSearch.supports(on_device, torch.complex64) == fused_module.TRITON_AVAILABLE
            assert not FusedLeadPivotSearch.supports(on_device, torch.complex128)
            assert not FusedLeadPivotSearch.supports(on_device[:, :1, :1], torch.complex64)
            assert not FusedLeadPivotSearch.supports(on_device[:0], torch.complex64)

    @pytest.mark.parametrize("fraction, compact", [(None, None), (0.75, 0.75), (1.0, None), (0.0, None), (0.3, 0.3)])
    def test_a_fraction_outside_the_open_unit_interval_turns_compaction_off(self, fraction, compact):
        search = FusedLeadPivotSearch(1e-4, 0, fraction, MonomialStringEngine._compacted_lead)
        assert search.compact_fraction == compact and search.sync_interval == 1

    @GPU_ONLY
    @pytest.mark.parametrize("interval", [1, 4])
    @pytest.mark.parametrize("fraction", [None, 0.75, 0.3])
    @pytest.mark.parametrize(
        "m, ranks",
        [(2, [2]), (3, [2]), (12, [12]), (13, [6]), (16, [16, 14, 8, 2]), (21, [20, 18, 12]), (70, [70, 66, 40])],
    )
    def test_it_keeps_the_pivots_and_the_deferral_of_the_pytorch_search(
        self, m, ranks, fraction, interval, monkeypatch
    ):  # pragma: no cover
        monkeypatch.setattr(MonomialStringEngine, "PIVOT_SYNC_INTERVAL", interval)
        monkeypatch.setattr(MonomialStringEngine, "PIVOT_COMPACT_FRACTION", fraction)
        calls = self._counted_searches(monkeypatch)
        pairs = 2 * len(ranks) + 1
        lead, scale = HELPERS._low_rank_leads(pairs, m, ranks, seed=5 * m + len(ranks))
        (order, deferred, pivots, floor), (want_order, want_deferred, want_pivots, want_floor) = self._searches(
            lead, scale, monkeypatch
        )
        assert calls, "the fused search never ran, so this test would prove nothing"
        assert deferred == want_deferred == m - 2 * (min(ranks) // 2)
        HELPERS._assert_same_pivots(lead, order, want_order, deferred)
        oriented = self._oriented_pivots(order, pivots)
        want_oriented = self._oriented_pivots(want_order, want_pivots)
        tolerance = LOOSE_TOLERANCE * float(want_pivots.abs().max()) if want_pivots.numel() else 0.0
        np.testing.assert_allclose(oriented.numpy(), want_oriented.numpy(), rtol=LOOSE_TOLERANCE, atol=tolerance)
        assert torch.equal(floor == 0, want_floor == 0)

    @GPU_ONLY
    @pytest.mark.parametrize("m, zero_blocks", [(176, 1), (240, 1), (342, 0), (64, 3)])
    def test_the_pivot_order_is_exact_at_large_lead_sizes(self, m, zero_blocks, monkeypatch):  # pragma: no cover
        calls = self._counted_searches(monkeypatch)
        lead, scale = HELPERS._unitary_conjugated_leads(3, m, zero_blocks, seed=m + zero_blocks)
        results = {}
        for fused in (True, False):
            monkeypatch.setattr(MonomialStringEngine, "FUSED_LEAD_SEARCH", fused)
            engine = MonomialStringEngine.__new__(MonomialStringEngine)
            order, deferred, pfaffian = engine._lead_pivot_order(lead.cuda(), scale.cuda())
            results[fused] = (order.cpu(), deferred, pfaffian.cpu(), engine.n_lead_search_fallbacks_)
        assert calls
        (order, deferred, pfaffian, _), (want_order, want_deferred, want_pfaffian, _) = results[True], results[False]
        assert deferred == want_deferred == 2 * zero_blocks
        HELPERS._assert_pivot_pfaffian(lead, order, deferred, pfaffian)
        HELPERS._assert_pivot_pfaffian(lead, want_order, want_deferred, want_pfaffian)

    @GPU_ONLY
    @pytest.mark.parametrize("fraction", [None, 0.75, 0.3])
    @pytest.mark.parametrize("m, ranks", [(16, [16, 14, 8, 2]), (21, [20, 18, 12, 4]), (90, [90, 80, 46, 10])])
    def test_every_pair_searches_in_a_batch_as_it_does_alone(self, m, ranks, fraction):  # pragma: no cover
        """Run to each pair's own stop, a batch of pairs of different ranks pads the pairs that stop early (the valid width
        ``limit`` of every compacted pair): every pair's pivots, deferral and floor must be its own.
        """
        pairs = 2 * len(ranks)
        lead, scale = HELPERS._low_rank_leads(pairs, m, ranks, seed=11 * m + len(ranks))
        sequence, alive, pivots, floor = self._full_search(lead, scale, fraction)
        for pair in range(pairs):
            alone = self._full_search(lead[pair : pair + 1], scale[pair : pair + 1], fraction)
            assert torch.equal(sequence[pair], alone[0][0]) and torch.equal(alive[pair], alone[1][0])
            np.testing.assert_allclose(pivots[pair].numpy(), alone[2][0].numpy(), rtol=1e-6)
            np.testing.assert_allclose(floor[pair].numpy(), alone[3][0].numpy(), rtol=1e-6)
        rank = torch.tensor([ranks[pair % len(ranks)] for pair in range(pairs)])
        assert torch.equal((~alive).sum(dim=-1), rank)
        assert torch.equal(floor > 0, rank <= m - 2)

    @GPU_ONLY
    @pytest.mark.parametrize("factor", [1e-6, 1e6])
    def test_the_floors_and_pivots_come_out_in_the_blocks_own_units(self, factor):  # pragma: no cover
        lead, scale = self._graded_leads([0, 1, 2, 3], blocks=12, seed=19)
        sequence, alive, pivots, floor = self._full_search(lead, scale, 0.75)
        scaled = self._full_search(lead * factor, scale * factor, 0.75)
        assert torch.equal(scaled[0], sequence) and torch.equal(scaled[1], alive)
        np.testing.assert_allclose(floor.numpy(), [0.0, 1e-6, 1e-6, 1e-6], rtol=1e-5)
        accepted = sequence[:, 0::2] >= 0
        np.testing.assert_allclose(scaled[2][accepted].numpy(), (pivots[accepted] * factor).numpy(), rtol=1e-5)
        np.testing.assert_allclose(scaled[3].numpy(), (floor * factor).numpy(), rtol=1e-5)

    @GPU_ONLY
    @pytest.mark.parametrize("tolerance", [1e-7, 1e-10])
    def test_a_tolerance_under_the_round_off_still_eliminates_every_index_once(self, tolerance):  # pragma: no cover
        """Exactly rank-deficient pairs at a tolerance under single-precision round-off: the search accepts the round-off
        of the singular directions (the engine then searches again in full precision), so it must keep eliminating the
        zeroed pivot rows and columns, never an index twice.
        """
        m = 24
        lead, scale = HELPERS._low_rank_leads(6, m, [24, 16, 8], seed=23)
        sequence, alive, _, _ = self._full_search(lead, scale, 0.75, tolerance=tolerance)
        for pair in range(6):
            chosen = sequence[pair][sequence[pair] >= 0]
            assert int(chosen.unique().numel()) == int(chosen.numel())
            assert torch.equal(torch.sort(chosen).values, torch.nonzero(~alive[pair])[:, 0])

    @GPU_ONLY
    @pytest.mark.parametrize("true_scale", [1e-12, 1e-20, 1e-30])
    def test_the_pad_blocks_of_a_merged_block_stay_in_range_at_tiny_scales(
        self, true_scale, monkeypatch
    ):  # pragma: no cover
        """Pad entries are 1 / scale once scaled: their magnitude must not overflow and stop the pair."""
        lead, scale = self._padded_leads(4, 40, 3, true_scale, seed=29)
        (_, deferred, _, floor), (_, want_deferred, _, _) = self._searches(lead, scale, monkeypatch)
        assert deferred == want_deferred == 2 and bool(torch.isfinite(floor).all())

    @GPU_ONLY
    def test_a_batch_past_the_32_bit_offsets_matches_its_pairs_alone(self):  # pragma: no cover
        """``P m^2`` complex entries past ``2^30`` (float offsets past ``2^31``): the batch offsets must be 64-bit."""
        if torch.cuda.get_device_properties(0).total_memory < 40 * 2**30:
            pytest.skip("needs a 40 GB GPU")
        m, distinct = 100, 8
        pairs = 2**31 // (2 * m * m) + 64
        base, base_scale = HELPERS._low_rank_leads(distinct, m, [100, 98, 90, 60], seed=31)
        lead = base.to(torch.complex64).cuda().repeat((pairs + distinct - 1) // distinct, 1, 1)[:pairs]
        scale = base_scale.cuda().repeat((pairs + distinct - 1) // distinct)[:pairs]
        search = FusedLeadPivotSearch(
            MonomialStringEngine.LEAD_PIVOT_TOLERANCE, 10**6, 0.75, MonomialStringEngine._compacted_lead
        )
        sequence, alive, _, floor = search.search(lead, scale)
        del lead
        alone = self._full_search(base, base_scale, 0.75)
        for pair in (0, pairs // 2, pairs - distinct - 1, pairs - 1):
            assert torch.equal(sequence[pair].cpu(), alone[0][pair % distinct])
            assert torch.equal(alive[pair].cpu(), alone[1][pair % distinct])
            np.testing.assert_allclose(float(floor[pair]), float(alone[3][pair % distinct]), rtol=1e-6)

    @GPU_ONLY
    def test_a_round_off_pivot_sends_the_block_to_the_full_precision_search(self, monkeypatch):  # pragma: no cover
        """Exact corank 2 at a tolerance under single-precision round-off, as in the unfused test."""
        generator = torch.Generator().manual_seed(17)
        pairs, m = 4, 10
        factors = torch.randn(pairs, m, m - 2, dtype=torch.complex128, generator=generator)
        core = torch.randn(pairs, m - 2, m - 2, dtype=torch.complex128, generator=generator)
        lead = factors @ (core - core.transpose(-1, -2)) @ factors.transpose(-1, -2)
        lead = 0.5 * (lead - lead.transpose(-1, -2))
        scale = lead.abs().reshape(pairs, -1).amax(dim=-1)
        monkeypatch.setattr(MonomialStringEngine, "LEAD_PIVOT_TOLERANCE", 1e-12)
        calls = self._counted_searches(monkeypatch)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        order, deferred, pfaffian = engine._lead_pivot_order(lead.cuda(), scale.cuda())
        assert calls and engine.n_lead_search_fallbacks_ == 1 and deferred == 2
        HELPERS._assert_pivot_pfaffian(lead, order.cpu(), deferred, pfaffian.cpu())

    @GPU_ONLY
    def test_each_pairs_first_rejected_entry_is_its_noise_floor(self, monkeypatch):  # pragma: no cover
        generator = torch.Generator().manual_seed(41)
        m = 12
        factors = torch.randn(2, m, m - 2, dtype=torch.complex128, generator=generator)
        core = torch.randn(2, m - 2, m - 2, dtype=torch.complex128, generator=generator)
        singular = factors @ (core - core.transpose(-1, -2)) @ factors.transpose(-1, -2)
        raw = torch.randn(1, m, m, dtype=torch.complex128, generator=generator)
        lead = torch.cat([0.5 * (singular - singular.transpose(-1, -2)), raw - raw.transpose(-1, -2)])
        scale = lead.abs().reshape(3, -1).amax(dim=-1)
        (_, deferred, pivots, floor), _ = self._searches(lead, scale, monkeypatch)
        assert deferred == 2
        assert bool((floor[:2] > 0).all()) and bool((floor[:2] < 1e-4 * scale[:2].float()).all())
        assert float(floor[2]) == 0.0
        assert bool((pivots.abs().amin(dim=-1) >= MonomialStringEngine.LEAD_SEARCH_NOISE_MARGIN * floor).all())

    @GPU_ONLY
    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_a_non_finite_entry_stops_its_pair_where_it_would_be_the_pivot(self, bad, monkeypatch):  # pragma: no cover
        lead, scale = HELPERS._unitary_conjugated_leads(3, 16, 0, seed=7)
        lead[1, 2, 5], lead[1, 5, 2] = bad, -bad
        (order, deferred, _, floor), (_, want_deferred, _, _) = self._searches(lead, scale, monkeypatch)
        assert deferred == 16 and torch.equal(order, torch.arange(16).expand(3, 16))
        assert float(floor[1]) == float("inf") and bool((floor[[0, 2]] == 0).all())
        assert want_deferred == (16 if np.isnan(bad) else 14)

    @GPU_ONLY
    def test_tied_pivots_keep_a_valid_order_and_the_deferral(self, monkeypatch):  # pragma: no cover
        """Permuted block-diagonal leads with equal pivot magnitudes: the order may differ, Pf(X) may not."""
        generator = torch.Generator().manual_seed(3)
        pairs, blocks = 4, 20
        m = 2 * blocks
        leads = []
        for _ in range(pairs):
            core = torch.zeros(m, m, dtype=torch.complex128)
            for index in range(blocks):
                core[2 * index, 2 * index + 1], core[2 * index + 1, 2 * index] = 1.0, -1.0
            permutation = torch.randperm(m, generator=generator)
            leads.append(core[permutation][:, permutation])
        lead = torch.stack(leads)
        scale = lead.abs().reshape(pairs, -1).amax(dim=-1)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        order, deferred, pfaffian = engine._lead_pivot_order(lead.cuda(), scale.cuda())
        assert deferred == 0 and engine.n_lead_search_fallbacks_ == 0
        HELPERS._assert_pivot_pfaffian(lead, order.cpu(), deferred, pfaffian.cpu())

    @GPU_ONLY
    def test_a_failed_fused_search_warns_once_and_runs_the_pytorch_search(self, monkeypatch):  # pragma: no cover
        def broken(self, lead, scale):
            raise RuntimeError("no compiler")

        monkeypatch.setattr(FusedLeadPivotSearch, "search", broken)
        monkeypatch.setattr(MonomialStringEngine, "_fused_lead_search_failed", False)
        lead, scale = HELPERS._low_rank_leads(3, 12, [10], seed=2)
        engine = MonomialStringEngine.__new__(MonomialStringEngine)
        with pytest.warns(RuntimeWarning, match="fused lead pivot search failed"):
            first = engine._lead_pivot_search(lead.cuda(), scale.cuda(), torch.complex64)
        assert MonomialStringEngine._fused_lead_search_failed
        monkeypatch.setattr(MonomialStringEngine, "FUSED_LEAD_SEARCH", False)
        reference = engine._lead_pivot_search(lead.cuda(), scale.cuda(), torch.complex64)
        assert first[1] == reference[1] and torch.equal(first[0], reference[0])

    @GPU_ONLY
    @pytest.mark.parametrize("model_name", ["GammaQaoa", "GammaQaoaFswap"])
    def test_the_model_energy_and_gradient_do_not_depend_on_the_fused_search(
        self, model_name, monkeypatch
    ):  # pragma: no cover
        import majorana_optimization.models as models

        calls = self._counted_searches(monkeypatch)
        adjacency = torch.as_tensor(lead_tests.GRAPHS["dense"](n_nodes=7, seed=0).adjacency, dtype=torch.float64)
        results = {}
        for fused in (True, False):
            monkeypatch.setattr(MonomialStringEngine, "FUSED_LEAD_SEARCH", fused)
            model = getattr(models, model_name)(
                chi_threshold=16, n_layers=2, n_iterations=1, random_state=0
            )
            model.to(torch.device("cuda"))
            model._set_parameters(adjacency.cuda())
            energy = model()
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(energy, parameters)])
            results[fused] = (float(energy.detach()), gradient.detach().cpu().numpy())
        assert calls, "the fused search never ran, so this test would prove nothing"
        assert results[True][0] == pytest.approx(results[False][0], rel=1e-12, abs=1e-13)
        np.testing.assert_allclose(results[True][1], results[False][1], rtol=1e-9, atol=1e-11)
