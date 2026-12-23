import itertools

import numpy as np
import pytest
import torch

from majorana_optimization.maxcut import DenseMaxCutInstance
from majorana_optimization.models import GammaMeanField
from majorana_optimization.orbital_sptm import orthonormal_orbitals


class TestGammaMeanFieldSampling:
    """Exact Z-basis sampling of the fitted mean field, with no statevector anywhere."""

    @staticmethod
    def _fitted(n_nodes: int = 12, seed: int = 3, **kwargs) -> GammaMeanField:
        """:return: a gammaMF fitted on a dense instance.
        :rtype: GammaMeanField
        """
        adjacency = DenseMaxCutInstance(n_nodes, seed).adjacency
        model = GammaMeanField(n_iterations=kwargs.pop("n_iterations", 60), n_restarts=1, random_state=0, **kwargs)
        model.fit(adjacency)
        return model

    def test_the_distribution_matches_an_independent_dense_reconstruction(self) -> None:
        """``det D_SS`` against ``|det C[S, :]|^2``, computed two different ways."""
        n_nodes, filling = 8, 4
        torch.manual_seed(0)
        orbitals = orthonormal_orbitals(torch.randn(n_nodes, n_nodes, dtype=torch.float64))[:, :filling]
        density = (orbitals @ orbitals.T).numpy()
        columns = orbitals.numpy()
        for pattern in itertools.combinations(range(n_nodes), filling):
            rows = np.ix_(pattern, pattern)
            oracle = float(np.linalg.det(columns[np.ix_(pattern, range(filling))])) ** 2
            assert float(np.linalg.det(density[rows])) == pytest.approx(oracle, abs=1e-14)

    def test_every_shot_carries_exactly_the_filling(self) -> None:
        model = self._fitted()
        bits = model.sample(n_shots=500)
        assert tuple(bits.shape) == (500, model.n_qubits_)
        assert set(bits.sum(dim=1).tolist()) == {model.filling_}

    def test_the_sampled_frequencies_reproduce_the_oracle(self) -> None:
        """The whole distribution, not just its mean, on a state that is genuinely not a product state."""
        model = self._fitted()
        n_nodes, filling = model.n_qubits_, model.filling_
        torch.manual_seed(7)
        model._orbital_matrix = orthonormal_orbitals(torch.randn(n_nodes, n_nodes, dtype=torch.float64))[:, :filling]
        model._occupation_table = None

        shots = 400_000
        bits = model.sample(n_shots=shots).numpy()
        counts: dict = {}
        for row in bits:
            key = tuple(np.flatnonzero(row))
            counts[key] = counts.get(key, 0) + 1
        columns = model._orbital_matrix.numpy()
        worst = 0.0
        for pattern in itertools.combinations(range(n_nodes), filling):
            oracle = float(np.linalg.det(columns[np.ix_(pattern, range(filling))])) ** 2
            worst = max(worst, abs(counts.get(pattern, 0) / shots - oracle))
        assert worst < 3.0 / np.sqrt(shots), f"max deviation {worst:.5f} exceeds sampling error"

    def test_the_fitted_mean_field_is_numerically_a_product_state(self) -> None:
        """Recorded because it decides what a sampled read-out of this model can ever show."""
        model = self._fitted(n_nodes=12, seed=3, n_iterations=300)
        occupied = model._orbital_matrix[:, : model.filling_]
        density = (occupied @ occupied.T).numpy()
        occupations = np.diag(density)
        assert np.abs(occupations - np.round(occupations)).max() < 1e-5
        bits = model.sample(n_shots=2000).numpy()
        assert len({tuple(row) for row in bits}) == 1, "a product state must give one pattern"

    def test_the_cut_contraction_matches_a_brute_force_score(self) -> None:
        n_nodes = 10
        adjacency = DenseMaxCutInstance(n_nodes, 1).adjacency
        model = self._fitted(n_nodes=n_nodes, seed=1)
        torch.manual_seed(3)
        model._orbital_matrix = orthonormal_orbitals(torch.randn(n_nodes, n_nodes, dtype=torch.float64))[
            :, : model.filling_
        ]
        model._occupation_table = None
        bits = model.sample(n_shots=200)
        cuts = model.get_cuts_from_bitstring(bits).numpy()
        raw = bits.numpy()
        for shot in range(len(raw)):
            expected = sum(
                adjacency[i, j] for i in range(n_nodes) for j in range(i + 1, n_nodes) if raw[shot, i] != raw[shot, j]
            )
            assert cuts[shot] == pytest.approx(expected, abs=1e-9)

    def test_the_cut_read_out_does_not_build_a_shot_by_shot_matrix(self) -> None:
        """``b W (1 - b)`` row-wise, never as a matrix product."""
        model = self._fitted(n_nodes=8, seed=2)
        cuts = model.get_cuts_from_bitstring(model.sample(n_shots=60_000))
        assert cuts.shape == (60_000,)

    def test_too_large_a_table_refuses_rather_than_crawling(self) -> None:
        model = self._fitted(n_nodes=8, seed=0)
        model.SAMPLE_MAX_PATTERNS = 10
        model._occupation_table = None
        with pytest.raises(NotImplementedError, match="patterns"):
            model.sample(n_shots=4)

    def test_batches_differ_and_the_run_stays_reproducible(self) -> None:
        """``seed_offset`` is load-bearing, and the read-out draws in batches."""
        model = self._fitted(n_nodes=10, seed=4)
        torch.manual_seed(5)
        model._orbital_matrix = orthonormal_orbitals(torch.randn(10, 10, dtype=torch.float64))[:, : model.filling_]
        model._occupation_table = None
        first = model.sample(n_shots=300, seed_offset=0)
        second = model.sample(n_shots=300, seed_offset=1)
        again = model.sample(n_shots=300, seed_offset=0)
        assert not torch.equal(first, second), "two batches must not be the same draw"
        assert torch.equal(first, again), "the same batch index must reproduce"

    def test_the_batch_key_does_not_collide_across_cells(self) -> None:
        """``random_state + seed_offset`` is the obvious key and it collides, which a sum always will."""
        model = self._fitted(n_nodes=10, seed=4)
        torch.manual_seed(5)
        model._orbital_matrix = orthonormal_orbitals(torch.randn(10, 10, dtype=torch.float64))[:, : model.filling_]
        model._occupation_table = None

        model.random_state = 5
        collides = model.sample(n_shots=400, seed_offset=0)
        model.random_state = 4
        other = model.sample(n_shots=400, seed_offset=1)
        assert not torch.equal(collides, other), "(5, 0) and (4, 1) sum to 5 and must still differ"

        model.random_state = 5
        assert torch.equal(model.sample(n_shots=400, seed_offset=0), collides)

    def test_the_rank_reaches_the_row_rather_than_reading_as_absent(self) -> None:
        model = self._fitted(n_nodes=8, seed=0)
        assert hasattr(model, "chi_recorded_")
        assert int(model.chi_recorded_) == 1
