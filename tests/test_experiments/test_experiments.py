import json
import math
from collections import Counter
from pathlib import Path

import pytest

from majorana_optimization.experiments import EXPERIMENT_REGISTRY
from majorana_optimization.experiments.config import ExperimentConfig
from majorana_optimization.experiments.job import Job

PAPER_CONFIG = Path(__file__).resolve().parents[2] / "config.yaml"

SMALL_CONFIG = {
    "chord_sweep": {
        "n_nodes": [6],
        "n_chords": [0, 2],
        "n_layers": [1],
        "seeds": [0],
        "n_iterations": 3,
        "optimizer": "Adam",
        "learning_rate": 0.05,
        "chi_thresholds": [1, 4],
        "n_round_hyperplanes": 16,
        "qaoa_readouts": ["sampling", "rounding"],
        "reoptimized_methods": ["gammaQAOA-truncation", "gammaQAOA-fSWAP"],
        "reoptimized_chi_thresholds": [1],
        "transfer_methods": ["gammaQAOA-fSWAP"],
        "transfer_chi_thresholds": [1],
    },
    "sampling_vs_rounding": {
        "graphs": ["sparse"],
        "n_nodes": [6],
        "seeds": [0],
        "n_layers": 1,
        "chi_threshold": 1,
        "n_iterations": 3,
        "n_shots": 64,
        "n_round_hyperplanes": 64,
        "rounding_checkpoints": [1, 64],
        "sampling_checkpoints": [1, 64],
    },
    "maxcut_gamma_qaoa": {
        "graphs": ["sparse"],
        "n_nodes": [6],
        "seeds": [0],
        "n_layers": 1,
        "n_iterations": 3,
        "n_roundings": 64,
        "chi_threshold": 1,
        "methods": [
            {"name": "QAOA"},
            {"name": "gammaQAOA-truncation"},
            {"name": "gammaQAOA-truncation", "chi_threshold": 4, "transfer_to_qaoa": True},
            {"name": "gammaQAOA-fSWAP"},
            {"name": "gammaMF", "n_iterations": 20, "n_restarts": 1},
            {"name": "GW", "max_sweeps": 50},
        ],
    },
    "maxcut_gamma_mf": {
        "n_nodes": [8],
        "seeds": [0],
        "methods": [
            {"name": "gammaMF", "n_iterations": 20, "n_restarts": 1, "n_round_hyperplanes": 64},
            {"name": "GW", "n_roundings": 64, "max_sweeps": 50},
            {"name": "ADAPT-Clifford"},
            {"name": "gammaMF", "graph": "sparse", "n_iterations": 20, "n_restarts": 1, "n_round_hyperplanes": 64},
        ],
    },
    "gamma_mf_filling_sweep": {
        "graphs": ["dense"],
        "n_nodes": [8],
        "seeds": [0],
        "filling_ratio_points": 2,
        "n_iterations": 20,
        "n_restarts": 1,
        "n_round_hyperplanes": 64,
    },
}


def _numbers(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, float):
        yield value


class TestExperimentConfig:
    def test_paper_config_expands_to_the_jobs_of_the_paper(self):
        jobs = ExperimentConfig.from_yaml_file(PAPER_CONFIG).to_jobs()
        assert Counter(job.experiment for job in jobs) == {
            "chord_sweep": 2380,
            "sampling_vs_rounding": 320,
            "maxcut_gamma_qaoa": 1080,
            "maxcut_gamma_mf": 990,
            "gamma_mf_filling_sweep": 180,
        }

    def test_job_hashes_are_unique_and_deterministic(self):
        first = [job.hash for job in ExperimentConfig.from_yaml_file(PAPER_CONFIG).to_jobs()]
        second = [job.hash for job in ExperimentConfig.from_yaml_file(PAPER_CONFIG).to_jobs()]
        assert first == second
        assert len(set(first)) == len(first)

    def test_unknown_experiment_is_refused(self):
        with pytest.raises(KeyError):
            ExperimentConfig({"unknown": {}}).to_jobs()


class TestJob:
    def test_hash_depends_on_the_experiment_and_the_parameters(self):
        assert Job("a", {"x": 1}).hash == Job("a", {"x": 1}).hash
        assert Job("a", {"x": 1}).hash != Job("a", {"x": 2}).hash
        assert Job("a", {"x": 1}).hash != Job("b", {"x": 1}).hash


class TestExperiments:
    @pytest.mark.parametrize("name", sorted(SMALL_CONFIG))
    def test_every_job_of_a_small_config_runs_and_returns_finite_numbers(self, name, tmp_path):
        jobs = ExperimentConfig({name: SMALL_CONFIG[name]}).to_jobs()
        assert jobs
        for job in jobs:
            job_dir = tmp_path / job.hash
            job_dir.mkdir()
            result = EXPERIMENT_REGISTRY[job.experiment].attach_job_directory(job_dir).run(job.params)
            payload = {"experiment": job.experiment, "hash": job.hash, "params": job.params, "result": result}
            (job_dir / "result.json").write_text(json.dumps(payload, default=str))
            (job_dir / "state.finished").touch()
            assert result
            assert all(math.isfinite(number) for number in _numbers(result))

    def test_chord_sweep_evaluates_qaoa_at_the_angles_of_each_reoptimized_model(self, tmp_path):
        jobs = ExperimentConfig({"chord_sweep": SMALL_CONFIG["chord_sweep"]}).to_jobs()
        job = next(job for job in jobs if job.params.get("reoptimized_method") == "gammaQAOA-truncation")
        rows = EXPERIMENT_REGISTRY["chord_sweep"].attach_job_directory(tmp_path).run(job.params)["rows"]
        assert [row["method"] for row in rows] == [
            "gammaQAOA-truncation (rounding)",
            "QAOA@gammaQAOA-truncation (rounding)",
        ]

    def test_chord_sweep_transfer_needs_its_finished_source_job(self, tmp_path):
        jobs = ExperimentConfig({"chord_sweep": SMALL_CONFIG["chord_sweep"]}).to_jobs()
        job = next(job for job in jobs if job.params.get("transferred_method"))
        job_dir = tmp_path / job.hash
        job_dir.mkdir()
        with pytest.raises(FileNotFoundError):
            EXPERIMENT_REGISTRY["chord_sweep"].attach_job_directory(job_dir).run(job.params)
