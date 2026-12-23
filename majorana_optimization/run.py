import json
import sys
import time
import traceback
from pathlib import Path
from typing import List, Optional

import click

from .experiments import EXPERIMENT_REGISTRY
from .experiments.config import ExperimentConfig
from .experiments.json_safety import json_safe


@click.command()
@click.option("--config", "config_file", default="config.yaml", type=click.Path(exists=True), help="Experiment config.")
@click.option("--output", "output_dir", default="results", type=click.Path(), help="Folder the results are written to.")
@click.option("--experiment", default=None, type=str, help="Run only the jobs of this experiment.")
@click.option("--job", "job_hash", default=None, type=str, help="Run only the job with this hash.")
@click.option("--list", "list_jobs", is_flag=True, help="Print the selected jobs and run nothing.")
def main(
    config_file: str, output_dir: str, experiment: Optional[str], job_hash: Optional[str], list_jobs: bool
) -> None:
    """Run every selected job of the config that has no finished result yet.

    A job that fails is reported and the next one runs; the exit code is 1 if any job failed.
    """
    if experiment is not None and experiment not in EXPERIMENT_REGISTRY:
        raise click.ClickException(f"unknown experiment {experiment!r}; expected one of {sorted(EXPERIMENT_REGISTRY)}")
    config = ExperimentConfig.from_yaml_file(Path(config_file))
    jobs = [
        job
        for job in config.to_jobs()
        if (experiment is None or job.experiment == experiment) and (job_hash is None or job.hash == job_hash)
    ]
    if not jobs:
        raise click.ClickException(f"no job of {config_file} matches the selection")
    if list_jobs:
        for job in jobs:
            click.echo(f"{job.hash} {job.experiment} {json.dumps(job.params, sort_keys=True, default=str)}")
        return
    failed: List[str] = []
    for index, job in enumerate(jobs):
        job_dir = Path(output_dir) / job.hash
        if (job_dir / "state.finished").is_file():
            continue
        job_dir.mkdir(parents=True, exist_ok=True)
        click.echo(f"[{index + 1}/{len(jobs)}] {job.experiment} {job.hash} {json.dumps(job.params, default=str)[:200]}")
        start = time.perf_counter()
        try:
            result = EXPERIMENT_REGISTRY[job.experiment].attach_job_directory(job_dir).run(job.params)
        except Exception:  # noqa: BLE001
            click.echo(f"job {job.hash} failed:\n{traceback.format_exc()}", err=True)
            failed.append(job.hash)
            continue
        payload, non_finite = json_safe(
            {
                "experiment": job.experiment,
                "hash": job.hash,
                "params": job.params,
                "wall_time": time.perf_counter() - start,
                "result": result,
            }
        )
        for path in non_finite:
            click.echo(f"job {job.hash}: non-finite value at {path} recorded as null", err=True)
        (job_dir / "result.json").write_text(json.dumps(payload, indent=2, default=str, allow_nan=False))
        (job_dir / "state.finished").touch()
    if failed:
        click.echo(f"{len(failed)} job(s) failed: {' '.join(failed)}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
