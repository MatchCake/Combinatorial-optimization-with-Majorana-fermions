from pathlib import Path
from typing import Any, Dict, List, Union

import yaml

from .job import Job


class ExperimentConfig:
    """The config of a run: one section per experiment.

    :param experiments: the config section of each experiment, by experiment name.
    """

    @classmethod
    def from_yaml_file(cls, path: Union[str, Path]) -> "ExperimentConfig":
        """Load a config from a YAML file.

        :param path: the config file path.
        :return: the parsed config.
        :rtype: ExperimentConfig
        """
        with open(path) as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict) or not isinstance(raw.get("experiments"), dict):
            raise ValueError(f"{path} must hold an 'experiments' mapping, one section per experiment")
        return cls(experiments=dict(raw["experiments"]))

    def __init__(self, experiments: Dict[str, Dict[str, Any]]) -> None:
        self._experiments = dict(experiments)

    def to_jobs(self) -> List[Job]:
        """Expand every experiment section into its jobs.

        :return: all jobs of the config, in a deterministic order.
        :rtype: List[Job]
        """
        from . import EXPERIMENT_REGISTRY

        jobs: List[Job] = []
        for name, section in self._experiments.items():
            if name not in EXPERIMENT_REGISTRY:
                raise KeyError(f"unknown experiment {name!r} in the config")
            jobs.extend(EXPERIMENT_REGISTRY[name].expand(section))
        return jobs
