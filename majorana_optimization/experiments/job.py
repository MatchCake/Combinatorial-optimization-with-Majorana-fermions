import hashlib
import json
from typing import Any, Dict


class Job:
    """One job of an experiment.

    :param experiment: the experiment name (a key of the experiment registry).
    :param params: the JSON-serializable parameters consumed by the experiment's ``run``.
    """

    HASH_LENGTH: int = 12

    def __init__(self, experiment: str, params: Dict[str, Any]) -> None:
        self._experiment = experiment
        self._params = dict(params)

    @property
    def experiment(self) -> str:
        """:return: the experiment name. :rtype: str"""
        return self._experiment

    @property
    def params(self) -> Dict[str, Any]:
        """:return: a copy of the job parameters. :rtype: Dict[str, Any]"""
        return dict(self._params)

    @property
    def hash(self) -> str:
        """:return: the deterministic job identifier. :rtype: str"""
        canonical = json.dumps({"experiment": self._experiment, "params": self._params}, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[: self.HASH_LENGTH]
