import time
from fractions import Fraction
from typing import Any, Dict, List, Tuple

import numpy as np

from .experiment import Experiment
from .job import Job


class GammaMfFillingSweepExperiment(Experiment):
    """gammaMF as a function of the number of fermions ``k`` and of the size ``N``."""

    NAME = "gamma_mf_filling_sweep"
    METHOD = "gammaMF"
    DEFAULT_FILLING_RATIO_POINTS: int = 50
    DEFAULT_MAX_FILLING_RATIO: str = "0.5"
    DEFAULT_N_ITERATIONS: int = 5000
    DEFAULT_N_RESTARTS: int = 3
    DEFAULT_N_ROUND_HYPERPLANES: int = 10_000_000
    ROUNDING_CHECKPOINT_KEY: str = "rounding_checkpoints"

    @staticmethod
    def filling_grid(n_nodes: int, points: int, max_ratio: object) -> List[Tuple[Fraction, int]]:
        """The nominal filling ratios of the grid and the filling each one maps to at ``n_nodes``.

        :param n_nodes: the number of modes ``N``.
        :param points: how many ratios the grid has.
        :param max_ratio: the largest ratio, in ``(0, 1/2]``.
        :return: one ``(ratio, k)`` pair per grid point, in increasing ratio; ``k = 0`` where ``r N < 1/2``, and ``k``
            never past ``N // 2``.
        :rtype: List[Tuple[fractions.Fraction, int]]
        :raises ValueError: if ``points`` is not positive or ``max_ratio`` is outside ``(0, 1/2]``.
        """
        top = Fraction(str(max_ratio))
        if int(points) <= 0:
            raise ValueError(f"filling_ratio_points must be positive, got {points!r}")
        if not Fraction(0) < top <= Fraction(1, 2):
            raise ValueError(
                f"max_filling_ratio must be in (0, 1/2] (k and N - k are the same state), got {max_ratio!r}"
            )
        grid = []
        for index in range(1, int(points) + 1):
            ratio = top * index / int(points)
            grid.append((ratio, min(int(ratio * int(n_nodes) + Fraction(1, 2)), int(n_nodes) // 2)))
        return grid

    @classmethod
    def fillings(cls, n_nodes: int, points: int, max_ratio: object) -> List[int]:
        """The distinct non-zero fillings of :meth:`filling_grid`, ascending: what one job fits.

        :param n_nodes: the number of modes ``N``.
        :param points: how many ratios the grid has.
        :param max_ratio: the largest ratio, in ``(0, 1/2]``.
        :return: the fillings ``k``, each in ``[1, N // 2]``.
        :rtype: List[int]
        """
        return sorted({filling for _, filling in cls.filling_grid(n_nodes, points, max_ratio) if filling > 0})

    def expand(self, section: Dict[str, Any]) -> List[Job]:
        """One job per graph x size x seed, carrying the fillings of that size.

        :param section: the experiment's config section.
        :return: the jobs.
        :rtype: List[Job]
        """
        points = int(section.get("filling_ratio_points", self.DEFAULT_FILLING_RATIO_POINTS))
        max_ratio = str(section.get("max_filling_ratio", self.DEFAULT_MAX_FILLING_RATIO))
        n_round_hyperplanes = int(section.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES))
        checkpoints = self.rounding_checkpoint_list(section, self.ROUNDING_CHECKPOINT_KEY)
        if section.get(self.ROUNDING_CHECKPOINT_KEY) == "default":
            checkpoints = [point for point in checkpoints if point <= n_round_hyperplanes]
        if checkpoints and max(checkpoints) > n_round_hyperplanes:
            raise ValueError(
                f"{self.ROUNDING_CHECKPOINT_KEY} reaches {max(checkpoints)} past the {n_round_hyperplanes}-hyperplane "
                f"budget"
            )
        jobs: List[Job] = []
        for graph_name, graph_params in self.graph_list(section["graphs"]):
            for n_nodes in section["n_nodes"]:
                if not self.graph_is_valid(graph_name, int(n_nodes), graph_params):
                    continue
                fillings = self.fillings(int(n_nodes), points, max_ratio)
                for seed in self.seed_list(section["seeds"]):
                    params: Dict[str, Any] = {
                        "method": self.METHOD,
                        "graph": graph_name,
                        "graph_params": dict(graph_params),
                        "n_nodes": int(n_nodes),
                        "seed": int(seed),
                        "fillings": list(fillings),
                        "n_iterations": int(section.get("n_iterations", self.DEFAULT_N_ITERATIONS)),
                        "n_restarts": int(section.get("n_restarts", self.DEFAULT_N_RESTARTS)),
                        "n_round_hyperplanes": n_round_hyperplanes,
                    }
                    if checkpoints:
                        params[self.ROUNDING_CHECKPOINT_KEY] = list(checkpoints)
                    jobs.append(Job(self.NAME, params))
        return jobs

    @Experiment.float64_job
    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Fit gammaMF at every filling of the job and read each fit out.

        :param params: the job parameters.
        :return: ``{"rows": [...]}``, one row per filling, in the order the job lists them.
        :rtype: Dict[str, Any]
        """
        from ..graphs import GRAPH_REGISTRY

        graph_name = str(params["graph"])
        graph_params = dict(params.get("graph_params") or {})
        n_nodes, seed = int(params["n_nodes"]), int(params["seed"])
        adjacency = GRAPH_REGISTRY[graph_name](n_nodes, seed, **graph_params).adjacency
        rows: List[Dict[str, Any]] = []
        for filling in [int(value) for value in params["fillings"]]:
            if not 1 <= filling <= n_nodes - 1:
                raise ValueError(f"filling {filling} is outside [1, {n_nodes - 1}] at N = {n_nodes}")
            self.log(f"fitting {graph_name} N={n_nodes} seed={seed} at filling k={filling}")
            rows.append(self._run_filling(adjacency, params, filling))
        return {"rows": rows}

    def _run_filling(self, adjacency: np.ndarray, params: Dict[str, Any], filling: int) -> Dict[str, Any]:
        """Fit gammaMF at one filling and read its cut out, raw and after 1-opt.

        :param adjacency: the instance adjacency.
        :param params: the job parameters.
        :param filling: the number of occupied orbitals ``k``.
        :return: the row: the instance, the filling, both read-out regimes and their budget ladders.
        :rtype: Dict[str, Any]
        """
        from ..maxcut import RoundingBudget
        from ..models import GammaMeanField

        n_nodes = int(adjacency.shape[0])
        total_weight = 0.5 * float(adjacency.sum())
        n_round_hyperplanes = int(params["n_round_hyperplanes"])
        start = time.perf_counter()
        model = GammaMeanField(
            n_iterations=int(params["n_iterations"]),
            n_restarts=int(params["n_restarts"]),
            n_round_hyperplanes=n_round_hyperplanes,
            rounding_checkpoints=params.get(self.ROUNDING_CHECKPOINT_KEY),
            random_state=int(params["seed"]),
        )
        model.fit(adjacency, filling=filling)
        cut = float(model.cut_size())
        cut_1opt = float(model.cut_size_1opt())
        method_params: Dict[str, Any] = {
            "n_iterations": int(params["n_iterations"]),
            "n_restarts": int(params["n_restarts"]),
            "n_round_hyperplanes": n_round_hyperplanes,
            "budget_label": RoundingBudget(n_round_hyperplanes).label(),
            "n_roundings_spent": int(model.n_roundings_spent_),
            "rounding_marginal": float(model.rounding_marginal_),
            "steps_by_restart": {str(restart): len(curve) for restart, curve in sorted(model.loss_history_.items())},
            "energy_by_restart": {
                str(restart): float(min(curve)) for restart, curve in sorted(model.loss_history_.items()) if curve
            },
        }
        self.attach_cut_at_budget(method_params, model)
        return {
            "method": self.METHOD,
            "graph": str(params["graph"]),
            "graph_params": dict(params.get("graph_params") or {}),
            "n_nodes": n_nodes,
            "seed": int(params["seed"]),
            "filling": int(filling),
            "filling_ratio": int(filling) / n_nodes,
            "total_weight": total_weight,
            "energy_per_node": float(model.energy()) / n_nodes,
            "eps_per_node": (total_weight - 2.0 * cut) / n_nodes,
            "cut_size": cut,
            "eps_per_node_1opt": (total_weight - 2.0 * cut_1opt) / n_nodes,
            "cut_size_1opt": cut_1opt,
            "n_1opt_flips": int(model.n_1opt_flips_),
            "wall_time": time.perf_counter() - start,
            "method_params": method_params,
        }
