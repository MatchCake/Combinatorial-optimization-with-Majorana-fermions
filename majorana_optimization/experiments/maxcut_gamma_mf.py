import time
from typing import Any, Dict, List

import numpy as np

from .experiment import Experiment
from .job import Job


class MaxcutGammaMfExperiment(Experiment):
    """MaxCut at large sizes with gammaMF, ADAPT-Clifford and GW."""

    NAME = "maxcut_gamma_mf"

    CHECKPOINT_METHODS = ("GW", "gammaMF")
    ROUNDING_CHECKPOINT_KEY: str = "rounding_checkpoints"

    @classmethod
    def checkpoint_list(cls, section: Dict[str, Any]) -> List[int]:
        """The rounding draw counts this section asks its read-outs to record, ascending.

        :param section: the experiment's config section.
        :return: the checkpoints, ascending and de-duplicated.
        :rtype: List[int]
        :raises ValueError: if the entry is neither ``'default'`` nor a list of positive integers.
        """
        from ..maxcut.rounding_trace import RoundingTrace

        spec = section.get(cls.ROUNDING_CHECKPOINT_KEY)
        if spec is None:
            return []
        if isinstance(spec, str):
            if spec != "default":
                raise ValueError(f"{cls.ROUNDING_CHECKPOINT_KEY} takes a list or 'default', got {spec!r}")
            return RoundingTrace.default_checkpoints()
        if any(int(value) != value for value in spec):
            raise ValueError(f"{cls.ROUNDING_CHECKPOINT_KEY} entries must be whole numbers, got {spec!r}")
        points = [int(value) for value in spec]
        if any(point <= 0 for point in points):
            raise ValueError(f"{cls.ROUNDING_CHECKPOINT_KEY} entries must be positive, got {spec!r}")
        return sorted(set(points))

    @staticmethod
    def _attach_cut_at_budget(method_params: Dict[str, Any], solver: Any) -> None:
        """Fold a solver's recorded budget ladder into the row's ``method_params``, if it kept one.

        :param method_params: the row's solver-specific extras, modified in place.
        :param solver: the solver that just ran.
        """
        raw = getattr(solver, "cut_at_budget_", None)
        if not raw:
            return
        method_params["cut_at_budget"] = {str(key): float(value) for key, value in raw.items()}
        refined = getattr(solver, "cut_1opt_at_budget_", None)
        if refined:
            method_params["cut_1opt_at_budget"] = {str(key): float(value) for key, value in refined.items()}

    def expand(self, section: Dict[str, Any]) -> List[Job]:
        """One job per method x size x seed.

        :param section: the experiment's config section.
        :return: the job list.
        :rtype: List[Job]
        """
        jobs: List[Job] = []
        checkpoints = self.checkpoint_list(section)
        for method in section["methods"]:  # type: ignore[attr-defined]
            options = {key: value for key, value in method.items() if key not in ("name", "n_nodes")}
            if "max_sweeps" in options:
                if str(method["name"]) != self.SWEEP_LIMITED_METHOD:
                    raise ValueError(f"max_sweeps is a key of {self.SWEEP_LIMITED_METHOD!r} entries only")
                self._gw_sweep_limit(options)
            graph = options.get("graph")
            if graph is not None:
                options["graph"] = str(graph)
                options["graph_params"] = dict(options.get("graph_params") or {})
            for n_nodes in method.get("n_nodes", section["n_nodes"]):  # type: ignore[attr-defined]
                if graph is not None and not self.graph_is_valid(str(graph), int(n_nodes), options["graph_params"]):
                    continue
                for seed in self.seed_list(section["seeds"]):  # type: ignore[arg-type]
                    params: Dict[str, Any] = {
                        "kind": "reference",
                        "method": str(method["name"]),
                        "n_nodes": int(n_nodes),
                        "seed": int(seed),
                        **options,
                    }
                    if checkpoints and str(method["name"]) in self.CHECKPOINT_METHODS:
                        params["rounding_checkpoints"] = list(checkpoints)
                    jobs.append(Job(self.NAME, params))
        return jobs

    SWEEP_LIMITED_METHOD = "GW"

    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Solve one instance with one reference method.

        :param params: the job parameters.
        :return: ``{"solutions": [...]}`` -- the single solution dict of the method.
        :rtype: Dict[str, Any]
        """
        from ..maxcut import DenseMaxCutInstance

        if params.get("graph") is None:
            adjacency = DenseMaxCutInstance(int(params["n_nodes"]), int(params["seed"])).adjacency
        else:
            from ..graphs import GRAPH_REGISTRY

            instance = GRAPH_REGISTRY[str(params["graph"])](
                int(params["n_nodes"]), int(params["seed"]), **dict(params.get("graph_params") or {})
            )
            adjacency = instance.adjacency
        return {"solutions": [self._run_reference(adjacency, params)]}

    def _run_reference(self, adjacency: np.ndarray, params: Dict[str, Any]) -> Dict[str, Any]:
        """Solve one instance with the requested reference method.

        :param adjacency: the instance adjacency.
        :param params: the job parameters.
        :return: the solution as a dict.
        :rtype: Dict[str, Any]
        """
        from ..maxcut import AdaptClifford, GoemansWilliamsonMixing, RoundingBudget

        seed = int(params["seed"])
        method = str(params["method"])
        if method == "gammaMF":
            return self._run_gamma_mf(adjacency, params)
        if method == "GW":
            from ..torch_device import resolve_device

            n_roundings = params.get("n_roundings", 10_000_000)
            budget = RoundingBudget(n_roundings)
            device = resolve_device(None)
            solver = GoemansWilliamsonMixing(
                n_roundings=n_roundings,
                random_state=seed,
                rounding_checkpoints=params.get("rounding_checkpoints"),
                device=device,
                **self._gw_sweep_limit(params),
            )
            method_params: Dict[str, Any] = {
                "n_roundings": n_roundings,
                "budget_label": budget.label(),
                "max_sweeps": int(solver.max_sweeps),
                "device": "cpu" if device is None else str(device),
            }
        elif method == "ADAPT-Clifford":
            n_roundings = params.get("n_roundings", 1)
            budget = RoundingBudget(n_roundings)
            solver = AdaptClifford(random_state=seed, n_roundings=n_roundings)
            method_params = {"n_roundings": n_roundings, "budget_label": budget.label()}
        else:
            raise ValueError(f"unknown reference method {method!r}")
        solution = solver.solve(adjacency).as_dict()
        spent = getattr(solver, "n_roundings_spent_", None)
        if spent is not None:
            method_params["n_roundings_spent"] = int(spent)
            method_params["rounding_marginal"] = float(solver.rounding_marginal_)
        self._attach_cut_at_budget(method_params, solver)
        solution["method_params"] = method_params
        return solution

    def _run_gamma_mf(self, adjacency: np.ndarray, params: Dict[str, Any]) -> Dict[str, Any]:
        """Fit gammaMF on one instance.

        :param adjacency: the instance adjacency.
        :param params: the job parameters (``n_iterations``, ``n_restarts``, ``n_round_hyperplanes``, ``seed``).
        :return: the solution as a dict.
        :rtype: Dict[str, Any]
        """
        from ..maxcut import MaxCutSolution
        from ..models import GammaMeanField

        n_nodes = adjacency.shape[0]
        total_weight = 0.5 * float(adjacency.sum())
        start = time.perf_counter()
        n_round_hyperplanes = params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES)
        model = GammaMeanField(
            n_iterations=int(params.get("n_iterations", 1500)),
            n_restarts=int(params.get("n_restarts", 3)),
            n_round_hyperplanes=n_round_hyperplanes,
            rounding_checkpoints=params.get(self.ROUNDING_CHECKPOINT_KEY),
            random_state=int(params["seed"]),
        )
        model.fit(adjacency)
        cut = float(model.cut_size())
        cut_1opt = float(model.cut_size_1opt())
        solution = MaxCutSolution(
            method="gammaMF",
            n_nodes=n_nodes,
            seed=int(params["seed"]),
            energy_per_node=float(model.energy()) / n_nodes,
            eps_per_node=(total_weight - 2.0 * cut) / n_nodes,
            cut_size=cut,
            wall_time=time.perf_counter() - start,
            eps_per_node_1opt=(total_weight - 2.0 * cut_1opt) / n_nodes,
            cut_size_1opt=cut_1opt,
            n_1opt_flips=int(model.n_1opt_flips_),
        ).as_dict()
        from ..maxcut import RoundingBudget

        solution["method_params"] = {
            "n_iterations": int(params.get("n_iterations", 1500)),
            "n_restarts": int(params.get("n_restarts", 3)),
            "n_round_hyperplanes": n_round_hyperplanes,
            "budget_label": RoundingBudget(n_round_hyperplanes).label(),
            "n_roundings_spent": int(model.n_roundings_spent_),
            "rounding_marginal": float(model.rounding_marginal_),
            "loss_history": {
                str(restart): [float(value) for value in curve]
                for restart, curve in sorted(model.loss_history_.items())
            },
        }
        self._attach_cut_at_budget(solution["method_params"], model)
        return solution
