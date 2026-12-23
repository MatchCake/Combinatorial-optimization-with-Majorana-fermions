from typing import Any, Dict, List

from .experiment import Experiment
from .job import Job


class MaxcutGammaQaoaExperiment(Experiment):
    """MaxCut with QAOA, both variants of gammaQAOA, gammaMF and GW, at sizes past the reach of QAOA."""

    NAME = "maxcut_gamma_qaoa"
    METHODS = ("QAOA", "gammaQAOA-truncation", "gammaQAOA-fSWAP", "gammaMF", "GW")
    MAX_EXACT_NODES: int = 24
    DEFAULT_GW_ROUNDINGS: int = 10_000_000
    ROUNDING_PARAM_BY_METHOD: Dict[str, str] = {
        "QAOA": "n_round_hyperplanes",
        "gammaQAOA-truncation": "n_round_hyperplanes",
        "gammaQAOA-fSWAP": "n_round_hyperplanes",
        "gammaMF": "n_round_hyperplanes",
        "GW": "n_roundings",
    }

    ROUNDING_CHECKPOINT_KEY: str = "rounding_checkpoints"

    DEFAULT_MEANFIELD_ITERATIONS: int = 5000

    MAX_QAOA_NODES: int = 20

    def expand(self, section: Dict[str, Any]) -> List[Job]:
        """One job per method x graph x ``n_nodes`` x seed at the section's fixed ``chi_threshold``.

        :param section: the experiment's config section.
        :return: the job list.
        :rtype: List[Job]
        """
        jobs: List[Job] = []
        chi_threshold = int(section.get("chi_threshold", 4096))
        if "n_round_hyperplanes" in section:
            raise ValueError(
                f"{self.NAME} states its rounding budget once, as the section key 'n_roundings'; "
                "'n_round_hyperplanes' is the per-model spelling and is not read here"
            )
        n_roundings = int(section.get("n_roundings", self.DEFAULT_GW_ROUNDINGS))
        rounding_points = self.rounding_checkpoint_list(section, self.ROUNDING_CHECKPOINT_KEY)
        graphs = self.graph_list(section["graphs"])
        for method in section["methods"]:
            name = str(method["name"])
            if name not in self.METHODS:
                raise ValueError(f"unknown {self.NAME} method {name!r}")
            if "n_roundings" in method or "n_round_hyperplanes" in method:
                raise ValueError(
                    f"{self.NAME} method {name!r} carries its own rounding budget; every method here reads "
                    "the section's single 'n_roundings' so the spread between the methods is a "
                    "comparison of the methods and not of their read-out budgets"
                )
            if "max_sweeps" in method and name != "GW":
                raise ValueError(
                    f"max_sweeps is a key of the GW entry only; {self.NAME} method {name!r} would ignore it"
                )
            for graph_name, graph_params in graphs:
                for n_nodes in section["n_nodes"]:
                    if not self.graph_is_valid(graph_name, int(n_nodes), graph_params):
                        continue
                    if name == "QAOA" and int(n_nodes) > self.MAX_QAOA_NODES:
                        continue
                    if "max_nodes" in method and int(n_nodes) > int(method["max_nodes"]):
                        continue
                    for seed in self.seed_list(section["seeds"]):
                        params: Dict[str, Any] = {
                            "method": name,
                            "graph": graph_name,
                            "graph_params": dict(graph_params),
                            "n_nodes": int(n_nodes),
                            "seed": int(seed),
                        }
                        if name == "gammaMF":
                            params["n_iterations"] = int(
                                method.get(
                                    "n_iterations", section.get("n_iterations", self.DEFAULT_MEANFIELD_ITERATIONS)
                                )
                            )
                            params["n_restarts"] = int(method.get("n_restarts", 3))
                        elif name == "GW":
                            params.update(self._gw_sweep_limit(method))
                        else:
                            params.update(
                                {
                                    "n_layers": int(section["n_layers"]),
                                    "n_iterations": int(section["n_iterations"]),
                                    "learning_rate": float(section.get("learning_rate", 0.05)),
                                    "optimizer": str(section.get("optimizer", "Adam")),
                                    "readout": str(section.get("readout", "rounding")),
                                }
                            )
                            if name != "QAOA":
                                params["chi_threshold"] = int(method.get("chi_threshold", chi_threshold))
                                if method.get("transfer_to_qaoa"):
                                    params["transfer_to_qaoa"] = True
                        params[self.ROUNDING_PARAM_BY_METHOD[name]] = n_roundings
                        if rounding_points:
                            params[self.ROUNDING_CHECKPOINT_KEY] = list(rounding_points)
                        jobs.append(Job(self.NAME, params))
        return jobs

    def _with_ladder(self, method_params: Dict[str, Any], source: Any) -> Dict[str, Any]:
        """Return ``method_params`` with the read-out's budget ladder folded in.

        :param method_params: the row's extras slot.
        :param source: whatever ran the read-out -- a model for QAOA, gammaQAOA or gammaMF; the solver for GW.
        :return: the same dict, with the ladder added when one was recorded.
        :rtype: Dict[str, Any]
        """
        self.attach_cut_at_budget(method_params, source)
        return method_params

    @Experiment.float64_job
    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run one method on one graph instance and record the full uniform-schema row.

        :param params: the job parameters.
        :return: ``{"rows": [...]}`` -- the single method row (see :class:`ResultRow`).
        :rtype: Dict[str, Any]
        """
        import time

        import torch

        from ..graphs import GRAPH_REGISTRY
        from ..qaoa_models import ExactMaxCut
        from .result_row import ResultRow

        start = time.perf_counter()
        method = str(params["method"])
        graph_name = str(params["graph"])
        config_graph_params = dict(params.get("graph_params", {}))
        n_nodes, seed = int(params["n_nodes"]), int(params["seed"])
        instance = GRAPH_REGISTRY[graph_name](n_nodes, seed, **config_graph_params)
        adjacency = instance.adjacency
        total_weight = 0.5 * float(adjacency.sum())
        max_cut = float(ExactMaxCut(adjacency).max_cut) if n_nodes <= self.MAX_EXACT_NODES else None
        problem: Dict[str, Any] = dict(
            graph=graph_name,
            graph_params=dict(config_graph_params),
            n_nodes=n_nodes,
            seed=seed,
            edge_list=self.edge_list(adjacency),
            total_weight=total_weight,
            max_cut=max_cut,
        )

        if method == "gammaMF":
            return self._run_gamma_mf(adjacency, params, problem, start)
        if method == "GW":
            return self._run_gw(adjacency, params, problem, start)
        if method == "QAOA":
            return self._run_qaoa(adjacency, params, problem, start)

        from ..torch_device import resolve_device

        self.log(
            f"fitting {method} on {graph_name} N={n_nodes} seed={seed} chi<={params['chi_threshold']} "
            f"device={resolve_device(None) or 'cpu'}"
        )
        model = self.fit_with_restarts(
            lambda attempt: self._build_model(method, params, attempt=attempt),
            adjacency,
        )
        with torch.no_grad():
            energy = float(model())
        self.log(f"fit done (energy={energy:.6f}, chi_recorded={model.chi_recorded_}); sampling")
        if params.get(self.ROUNDING_CHECKPOINT_KEY):
            model.rounding_checkpoints = list(params[self.ROUNDING_CHECKPOINT_KEY])
        cut = self.sample_max_cut(model)
        row = ResultRow(
            **problem,
            method=method,
            n_layers=int(params["n_layers"]),
            n_iterations=int(params["n_iterations"]),
            chi_threshold=int(params["chi_threshold"]),
            optimizer=str(params.get("optimizer", "Adam")),
            learning_rate=float(params.get("learning_rate", 0.05)),
            readout=str(params.get("readout", "rounding")),
            n_shots=self.DEFAULT_N_SHOTS,
            n_round_hyperplanes=int(params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES)),
            angle_jitter=float(getattr(model, "angle_jitter", 0.0)),
            gamma=[float(value) for value in model.gamma_.detach().flatten()],
            beta=[float(value) for value in model.beta_.detach().flatten()],
            energy=energy,
            cut_rounding=cut,
            one_opt=True,
            method_params=self._with_ladder(
                dict(self.last_regimes(), **self.fit_telemetry(model, params.get("n_iterations"))), model
            ),
            chi_recorded=int(model.chi_recorded_),
            n_pruned=int(model.n_pruned_),
            n_nonfinite_grad=int(getattr(model, "n_nonfinite_grad_", 0)),
            switched=bool(model.switched_) if method == "gammaQAOA-fSWAP" else None,
            rounded_partition=self.rounded_partition_of(model),
            wall_time=time.perf_counter() - start,
        )
        rows = [row.to_dict()]
        if params.get("transfer_to_qaoa") and int(params["n_nodes"]) <= self.MAX_QAOA_NODES:
            rows.append(self._run_qaoa_at_gamma_qaoa_angles(adjacency, params, problem, model, method))
        return {"rows": rows}

    def _run_qaoa_at_gamma_qaoa_angles(
        self, adjacency: Any, params: Dict[str, Any], problem: Dict[str, Any], gamma_qaoa: Any, method: str
    ) -> Dict[str, Any]:
        """Evaluate statevector QAOA at the angles the gammaQAOA fit of this job landed on, and emit its row.

        :param adjacency: the instance adjacency.
        :param params: the job parameters.
        :param problem: the shared problem fields of the uniform row.
        :param gamma_qaoa: the fitted gammaQAOA model.
        :param method: the gammaQAOA method name (``"gammaQAOA-truncation"`` or ``"gammaQAOA-fSWAP"``).
        :return: the row, as a dict.
        :rtype: Dict[str, Any]
        """
        import time

        import torch

        from ..qaoa_models import QAOA
        from .result_row import ResultRow

        start = time.perf_counter()
        readout = str(params.get("readout", "rounding"))
        n_round_hyperplanes = int(params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES))
        qaoa = QAOA(
            n_layers=int(params["n_layers"]),
            n_iterations=1,
            n_shots=self.DEFAULT_N_SHOTS,
            n_round_hyperplanes=n_round_hyperplanes,
            readout=readout,
            random_state=int(params["seed"]),
        )
        qaoa._set_parameters(torch.as_tensor(adjacency, dtype=torch.float64))
        with torch.no_grad():
            qaoa.gamma_.copy_(2.0 * gamma_qaoa.gamma_.detach().to(qaoa.gamma_.dtype).reshape(qaoa.gamma_.shape).cpu())
            qaoa.beta_.copy_(gamma_qaoa.beta_.detach().to(qaoa.beta_.dtype).reshape(qaoa.beta_.shape).cpu())
            energy = float(qaoa())
        if params.get(self.ROUNDING_CHECKPOINT_KEY):
            qaoa.rounding_checkpoints = list(params[self.ROUNDING_CHECKPOINT_KEY])
        cut = self.sample_max_cut(qaoa)
        row = ResultRow(
            **problem,
            method=f"QAOA@{method}",
            n_layers=int(params["n_layers"]),
            n_iterations=int(params["n_iterations"]),
            chi_threshold=int(params["chi_threshold"]),
            optimizer=str(params.get("optimizer", "Adam")),
            learning_rate=float(params.get("learning_rate", 0.05)),
            readout=readout,
            n_shots=self.DEFAULT_N_SHOTS,
            n_round_hyperplanes=n_round_hyperplanes,
            gamma=[float(value) for value in qaoa.gamma_.detach().flatten()],
            beta=[float(value) for value in qaoa.beta_.detach().flatten()],
            energy=energy,
            cut_rounding=cut if readout == "rounding" else None,
            cut_sampling=cut if readout == "sampling" else None,
            one_opt=(readout == "rounding"),
            method_params=self._with_ladder(
                dict(self.last_regimes(), gamma_convention="gamma of QAOA = 2 x gamma of gammaQAOA"), qaoa
            ),
            rounded_partition=self.rounded_partition_of(qaoa),
            wall_time=time.perf_counter() - start,
        )
        return row.to_dict()

    def _run_gamma_mf(
        self, adjacency: Any, params: Dict[str, Any], problem: Dict[str, Any], start: float
    ) -> Dict[str, Any]:
        """Fit the mean field on one instance and emit its row in the uniform schema.

        :param adjacency: the instance adjacency.
        :param params: the job parameters.
        :param problem: the shared problem fields (graph, sizes, weights) of the uniform row.
        :param start: the ``time.perf_counter`` reading at the top of :meth:`run` (for ``wall_time``).
        :return: ``{"rows": [...]}``.
        :rtype: Dict[str, Any]
        """
        import time

        from ..models import GammaMeanField
        from .result_row import ResultRow

        n_nodes, seed = int(params["n_nodes"]), int(params["seed"])

        n_round_hyperplanes = params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES)
        self.log(f"fitting gammaMF on {params['graph']} N={n_nodes} seed={seed}")
        model = GammaMeanField(
            n_iterations=int(params["n_iterations"]),
            n_restarts=int(params["n_restarts"]),
            n_round_hyperplanes=n_round_hyperplanes,
            random_state=seed,
        )
        if params.get(self.ROUNDING_CHECKPOINT_KEY):
            model.rounding_checkpoints = list(params[self.ROUNDING_CHECKPOINT_KEY])
        model.fit(adjacency)
        cut = float(model.cut_size_1opt())
        row = ResultRow(
            **problem,
            method="gammaMF",
            n_iterations=int(params["n_iterations"]),
            n_round_hyperplanes=int(model.n_roundings_spent_),
            method_params=self._with_ladder(
                {
                    **self.fit_telemetry(model, params.get("n_iterations")),
                    "n_restarts": int(params["n_restarts"]),
                    "n_round_hyperplanes": n_round_hyperplanes,
                    "n_roundings_spent": int(model.n_roundings_spent_),
                    "cut_raw": float(model.cut_size()),
                    "n_1opt_flips": int(model.n_1opt_flips_),
                },
                model,
            ),
            energy=float(model.energy()),
            cut_rounding=cut,
            one_opt=True,
            chi_recorded=int(model.effective_rank()),
            n_nonfinite_grad=0,
            wall_time=time.perf_counter() - start,
        )
        return {"rows": [row.to_dict()]}

    def _run_gw(self, adjacency: Any, params: Dict[str, Any], problem: Dict[str, Any], start: float) -> Dict[str, Any]:
        """Solve one instance with Goemans-Williamson and emit its row in the uniform schema.

        :param adjacency: the instance adjacency.
        :param params: the job parameters.
        :param problem: the shared problem fields (graph, sizes, weights) of the uniform row.
        :param start: the ``time.perf_counter`` reading at the top of :meth:`run` (for ``wall_time``).
        :return: ``{"rows": [...]}``.
        :rtype: Dict[str, Any]
        """
        import time

        from ..maxcut import GoemansWilliamsonMixing
        from .result_row import ResultRow

        n_nodes, seed = int(params["n_nodes"]), int(params["seed"])
        n_roundings = int(params["n_roundings"])
        self.log(f"solving GW on {params['graph']} N={n_nodes} seed={seed} n_roundings={n_roundings}")
        solver = GoemansWilliamsonMixing(
            n_roundings=n_roundings,
            random_state=seed,
            rounding_checkpoints=params.get(self.ROUNDING_CHECKPOINT_KEY),
            **self._gw_sweep_limit(params),
        )
        solution = solver.solve(adjacency)
        row = ResultRow(
            **problem,
            method="GW",
            method_params=self._with_ladder(
                {
                    "n_roundings": n_roundings,
                    "max_sweeps": int(solver.max_sweeps),
                    "cut_raw": float(solution.cut_size),
                    "n_1opt_flips": int(solution.n_1opt_flips),
                    "diagnostics": solution.diagnostics,
                },
                solver,
            ),
            n_round_hyperplanes=n_roundings,
            energy=float(solution.eps_per_node_1opt) * n_nodes,
            cut_rounding=float(solution.cut_size_1opt),
            one_opt=True,
            n_nonfinite_grad=0,
            wall_time=time.perf_counter() - start,
        )
        return {"rows": [row.to_dict()]}

    def _build_model(self, method: str, params: Dict[str, Any], attempt: int = 0) -> Any:
        """Instantiate the requested gammaQAOA model (truncation or fSWAP variant) with the job's settings.

        :param method: ``"gammaQAOA-truncation"`` or ``"gammaQAOA-fSWAP"``.
        :param params: the job parameters.
        :param attempt: restart index; nonzero attempts jitter the ramp init from a shifted seed.
        :return: the unfitted model.
        :rtype: Any
        """
        from ..models import GammaQaoa, GammaQaoaFswap
        from ..torch_device import resolve_device

        model_class = GammaQaoa if method == "gammaQAOA-truncation" else GammaQaoaFswap
        model = model_class(
            chi_threshold=int(params["chi_threshold"]),
            n_layers=int(params["n_layers"]),
            n_iterations=int(params["n_iterations"]),
            learning_rate=float(params.get("learning_rate", 0.05)),
            optimizer=str(params.get("optimizer", "Adam")),
            angle_jitter=0.05 * attempt,
            n_shots=self.DEFAULT_N_SHOTS,
            n_round_hyperplanes=int(params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES)),
            readout=str(params.get("readout", "rounding")),
            random_state=int(params["seed"]) + 1009 * attempt,
        )
        device = resolve_device(None)
        return model if device is None else model.to(device)

    def _run_qaoa(
        self, adjacency: Any, params: Dict[str, Any], problem: Dict[str, Any], start: float
    ) -> Dict[str, Any]:
        """Fit the dense-statevector QAOA baseline on one instance and emit its row in the uniform schema.

        :param adjacency: the instance adjacency.
        :param params: the job parameters.
        :param problem: the shared problem fields (graph, sizes, weights) of the uniform row.
        :param start: the ``time.perf_counter`` reading at the top of :meth:`run` (for ``wall_time``).
        :return: ``{"rows": [...]}``.
        :rtype: Dict[str, Any]
        """
        import time

        import torch

        from ..qaoa_models import QAOA
        from .result_row import ResultRow

        n_nodes, seed = int(params["n_nodes"]), int(params["seed"])
        readout = str(params.get("readout", "rounding"))
        n_round_hyperplanes = int(params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES))
        self.log(f"fitting QAOA on {params['graph']} N={n_nodes} seed={seed} p={params['n_layers']}")
        model = self.fit_with_restarts(
            lambda attempt: QAOA(
                n_layers=int(params["n_layers"]),
                n_iterations=int(params["n_iterations"]),
                learning_rate=float(params.get("learning_rate", 0.05)),
                optimizer=str(params.get("optimizer", "Adam")),
                n_shots=self.DEFAULT_N_SHOTS,
                n_round_hyperplanes=n_round_hyperplanes,
                readout=readout,
                random_state=seed + 1009 * attempt,
                angle_jitter=0.05 * attempt,
            ),
            adjacency,
        )
        with torch.no_grad():
            energy = float(model())
        if params.get(self.ROUNDING_CHECKPOINT_KEY):
            model.rounding_checkpoints = list(params[self.ROUNDING_CHECKPOINT_KEY])
        cut = self.sample_max_cut(model)
        row = ResultRow(
            **problem,
            method="QAOA",
            n_layers=int(params["n_layers"]),
            n_iterations=int(params["n_iterations"]),
            optimizer=str(params.get("optimizer", "Adam")),
            learning_rate=float(params.get("learning_rate", 0.05)),
            readout=readout,
            n_shots=self.DEFAULT_N_SHOTS,
            n_round_hyperplanes=n_round_hyperplanes,
            angle_jitter=float(getattr(model, "angle_jitter", 0.0)),
            gamma=[float(value) for value in model.gamma_.detach().flatten()],
            beta=[float(value) for value in model.beta_.detach().flatten()],
            energy=energy,
            cut_rounding=cut if readout == "rounding" else None,
            cut_sampling=cut if readout == "sampling" else None,
            one_opt=(readout == "rounding"),
            method_params=self._with_ladder(
                dict(self.last_regimes(), **self.fit_telemetry(model, params.get("n_iterations"))), model
            ),
            n_nonfinite_grad=int(getattr(model, "n_nonfinite_grad_", 0)),
            rounded_partition=self.rounded_partition_of(model),
            wall_time=time.perf_counter() - start,
        )
        return {"rows": [row.to_dict()]}
