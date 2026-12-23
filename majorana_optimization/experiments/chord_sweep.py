import json
import math
from typing import Any, Dict, List, Sequence, Union

from .experiment import Experiment
from .job import Job
from .qaoa_transfer import QaoaTransferExperiment


class ChordSweepExperiment(QaoaTransferExperiment):
    """gammaQAOA against QAOA on cycles with a controlled number of chords."""

    NAME = "chord_sweep"
    GRAPH_NAME = "chordal_cycle"
    DEFAULT_PRUNE_TOL = 0.0
    REOPTIMIZE_METHODS = ("gammaQAOA-truncation", "gammaQAOA-fSWAP")
    REOPTIMIZE_PARAM = "reoptimized_method"
    TRANSFER_METHODS = ("gammaQAOA-fSWAP",)
    TRANSFER_PARAM = "transferred_method"
    TRANSFER_SOURCE_PARAM = "transfer_source"
    TRANSFER_SOURCE_READOUT = "rounding"
    TRANSFER_SOURCE_METHOD = f"QAOA ({TRANSFER_SOURCE_READOUT})"

    @staticmethod
    def layer_list(spec: Union[int, Sequence[int]]) -> List[int]:
        """Normalize the ``n_layers`` entry of a config section into an explicit list of depths.

        :param spec: either a single depth or an explicit list (or tuple) of depths.
        :return: the depths to sweep, in config order.
        :rtype: List[int]
        """
        if isinstance(spec, (list, tuple)):
            return [int(value) for value in spec]
        return [int(spec)]

    @staticmethod
    def chi_threshold_list(spec: Union[int, Sequence[int]]) -> List[int]:
        """Normalize the rank-budget entry of a config section into an explicit list of budgets.

        :param spec: either a single rank budget or an explicit list (or tuple) of budgets.
        :return: the budgets to sweep, in config order.
        :rtype: List[int]
        :raises ValueError: if the list is empty.
        """
        if isinstance(spec, (list, tuple)):
            if not spec:
                raise ValueError("the rank budget is an empty list; it must name at least one chi_threshold")
            return [int(value) for value in spec]
        return [int(spec)]

    @staticmethod
    def transfer_budget_list(section: Dict[str, Any], budgets: Sequence[int]) -> List[int]:
        """The rank budgets at which this section's transferred jobs run.

        :param section: the experiment's config section.
        :param budgets: every budget the section sweeps (:meth:`chi_threshold_list`).
        :return: the budgets to run the jobs at, in config order.
        :rtype: List[int]
        :raises ValueError: if a listed budget is not swept by the section.
        """
        if "transfer_chi_thresholds" not in section:
            return [int(budget) for budget in budgets]
        requested = [int(budget) for budget in section["transfer_chi_thresholds"]]
        unknown = sorted(set(requested) - {int(budget) for budget in budgets})
        if unknown:
            raise ValueError(
                f"transfer_chi_thresholds names {unknown}, which the section does not sweep "
                f"({sorted(int(budget) for budget in budgets)}); a transferred job needs the transfer job of "
                f"its own budget to read QAOA's angles from"
            )
        return requested

    @classmethod
    def reoptimize_method_list(cls, section: Dict[str, Any]) -> List[str]:
        """The models this section asks each instance to optimize on its own.

        :param section: the experiment's config section.
        :return: the requested method names, in config order, without duplicates.
        :rtype: List[str]
        :raises ValueError: if the section names a method this experiment cannot optimize, or names one twice -- a repeated
            name would expand to two jobs with one hash, i.e. an instance silently missing a job.
        """
        names = [str(name) for name in section.get("reoptimized_methods", ())]
        for name in names:
            if name not in cls.REOPTIMIZE_METHODS:
                raise ValueError(f"unknown reoptimized method {name!r}; expected one of {cls.REOPTIMIZE_METHODS}")
        if len(set(names)) != len(names):
            raise ValueError(f"reoptimized_methods names a method twice: {names}")
        return names

    @classmethod
    def transfer_method_list(cls, section: Dict[str, Any]) -> List[str]:
        """The models this section asks each instance to evaluate at QAOA's angles, beside the gammaQAOA-truncation transfer.

        :param section: the experiment's config section.
        :return: the requested method names, in config order, without duplicates.
        :rtype: List[str]
        :raises ValueError: if the section names a method this experiment cannot transfer to, or names one twice.
        """
        names = [str(name) for name in section.get("transfer_methods", ())]
        for name in names:
            if name not in cls.TRANSFER_METHODS:
                raise ValueError(f"unknown transfer method {name!r}; expected one of {cls.TRANSFER_METHODS}")
        if len(set(names)) != len(names):
            raise ValueError(f"transfer_methods names a method twice: {names}")
        return names

    def expand(self, section: Dict[str, Any]) -> List[Job]:
        """One QAOA job per size x chord count x depth x rank budget x seed, plus its transferred and re-optimized jobs.

        :param section: the experiment's config section.
        :return: the job list.
        :rtype: List[Job]
        """
        if "chi_threshold" in section and "chi_thresholds" in section:
            raise ValueError(
                "section names both 'chi_threshold' and 'chi_thresholds'; they are the same axis (either "
                "spelling takes a scalar or a list), so keep exactly one"
            )
        jobs: List[Job] = []
        chi_thresholds = self.chi_threshold_list(
            section.get("chi_thresholds", section.get("chi_threshold", 4096))
        )
        prune_tol = float(section.get("prune_tol", self.DEFAULT_PRUNE_TOL))
        n_round_hyperplanes = int(section.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES))
        qaoa_readouts = [str(readout) for readout in section.get("qaoa_readouts", self.QAOA_READOUTS)]
        for readout in qaoa_readouts:
            if readout not in self.QAOA_READOUTS:
                raise ValueError(f"unknown qaoa readout {readout!r}; expected one of {self.QAOA_READOUTS}")
        reoptimized_methods = self.reoptimize_method_list(section)
        transfer_methods = self.transfer_method_list(section)
        transfer_budgets = set(self.transfer_budget_list(section, chi_thresholds))
        reoptimized_spec = section.get("reoptimized_chi_thresholds", chi_thresholds)
        if not isinstance(reoptimized_spec, (list, tuple)):
            raise ValueError(f"reoptimized_chi_thresholds must be a list of rank budgets, got {reoptimized_spec!r}")
        reoptimized_budgets = {int(chi) for chi in reoptimized_spec}
        unknown = sorted(reoptimized_budgets - {int(chi) for chi in chi_thresholds})
        if unknown:
            raise ValueError(f"reoptimized_chi_thresholds names {unknown}, which the section does not sweep")
        if transfer_methods and self.TRANSFER_SOURCE_READOUT not in qaoa_readouts:
            raise ValueError(
                f"transfer_methods needs the {self.TRANSFER_SOURCE_READOUT!r} QAOA read-out, whose row carries "
                f"the angles each job reads, and qaoa_readouts is {qaoa_readouts}"
            )
        for n_nodes in section["n_nodes"]:
            chord_counts = [
                int(n_chords)
                for n_chords in section["n_chords"]
                if self.graph_is_valid(self.GRAPH_NAME, int(n_nodes), {"n_chords": int(n_chords)})
            ]
            if not chord_counts:
                continue
            depths = self.layer_list(section["n_layers"])
            budgets = [int(chi) for chi in chi_thresholds]
            if not depths or not budgets:
                continue
            seeds = self.seed_list(section["seeds"])
            if not seeds:
                continue
            for n_chords in chord_counts:
                graph_params = {"n_chords": int(n_chords)}
                for n_layers in depths:
                    for chi_threshold in budgets:
                        for seed in seeds:
                            params: Dict[str, Any] = {
                                "graph": self.GRAPH_NAME,
                                "graph_params": dict(graph_params),
                                "n_nodes": int(n_nodes),
                                "seed": int(seed),
                                "n_layers": int(n_layers),
                                "n_iterations": int(section["n_iterations"]),
                                "chi_threshold": int(chi_threshold),
                                "n_round_hyperplanes": n_round_hyperplanes,
                                "readout": str(section.get("readout", "rounding")),
                                "qaoa_readouts": list(qaoa_readouts),
                                **self.fit_params(section),
                                "prune_tol": prune_tol,
                            }
                            source = Job(self.NAME, params)
                            jobs.append(source)
                            if int(chi_threshold) in transfer_budgets:
                                for method in transfer_methods:
                                    transferred_params = {
                                        key: value for key, value in params.items() if key != "qaoa_readouts"
                                    }
                                    transferred_params[self.TRANSFER_PARAM] = method
                                    transferred_params[self.TRANSFER_SOURCE_PARAM] = source.hash
                                    jobs.append(Job(self.NAME, transferred_params))
                            if int(chi_threshold) not in reoptimized_budgets:
                                continue
                            for method in reoptimized_methods:
                                reoptimized_params = {
                                    key: value for key, value in params.items() if key != "qaoa_readouts"
                                }
                                reoptimized_params[self.REOPTIMIZE_PARAM] = method
                                jobs.append(Job(self.NAME, reoptimized_params))
        return jobs

    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run one job of this experiment: the parent's transfer, a transferred job, or a re-optimized job.

        :param params: the job parameters.
        :return: ``{"rows": [...]}``.
        :rtype: Dict[str, Any]
        """
        if params.get(self.TRANSFER_PARAM) is not None:
            return self._run_transferred(params)
        if params.get(self.REOPTIMIZE_PARAM) is None:
            return super().run(params)
        return self._run_reoptimized(params)

    @Experiment.float64_job
    def _run_reoptimized(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize one gammaQAOA model on the instance and emit its row.

        :param params: the job parameters (:attr:`REOPTIMIZE_PARAM` names the model).
        :return: ``{"rows": [...]}`` -- the row of the optimized model, and the row of QAOA at its angles.
        :rtype: Dict[str, Any]
        """
        import time

        import torch

        from ..graphs import GRAPH_REGISTRY
        from ..qaoa_models import ExactMaxCut
        from .result_row import ResultRow

        start = time.perf_counter()
        method = str(params[self.REOPTIMIZE_PARAM])
        graph_name = str(params["graph"])
        config_graph_params = dict(params.get("graph_params", {}))
        n_nodes, seed = int(params["n_nodes"]), int(params["seed"])
        n_layers, n_iterations = int(params["n_layers"]), int(params["n_iterations"])
        chi_threshold = int(params["chi_threshold"])
        readout = str(params.get("readout", "rounding"))
        n_shots = int(params.get("n_shots", self.DEFAULT_N_SHOTS))
        n_round_hyperplanes = int(params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES))
        optimizer = str(params.get("optimizer", self.DEFAULT_OPTIMIZER))
        learning_rate = float(params.get("learning_rate", self.DEFAULT_LEARNING_RATE))
        patience = int(params.get("early_stopping_patience", self.DEFAULT_EARLY_STOPPING_PATIENCE))
        epsilon = float(params.get("early_stopping_epsilon", self.DEFAULT_EARLY_STOPPING_EPSILON))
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
            n_layers=n_layers,
            n_iterations=n_iterations,
            chi_threshold=chi_threshold,
            n_shots=n_shots,
            total_weight=total_weight,
            max_cut=max_cut,
        )

        self.log(f"optimizing {method} with {optimizer} on {graph_name} N={n_nodes} seed={seed} chi<={chi_threshold}")
        model = self.fit_with_restarts(
            lambda attempt: self._build_reoptimized_model(method, params, attempt=attempt),
            adjacency,
        )
        with torch.no_grad():
            energy = float(model())
        self.log(f"fit done (energy={energy:.6f}, chi_recorded={model.chi_recorded_}); reading the cut out")
        cut = self.sample_max_cut(model)
        row = ResultRow(
            **problem,
            method=f"{method} ({readout})",
            optimizer=optimizer,
            learning_rate=learning_rate,
            readout=readout,
            n_round_hyperplanes=n_round_hyperplanes,
            angle_jitter=float(getattr(model, "angle_jitter", 0.0)),
            method_params={
                **self.fit_telemetry(model, params.get("n_iterations")),
                "early_stopping_patience": patience,
                "early_stopping_epsilon": epsilon,
                "prune_tol": params.get("prune_tol"),
                **self.last_regimes(),
            },
            gamma=[float(value) for value in model.gamma_.detach().flatten()],
            beta=[float(value) for value in model.beta_.detach().flatten()],
            energy=energy,
            cut_rounding=cut if readout == "rounding" else None,
            cut_sampling=cut if readout == "sampling" else None,
            one_opt=(readout == "rounding"),
            chi_recorded=int(model.chi_recorded_),
            n_pruned=int(model.n_pruned_),
            switched=bool(model.switched_) if method == "gammaQAOA-fSWAP" else None,
            n_nonfinite_grad=int(getattr(model, "n_nonfinite_grad_", 0)),
            wall_time=time.perf_counter() - start,
        )
        rows = [row.to_dict()]
        if n_nodes <= self.MAX_EXACT_NODES:
            rows.append(self._qaoa_at_fitted_angles(adjacency, problem, row, method).to_dict())
        return {"rows": rows}

    def _qaoa_at_fitted_angles(self, adjacency: Any, problem: Dict[str, Any], fitted: Any, method: str) -> Any:
        """Evaluate the exact QAOA at the angles a re-optimized model was fitted to.

        :param adjacency: the instance adjacency.
        :param problem: the instance fields shared by the rows of the job.
        :param fitted: the row of the re-optimized model.
        :param method: the name of the re-optimized model.
        :return: the row of QAOA at those angles.
        :rtype: ResultRow
        """
        from ..qaoa_models.utils.qaoa_at_gamma_qaoa_angles import QaoaAtGammaQaoaAngles
        from .result_row import ResultRow

        evaluator = QaoaAtGammaQaoaAngles(
            adjacency,
            int(fitted.n_layers),
            random_state=int(fitted.seed),
            n_round_hyperplanes=int(fitted.n_round_hyperplanes),
        )
        cut_raw, cut = evaluator.cuts(fitted.gamma, fitted.beta)
        return ResultRow(
            **problem,
            method=f"QAOA@{method} ({fitted.readout})",
            readout=fitted.readout,
            n_round_hyperplanes=fitted.n_round_hyperplanes,
            method_params={"cut_raw": cut_raw},
            gamma=fitted.gamma,
            beta=fitted.beta,
            energy=evaluator.energy(fitted.gamma, fitted.beta),
            cut_rounding=cut,
            one_opt=True,
            chi_recorded=fitted.chi_recorded,
        )

    def _build_reoptimized_model(self, method: str, params: Dict[str, Any], attempt: int = 0) -> Any:
        """Instantiate the gammaQAOA model a re-optimized job optimizes.

        :param method: ``"gammaQAOA-truncation"`` or ``"gammaQAOA-fSWAP"``.
        :param params: the job parameters.
        :param attempt: restart index; nonzero attempts jitter the ramp init from a shifted seed.
        :return: the unfitted model.
        :rtype: Any
        """
        from ..models import GammaQaoa, GammaQaoaFswap

        model_class = GammaQaoa if method == "gammaQAOA-truncation" else GammaQaoaFswap
        return model_class(
            chi_threshold=int(params["chi_threshold"]),
            n_layers=int(params["n_layers"]),
            n_iterations=int(params["n_iterations"]),
            learning_rate=float(params.get("learning_rate", self.DEFAULT_LEARNING_RATE)),
            optimizer=str(params.get("optimizer", self.DEFAULT_OPTIMIZER)),
            early_stopping_patience=int(params.get("early_stopping_patience", self.DEFAULT_EARLY_STOPPING_PATIENCE)),
            early_stopping_epsilon=float(params.get("early_stopping_epsilon", self.DEFAULT_EARLY_STOPPING_EPSILON)),
            angle_jitter=0.05 * attempt,
            n_shots=int(params.get("n_shots", self.DEFAULT_N_SHOTS)),
            n_round_hyperplanes=int(params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES)),
            readout=str(params.get("readout", "rounding")),
            prune_tol=params.get("prune_tol"),
            random_state=int(params["seed"]) + 1009 * attempt,
        )

    @Experiment.float64_job
    def _run_transferred(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate one more model at the angles QAOA was fitted to on this instance, and emit its row.

        :param params: the job parameters (:attr:`TRANSFER_PARAM` names the model, :attr:`TRANSFER_SOURCE_PARAM` the
            source job).
        :return: ``{"rows": [...]}`` -- the single transferred row of one instance.
        :rtype: Dict[str, Any]
        :raises ValueError: if the rebuilt instance differs from the edges the source job recorded.
        """
        import time

        import torch

        from ..graphs import GRAPH_REGISTRY
        from ..models import GammaQaoaFswap
        from ..qaoa_models import ExactMaxCut
        from .result_row import ResultRow

        start = time.perf_counter()
        method = str(params[self.TRANSFER_PARAM])
        source = self._transfer_source_row(params)
        graph_name = str(params["graph"])
        config_graph_params = dict(params.get("graph_params", {}))
        n_nodes, seed = int(params["n_nodes"]), int(params["seed"])
        n_layers, chi_threshold = int(params["n_layers"]), int(params["chi_threshold"])
        readout = str(params.get("readout", "rounding"))
        n_shots = int(params.get("n_shots", self.DEFAULT_N_SHOTS))
        n_round_hyperplanes = int(params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES))
        instance = GRAPH_REGISTRY[graph_name](n_nodes, seed, **config_graph_params)
        adjacency = instance.adjacency
        edges = self.edge_list(adjacency)
        if edges != source["edge_list"]:
            raise ValueError(
                f"the rebuilt {graph_name!r} instance (n_nodes={n_nodes}, seed={seed}, {config_graph_params}) "
                f"differs from the edges source job {params[self.TRANSFER_SOURCE_PARAM]} recorded; its QAOA "
                f"angles belong to another graph"
            )
        total_weight = 0.5 * float(adjacency.sum())
        max_cut = float(ExactMaxCut(adjacency).max_cut) if n_nodes <= self.MAX_EXACT_NODES else None
        problem: Dict[str, Any] = dict(
            graph=graph_name,
            graph_params=dict(config_graph_params),
            n_nodes=n_nodes,
            seed=seed,
            edge_list=edges,
            n_layers=n_layers,
            n_iterations=int(params["n_iterations"]),
            chi_threshold=chi_threshold,
            n_shots=n_shots,
            total_weight=total_weight,
            max_cut=max_cut,
        )

        self.log(
            f"evaluating {method} at the QAOA angles of {params[self.TRANSFER_SOURCE_PARAM]} (chi <= {chi_threshold})"
        )
        model = GammaQaoaFswap(
            chi_threshold=chi_threshold,
            n_layers=n_layers,
            n_iterations=1,
            n_shots=n_shots,
            n_round_hyperplanes=n_round_hyperplanes,
            readout=readout,
            random_state=seed,
            prune_tol=params.get("prune_tol"),
        )
        model._set_parameters(torch.as_tensor(adjacency, dtype=torch.float64))
        with torch.no_grad():
            model.gamma_.copy_(
                torch.as_tensor(source["gamma"], dtype=model.gamma_.dtype).reshape(model.gamma_.shape) / 2.0
            )
            model.beta_.copy_(torch.as_tensor(source["beta"], dtype=model.beta_.dtype).reshape(model.beta_.shape))
            energy = float(model())
        cut = self.sample_max_cut(model)
        regimes = self.last_regimes()
        self.log(
            f"transfer done ({method}@QAOA={energy:.6f}, QAOA={source['energy']:.6f}, chi_recorded={model.chi_recorded_})"
        )
        row = ResultRow(
            **problem,
            method=f"{method}@QAOA ({readout})",
            readout=readout,
            n_round_hyperplanes=n_round_hyperplanes,
            angle_jitter=float(getattr(model, "angle_jitter", 0.0)),
            method_params={
                "gamma_convention": "gamma of gammaQAOA = gamma of QAOA / 2",
                "transfer_source": str(params[self.TRANSFER_SOURCE_PARAM]),
                "qaoa_energy": float(source["energy"]),
                **regimes,
            },
            gamma=[float(value) for value in source["gamma"]],
            beta=[float(value) for value in source["beta"]],
            energy=energy,
            cut_rounding=cut if readout == "rounding" else None,
            cut_sampling=cut if readout == "sampling" else None,
            one_opt=(readout == "rounding"),
            chi_recorded=int(model.chi_recorded_),
            n_pruned=int(model.n_pruned_),
            switched=bool(model.switched_) if method == "gammaQAOA-fSWAP" else None,
            wall_time=time.perf_counter() - start,
        )
        return {"rows": [row.to_dict()]}

    def _transfer_source_row(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """The QAOA row of the finished transfer job a transferred job reads its angles from.

        :param params: the transferred job's job parameters.
        :return: the source job's :attr:`TRANSFER_SOURCE_METHOD` row.
        :rtype: Dict[str, Any]
        :raises RuntimeError: if this experiment was given no job folder, so the results tree is unknown.
        :raises FileNotFoundError: if the source job has not finished in this results tree.
        :raises ValueError: if the source payload is not valid JSON, names another job, carries no QAOA row, carries
            angles that are not finite or not of the instance's depth or an energy that is not finite, or describes another
            instance.
        """
        source_hash = str(params[self.TRANSFER_SOURCE_PARAM])
        if self.job_directory is None:
            raise RuntimeError(
                f"a transferred job reads QAOA's angles from source job {source_hash} in the results tree, and "
                f"this experiment was given no job folder to find that tree from"
            )
        source_dir = self.job_directory.parent / source_hash
        if not (source_dir / "state.finished").is_file() or not (source_dir / "result.json").is_file():
            raise FileNotFoundError(
                f"source job {source_hash} has not finished in {source_dir.parent}; a transferred job runs after "
                f"the transfer job of its instance, whose fitted QAOA angles it evaluates"
            )
        result_file = source_dir / "result.json"
        try:
            payload = json.loads(result_file.read_text())
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{result_file} is not valid JSON ({error}); the source job's result is corrupt"
            ) from error
        if not isinstance(payload, dict) or str(payload.get("hash")) != source_hash:
            found = payload.get("hash") if isinstance(payload, dict) else None
            raise ValueError(f"{result_file} carries hash {found!r}, not {source_hash!r}")
        result = payload.get("result")
        source_rows = result.get("rows") if isinstance(result, dict) else None
        if not isinstance(source_rows, list):
            raise ValueError(f"{result_file} carries no result rows")
        rows = [
            row for row in source_rows if isinstance(row, dict) and row.get("method") == self.TRANSFER_SOURCE_METHOD
        ]
        if not rows:
            raise ValueError(f"source job {source_hash} carries no {self.TRANSFER_SOURCE_METHOD!r} row")
        row = rows[0]
        depth = int(params["n_layers"])
        for key in ("gamma", "beta"):
            values = row.get(key)
            if not isinstance(values, list) or len(values) != depth:
                raise ValueError(f"{result_file}: the source's {key!r} is not {depth} angles: {values!r}")
            if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
                raise ValueError(f"{result_file}: the source's {key!r} carries a non-finite angle: {values!r}")
        energy = row.get("energy")
        if not isinstance(energy, (int, float)) or not math.isfinite(energy):
            raise ValueError(f"{result_file}: the source's QAOA energy is not a finite number: {energy!r}")
        mismatched = [
            key for key in ("graph", "n_nodes", "seed", "n_layers", "chi_threshold") if row.get(key) != params.get(key)
        ]
        if dict(row.get("graph_params") or {}).get("n_chords") != dict(params.get("graph_params") or {}).get(
            "n_chords"
        ):
            mismatched.append("n_chords")
        if mismatched:
            raise ValueError(
                f"source job {source_hash} describes another instance: {mismatched} differ from this job's"
            )
        return row
