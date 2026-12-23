import time
from typing import Any, Dict, List, Optional

from .experiment import Experiment
from .job import Job
from .result_row import ResultRow


class SamplingVsRoundingExperiment(Experiment):
    """Hyperplane rounding against sampling of one optimized state, for QAOA, gammaQAOA and gammaMF."""

    NAME = "sampling_vs_rounding"
    METHODS = ("QAOA", "gammaQAOA-truncation", "gammaQAOA-fSWAP", "gammaMF")
    BRANCHED_METHODS = ("gammaQAOA-truncation", "gammaQAOA-fSWAP")
    MAX_EXACT_NODES: int = 24
    SAMPLABLE_CHI_THRESHOLD: int = 1

    DEFAULT_OPTIMIZER: str = "Adam"
    DEFAULT_LEARNING_RATE: float = 0.05
    DEFAULT_N_ITERATIONS: int = 300
    DEFAULT_EARLY_STOPPING_PATIENCE: int = 10
    DEFAULT_EARLY_STOPPING_EPSILON: float = 1e-5
    DEFAULT_N_ROUND_HYPERPLANES: int = 256
    DEFAULT_N_SHOTS: int = 10_000_000
    DEFAULT_PRUNE_TOL: float = 0.0
    SAMPLING_BATCH_SIZE: int = 1_000_000

    ROUNDING_CHECKPOINT_KEY: str = "rounding_checkpoints"
    SAMPLING_CHECKPOINT_KEY: str = "sampling_checkpoints"

    @classmethod
    def validated_chi_threshold(cls, section: Dict[str, Any]) -> int:
        """The section's rank budget, refused at expansion time unless it is one this experiment can sample.

        :param section: the experiment's config section.
        :return: the validated rank budget.
        :rtype: int
        :raises ValueError: if the section asks for a budget above :attr:`SAMPLABLE_CHI_THRESHOLD`.
        """
        chi_threshold = int(section.get("chi_threshold", cls.SAMPLABLE_CHI_THRESHOLD))
        if chi_threshold != cls.SAMPLABLE_CHI_THRESHOLD:
            raise ValueError(
                f"{cls.NAME} runs at chi_threshold = {cls.SAMPLABLE_CHI_THRESHOLD} only, got {chi_threshold}. "
                "The sampled read-out reconstructs the gammaQAOA model's own state as a statevector, which "
                "needs a single surviving branch: above chi = 1 the state is a weighted superposition of "
                "that many branch circuits and sampling one of them would be a different state. Use the "
                "rounding read-out (any budget) for the chi > 1 question."
            )
        return chi_threshold

    @classmethod
    def checkpoint_list(cls, section: Dict[str, Any], key: str, max_budget: Optional[int] = None) -> List[int]:
        """One of the two budget ladders, ascending, from the section.

        :param section: the experiment's config section.
        :param key: which ladder, :attr:`ROUNDING_CHECKPOINT_KEY` or :attr:`SAMPLING_CHECKPOINT_KEY`.
        :param max_budget: drop checkpoints above this, when the section declares a budget.
        :return: the checkpoints, ascending and de-duplicated.
        :rtype: List[int]
        :raises ValueError: if the entry is neither ``'default'`` nor a list of positive whole numbers.
        """
        from ..maxcut.sampling_trace import SamplingTrace

        spec = section.get(key)
        if spec is None:
            return []
        if isinstance(spec, str):
            if spec != "default":
                raise ValueError(f"{key} takes a list or 'default', got {spec!r}")
            return SamplingTrace.default_checkpoints(max_budget)
        if any(int(value) != value for value in spec):
            raise ValueError(f"{key} entries must be whole numbers, got {spec!r}")
        points = [int(value) for value in spec]
        if any(point <= 0 for point in points):
            raise ValueError(f"{key} entries must be positive, got {spec!r}")
        if max_budget is not None and max(points) > int(max_budget):
            raise ValueError(
                f"{key} asks for {max(points)} but the section's budget is {int(max_budget)}; a checkpoint "
                f"past the budget can never be reached, and it would be recorded in the job as if it "
                f"could. Lower it, raise n_shots, or use 'default' (which is capped to the budget)."
            )
        return sorted(set(points))

    def expand(self, section: Dict[str, Any]) -> List[Job]:
        """One job per graph x size x seed x method, each producing both read-outs of one fitted state.

        :param section: the experiment's config section.
        :return: the jobs.
        :rtype: List[Job]
        :raises ValueError: if the section names an unknown method, or a budget this experiment cannot sample.
        """
        chi_threshold = self.validated_chi_threshold(section)
        n_shots = int(section.get("n_shots", self.DEFAULT_N_SHOTS))
        methods = [str(name) for name in section.get("methods", self.METHODS)]
        unknown = [name for name in methods if name not in self.METHODS]
        if unknown:
            raise ValueError(f"{self.NAME} does not know the method(s) {unknown}; expected {self.METHODS}")
        rounding_points = self.checkpoint_list(
            section,
            self.ROUNDING_CHECKPOINT_KEY,
            max_budget=int(section.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES)),
        )
        sampling_points = self.checkpoint_list(section, self.SAMPLING_CHECKPOINT_KEY, max_budget=n_shots)

        jobs: List[Job] = []
        for graph_name, graph_params in self.graph_list(section["graphs"]):
            for n_nodes in section["n_nodes"]:
                if not self.graph_is_valid(graph_name, int(n_nodes), graph_params):
                    continue
                for seed in self.seed_list(section["seeds"]):
                    for method in methods:
                        params: Dict[str, Any] = {
                            "method": method,
                            "graph": graph_name,
                            "graph_params": dict(graph_params),
                            "n_nodes": int(n_nodes),
                            "seed": int(seed),
                            "n_layers": int(section["n_layers"]),
                            "n_iterations": int(section.get("n_iterations", self.DEFAULT_N_ITERATIONS)),
                            "optimizer": str(section.get("optimizer", self.DEFAULT_OPTIMIZER)),
                            "learning_rate": float(section.get("learning_rate", self.DEFAULT_LEARNING_RATE)),
                            "early_stopping_patience": int(
                                section.get("early_stopping_patience", self.DEFAULT_EARLY_STOPPING_PATIENCE)
                            ),
                            "early_stopping_epsilon": float(
                                section.get("early_stopping_epsilon", self.DEFAULT_EARLY_STOPPING_EPSILON)
                            ),
                            "n_shots": n_shots,
                            "n_round_hyperplanes": int(
                                section.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES)
                            ),
                        }
                        if method in self.BRANCHED_METHODS:
                            params["chi_threshold"] = chi_threshold
                            params["prune_tol"] = float(section.get("prune_tol", self.DEFAULT_PRUNE_TOL))
                        if rounding_points:
                            params[self.ROUNDING_CHECKPOINT_KEY] = list(rounding_points)
                        if sampling_points:
                            params[self.SAMPLING_CHECKPOINT_KEY] = list(sampling_points)
                        jobs.append(Job(self.NAME, params))
        return jobs

    @Experiment.float64_job
    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Fit one model on one instance and read its state out both ways.

        :param params: the job parameters.
        :return: ``{"rows": [...]}`` -- the rounded row, the sampled row, and the brute-forced optimum.
        :rtype: Dict[str, Any]
        """
        import torch

        from ..graphs import GRAPH_REGISTRY
        from ..maxcut import SamplingReadout
        from ..qaoa_models import ExactMaxCut

        start = time.perf_counter()
        method = str(params["method"])
        graph_name = str(params["graph"])
        config_graph_params = dict(params.get("graph_params", {}))
        n_nodes, seed = int(params["n_nodes"]), int(params["seed"])
        n_shots = int(params.get("n_shots", self.DEFAULT_N_SHOTS))
        instance = GRAPH_REGISTRY[graph_name](n_nodes, seed, **config_graph_params)
        adjacency = instance.adjacency
        total_weight = 0.5 * float(adjacency.sum())
        exact = ExactMaxCut(adjacency) if n_nodes <= self.MAX_EXACT_NODES else None
        max_cut = float(exact.max_cut) if exact is not None else None
        problem: Dict[str, Any] = dict(
            graph=graph_name,
            graph_params=dict(config_graph_params),
            n_nodes=n_nodes,
            seed=seed,
            edge_list=self.edge_list(adjacency),
            n_layers=int(params["n_layers"]),
            n_iterations=int(params["n_iterations"]),
            n_shots=n_shots,
            total_weight=total_weight,
            max_cut=max_cut,
        )
        if method in self.BRANCHED_METHODS:
            problem["chi_threshold"] = int(params["chi_threshold"])

        self.log(f"fitting {method} on {graph_name} N={n_nodes} seed={seed}")
        model = self.fit_with_restarts(
            lambda attempt: self._build_model(method, params, attempt=attempt),
            adjacency,
        )
        with torch.no_grad():
            energy = float(model())

        self.log(f"fit done (energy={energy:.6f}); rounding read-out")
        model.rounding_checkpoints = params.get(self.ROUNDING_CHECKPOINT_KEY)
        refined = getattr(model, "cut_size_1opt_", None)
        cut_rounding = float(refined) if refined is not None else float(model.cut_size())
        rounding_regimes = {"cut_raw": float(model.cut_raw_)} if model.cut_raw_ is not None else {}
        if getattr(model, "n_1opt_flips_", None) is not None:
            rounding_regimes["n_1opt_flips"] = int(model.n_1opt_flips_)
        rounding_params: Dict[str, Any] = {}
        self._attach_cut_at_budget(rounding_params, model)

        self.log(f"rounded cut={cut_rounding:.6f}; sampling read-out over {n_shots} shots")
        trace = SamplingReadout(
            n_shots=n_shots,
            checkpoints=params.get(self.SAMPLING_CHECKPOINT_KEY) or None,
            batch_size=self.SAMPLING_BATCH_SIZE,
        ).run(model)
        sampled = trace.cuts()
        cut_sampling = float(sampled[max(sampled)]) if sampled else None
        best_bits = trace.best_bitstrings().get(max(sampled)) if sampled else None
        sampled_1opt = trace.refined_cuts(adjacency, total_weight)
        self.log(f"sampled cut={cut_sampling}")

        shared = dict(
            problem,
            optimizer=str(params["optimizer"]),
            learning_rate=float(params["learning_rate"]),
            n_round_hyperplanes=int(params["n_round_hyperplanes"]),
            gamma=self._angles(model, "gamma_"),
            beta=self._angles(model, "beta_"),
            energy=energy,
            chi_recorded=int(model.chi_recorded_) if hasattr(model, "chi_recorded_") else None,
            n_pruned=int(model.n_pruned_) if hasattr(model, "n_pruned_") else None,
            switched=bool(model.switched_) if method == "gammaQAOA-fSWAP" else None,
        )
        rows: List[ResultRow] = [
            ResultRow(
                **shared,
                method=f"{method} (rounding)",
                readout="rounding",
                cut_rounding=cut_rounding,
                one_opt=True,
                rounded_partition=self._rounded_partition(model),
                method_params=dict(rounding_params, **rounding_regimes),
            ),
            ResultRow(
                **shared,
                method=f"{method} (sampling)",
                readout="sampling",
                cut_sampling=cut_sampling,
                one_opt=False,
                method_params={
                    "cut_at_shots": {str(key): float(value) for key, value in sampled.items()},
                    "cut_1opt_at_shots": {str(key): float(value) for key, value in sampled_1opt.items()},
                    "best_bitstring": None if best_bits is None else "".join(str(int(bit)) for bit in best_bits),
                },
            ),
        ]
        if exact is not None:
            rows.append(
                ResultRow(
                    **problem,
                    method="Exact",
                    energy=total_weight - 2.0 * float(max_cut),
                    cut_rounding=max_cut,
                    one_opt=True,
                    rounded_partition=[int(bit) for bit in exact.max_cut_state],
                    ratio=1.0,
                )
            )

        wall_time = time.perf_counter() - start
        payload_rows: List[Dict[str, Any]] = []
        for row in rows:
            row.wall_time = wall_time
            payload_rows.append(row.to_dict())
        return {"rows": payload_rows}

    @staticmethod
    def _attach_cut_at_budget(method_params: Dict[str, Any], model: Any) -> None:
        """Fold the rounding ladder into the row's ``method_params``, if the read-out kept one.

        :param method_params: the row's solver-specific extras, modified in place.
        :param model: the model whose rounding read-out just ran.
        """
        raw = getattr(model, "cut_at_budget_", None)
        if not raw:
            return
        method_params["cut_at_budget"] = {str(key): float(value) for key, value in raw.items()}
        refined = getattr(model, "cut_1opt_at_budget_", None)
        if refined:
            method_params["cut_1opt_at_budget"] = {str(key): float(value) for key, value in refined.items()}

    @staticmethod
    def _angles(model: Any, name: str) -> Optional[List[float]]:
        """One of the model's circuit angle vectors, or ``None`` for a model that has none.

        :param model: the fitted model.
        :param name: ``"gamma_"`` or ``"beta_"``.
        :return: the angles as floats, or ``None``.
        :rtype: Optional[List[float]]
        """
        angles = getattr(model, name, None)
        if angles is None:
            return None
        return [float(value) for value in angles.detach().flatten()]

    @staticmethod
    def _rounded_partition(model: Any) -> Optional[List[int]]:
        """The assignment the rounding read-out settled on, when the model kept one.

        :param model: the model whose rounding read-out just ran.
        :return: the 0/1 partition, or ``None`` when the model records none.
        :rtype: Optional[List[int]]
        """
        partition = getattr(model, "rounded_partition_", None)
        return None if partition is None else [int(bit) for bit in partition]

    def _build_model(self, method: str, params: Dict[str, Any], attempt: int = 0) -> Any:
        """Instantiate the model this job fits, with this job's settings.

        :param method: ``"QAOA"``, ``"gammaQAOA-truncation"`` or ``"gammaQAOA-fSWAP"``.
        :param params: the job parameters.
        :param attempt: restart index; nonzero attempts jitter the ramp init from a shifted seed.
        :return: the unfitted model.
        :rtype: Any
        """
        from ..models import (
            GammaMeanField,
            GammaQaoa,
            GammaQaoaFswap,
        )
        from ..qaoa_models import QAOA

        common = dict(
            n_layers=int(params["n_layers"]),
            n_iterations=int(params["n_iterations"]),
            learning_rate=float(params["learning_rate"]),
            optimizer=str(params["optimizer"]),
            early_stopping_patience=int(params["early_stopping_patience"]),
            early_stopping_epsilon=float(params["early_stopping_epsilon"]),
            n_round_hyperplanes=int(params["n_round_hyperplanes"]),
            n_shots=int(params["n_shots"]),
            readout="rounding",
            random_state=int(params["seed"]) + 1009 * attempt,
        )
        if method == "QAOA":
            return QAOA(angle_jitter=0.05 * attempt, **common)
        if method == "gammaMF":
            return GammaMeanField(
                n_iterations=int(params["n_iterations"]),
                learning_rate=float(params["learning_rate"]),
                n_round_hyperplanes=int(params["n_round_hyperplanes"]),
                rounding_checkpoints=params.get(self.ROUNDING_CHECKPOINT_KEY),
                random_state=int(params["seed"]) + 1009 * attempt,
            )
        model_class = GammaQaoa if method == "gammaQAOA-truncation" else GammaQaoaFswap
        return model_class(
            chi_threshold=int(params["chi_threshold"]),
            prune_tol=params.get("prune_tol"),
            angle_jitter=0.05 * attempt,
            **common,
        )
