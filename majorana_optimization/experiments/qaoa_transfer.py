from typing import Any, Dict, List, Optional

from .experiment import Experiment


class QaoaTransferExperiment(Experiment):
    """Optimize QAOA on one instance, then evaluate the truncation variant of gammaQAOA at the same angles."""

    NAME = "qaoa_transfer"
    MAX_EXACT_NODES: int = 24
    DEFAULT_N_CANDIDATES: int = 3
    DEFAULT_OPTIMIZER: str = "Adam"
    DEFAULT_LEARNING_RATE: float = 1e-3
    DEFAULT_EARLY_STOPPING_PATIENCE: int = 10
    DEFAULT_EARLY_STOPPING_EPSILON: float = 1e-5
    TRANSFER_METHOD = "gammaQAOA-truncation@QAOA"
    QAOA_READOUTS = ("sampling", "rounding")

    @classmethod
    def fit_params(cls, section: Dict[str, Any]) -> Dict[str, Any]:
        """The settings of the QAOA optimization, as job parameters.

        :param section: the experiment's config section (``optimizer``, ``learning_rate``, ``early_stopping_patience``,
            ``early_stopping_epsilon``, all optional).
        :return: the four fit params, resolved against the class defaults.
        :rtype: Dict[str, Any]
        """
        return {
            "optimizer": str(section.get("optimizer", cls.DEFAULT_OPTIMIZER)),
            "learning_rate": float(section.get("learning_rate", cls.DEFAULT_LEARNING_RATE)),
            "early_stopping_patience": int(section.get("early_stopping_patience", cls.DEFAULT_EARLY_STOPPING_PATIENCE)),
            "early_stopping_epsilon": float(section.get("early_stopping_epsilon", cls.DEFAULT_EARLY_STOPPING_EPSILON)),
        }

    @Experiment.float64_job
    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize QAOA, evaluate gammaQAOA-truncation at the optimized angles, and emit the rows.

        :param params: the job parameters.
        :return: ``{"rows": [...]}`` -- the QAOA (both read-outs), transfer, and Exact rows of one instance.
        :rtype: Dict[str, Any]
        """
        import time

        import torch

        from ..graphs import GRAPH_REGISTRY
        from ..models import GammaQaoa
        from ..qaoa_models import QAOA
        from ..qaoa_models import ExactMaxCut
        from .result_row import ResultRow

        start = time.perf_counter()
        graph_name = str(params["graph"])
        config_graph_params = dict(params.get("graph_params", {}))
        n_nodes, seed = int(params["n_nodes"]), int(params["seed"])
        n_layers = int(params["n_layers"])
        n_shots = int(params.get("n_shots", self.DEFAULT_N_SHOTS))
        n_round_hyperplanes = int(params.get("n_round_hyperplanes", self.DEFAULT_N_ROUND_HYPERPLANES))
        n_iterations, chi_threshold = int(params["n_iterations"]), int(params["chi_threshold"])
        gamma_qaoa_readout = str(params.get("readout", "rounding"))
        n_candidates = int(params.get("n_candidates", self.DEFAULT_N_CANDIDATES))
        optimizer = str(params.get("optimizer", self.DEFAULT_OPTIMIZER))
        learning_rate = float(params.get("learning_rate", self.DEFAULT_LEARNING_RATE))
        patience = int(params.get("early_stopping_patience", self.DEFAULT_EARLY_STOPPING_PATIENCE))
        epsilon = float(params.get("early_stopping_epsilon", self.DEFAULT_EARLY_STOPPING_EPSILON))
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
            n_layers=n_layers,
            n_iterations=n_iterations,
            chi_threshold=chi_threshold,
            n_shots=n_shots,
            total_weight=total_weight,
            max_cut=max_cut,
        )

        def build_qaoa(attempt: int) -> Any:
            return QAOA(
                n_layers=n_layers,
                n_iterations=n_iterations,
                optimizer=optimizer,
                learning_rate=learning_rate,
                early_stopping_patience=patience,
                early_stopping_epsilon=epsilon,
                n_shots=n_shots,
                n_round_hyperplanes=n_round_hyperplanes,
                angle_jitter=0.05 * max(1, attempt) if attempt else 0.0,
                random_state=seed + 1009 * attempt,
            )

        self.log(f"optimizing QAOA with {optimizer} on {graph_name} N={n_nodes} seed={seed}")
        qaoa = self.fit_best_of(build_qaoa, adjacency, n_candidates=n_candidates)
        with torch.no_grad():
            qaoa_energy = float(qaoa())
        qaoa_gamma = [float(value) for value in qaoa.gamma_.detach().flatten()]
        qaoa_beta = [float(value) for value in qaoa.beta_.detach().flatten()]
        qaoa_cuts: Dict[str, Any] = {}
        qaoa_refined: Dict[str, Any] = {}
        qaoa_regimes: Dict[str, Dict[str, Any]] = {}
        qaoa_samples: Optional[List[str]] = None
        for readout in params.get("qaoa_readouts", self.QAOA_READOUTS):
            qaoa.readout = str(readout)
            qaoa_cuts[str(readout)] = self.sample_max_cut(qaoa)
            qaoa_regimes[str(readout)] = self.last_regimes()
            qaoa_refined[str(readout)] = self.refined_max_cut(qaoa) if str(readout) == "sampling" else None
            if str(readout) == "sampling":
                raw_samples = getattr(qaoa, "_samples", None)
                if raw_samples is not None:
                    qaoa_samples = ["".join(str(int(bit)) for bit in sample) for sample in raw_samples]

        rows: List[ResultRow] = []
        for readout in params.get("qaoa_readouts", self.QAOA_READOUTS):
            cut = qaoa_cuts[str(readout)]
            rows.append(
                ResultRow(
                    **problem,
                    method=f"QAOA ({readout})",
                    optimizer=optimizer,
                    learning_rate=learning_rate,
                    readout=str(readout),
                    n_round_hyperplanes=n_round_hyperplanes,
                    angle_jitter=float(getattr(qaoa, "angle_jitter", 0.0)),
                    method_params={
                        **self.fit_telemetry(qaoa, params.get("n_iterations")),
                        "n_candidates": n_candidates,
                        "cut_1opt": qaoa_refined[str(readout)],
                        "early_stopping_patience": patience,
                        "early_stopping_epsilon": epsilon,
                        **qaoa_regimes.get(str(readout), {}),
                    },
                    gamma=qaoa_gamma,
                    beta=qaoa_beta,
                    energy=qaoa_energy,
                    cut_sampling=cut if str(readout) == "sampling" else None,
                    cut_rounding=cut if str(readout) == "rounding" else None,
                    one_opt=(str(readout) == "rounding"),
                    samples=qaoa_samples if str(readout) == "sampling" else None,
                )
            )

        self.log(f"transferring angles to gammaQAOA-truncation (chi <= {chi_threshold})")
        gamma_qaoa = GammaQaoa(
            chi_threshold=chi_threshold,
            n_layers=n_layers,
            n_iterations=1,
            n_shots=n_shots,
            n_round_hyperplanes=n_round_hyperplanes,
            readout=gamma_qaoa_readout,
            random_state=seed,
            prune_tol=params.get("prune_tol"),
        )
        gamma_qaoa._set_parameters(torch.as_tensor(adjacency, dtype=torch.float64))
        with torch.no_grad():
            gamma_qaoa.gamma_.copy_(qaoa.gamma_.detach().to(gamma_qaoa.gamma_.dtype) / 2.0)
            gamma_qaoa.beta_.copy_(qaoa.beta_.detach().to(gamma_qaoa.beta_.dtype))
            gamma_qaoa_energy = float(gamma_qaoa())
        gamma_qaoa_cut = self.sample_max_cut(gamma_qaoa)
        gamma_qaoa_regimes = self.last_regimes()
        self.log(
            f"transfer done (QAOA={qaoa_energy:.6f}, gammaQAOA-truncation@QAOA={gamma_qaoa_energy:.6f}, "
            f"chi_recorded={gamma_qaoa.chi_recorded_})"
        )
        rows.append(
            ResultRow(
                **problem,
                method=f"{self.TRANSFER_METHOD} ({gamma_qaoa_readout})",
                readout=gamma_qaoa_readout,
                n_round_hyperplanes=n_round_hyperplanes,
                angle_jitter=float(getattr(gamma_qaoa, "angle_jitter", 0.0)),
                method_params={
                    "gamma_convention": "gamma of gammaQAOA = gamma of QAOA / 2",
                    **gamma_qaoa_regimes,
                },
                gamma=qaoa_gamma,
                beta=qaoa_beta,
                energy=gamma_qaoa_energy,
                cut_rounding=gamma_qaoa_cut if gamma_qaoa_readout == "rounding" else None,
                cut_sampling=gamma_qaoa_cut if gamma_qaoa_readout == "sampling" else None,
                one_opt=(gamma_qaoa_readout == "rounding"),
                chi_recorded=int(gamma_qaoa.chi_recorded_),
                n_pruned=int(gamma_qaoa.n_pruned_),
            )
        )
        if exact is not None:
            rows.append(
                ResultRow(
                    **problem,
                    method="Exact",
                    energy=total_weight - 2.0 * max_cut,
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
