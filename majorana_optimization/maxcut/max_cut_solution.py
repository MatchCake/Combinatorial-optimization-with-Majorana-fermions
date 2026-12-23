from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class MaxCutSolution:
    """Result of one MaxCut solver on one ``(n_nodes, seed)`` instance.

    :param method: Solver label (``"gammaMF"``, ``"GW"`` or ``"ADAPT-Clifford"``).
    :param n_nodes: Number of graph nodes.
    :param seed: Instance seed.
    :param energy_per_node: ``<H_ZZ> / n_nodes`` of the returned state.
    :param eps_per_node: ``(total_weight - 2 * cut_size) / n_nodes`` of the best rounded cut, before 1-opt.
    :param cut_size: Weight of the best cut found, before 1-opt.
    :param wall_time: Wall-clock seconds spent solving, refinement included.
    :param eps_per_node_1opt: ``eps_per_node`` after 1-opt refinement.
    :param cut_size_1opt: Weight of the refined cut (``>= cut_size`` by construction).
    :param n_1opt_flips: Vertices the refinement moved; ``0`` means the solver's cut was already 1-opt optimal.
    :param diagnostics: Solver-specific extras that do not belong to every method, e.g. the GW SDP bound and the
        rounding budget it actually spent.
    """

    method: str
    n_nodes: int
    seed: int
    energy_per_node: float
    eps_per_node: float
    cut_size: float
    wall_time: float
    eps_per_node_1opt: Optional[float] = None
    cut_size_1opt: Optional[float] = None
    n_1opt_flips: Optional[int] = None
    diagnostics: Optional[Dict[str, float]] = None

    def as_dict(self) -> Dict[str, Any]:
        """Serialise to a plain ``dict`` for JSON storage.

        :return: The solution fields as a dictionary.
        :rtype: Dict[str, Any]
        """
        return asdict(self)
