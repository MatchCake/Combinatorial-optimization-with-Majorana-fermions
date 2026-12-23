from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ResultRow:
    """The uniform per-(method, instance) result row emitted by every experiment."""

    graph: Optional[str] = None
    graph_params: Optional[Dict[str, Any]] = None
    n_nodes: Optional[int] = None
    seed: Optional[int] = None
    edge_list: Optional[List[List[float]]] = None

    method: Optional[str] = None
    n_layers: Optional[int] = None
    n_iterations: Optional[int] = None
    chi_threshold: Optional[int] = None
    optimizer: Optional[str] = None
    learning_rate: Optional[float] = None
    readout: Optional[str] = None
    n_shots: Optional[int] = None
    n_round_hyperplanes: Optional[int] = None
    angle_jitter: Optional[float] = None
    method_params: Optional[Dict[str, Any]] = None

    gamma: Optional[List[float]] = None
    beta: Optional[List[float]] = None

    energy: Optional[float] = None
    H_per_N: Optional[float] = None
    cut_sampling: Optional[float] = None
    cut_rounding: Optional[float] = None
    samples: Optional[List[str]] = None
    rounded_partition: Optional[List[int]] = None
    total_weight: Optional[float] = None
    max_cut: Optional[float] = None
    ground_energy: Optional[float] = None
    ratio_cut: Optional[float] = None
    ratio_energy: Optional[float] = None
    one_opt: Optional[bool] = None
    wall_time: Optional[float] = None

    chi_recorded: Optional[int] = None
    n_pruned: Optional[int] = None
    switched: Optional[bool] = None
    n_nonfinite_grad: Optional[int] = None

    N: Optional[int] = None
    eps_per_N: Optional[float] = None
    ratio: Optional[float] = None

    def __post_init__(self) -> None:
        """Fill the derived outputs (only where still ``None``) from the raw energies, cuts, and weights."""
        if self.N is None and self.n_nodes is not None:
            self.N = int(self.n_nodes)
        primary_cut = self.cut_rounding if self.cut_rounding is not None else self.cut_sampling
        if self.ground_energy is None and self.total_weight is not None and self.max_cut is not None:
            self.ground_energy = self.total_weight - 2.0 * self.max_cut
        if self.H_per_N is None and self.energy is not None and self.n_nodes:
            self.H_per_N = self.energy / self.n_nodes
        if self.ratio_cut is None and primary_cut is not None and self.max_cut:
            self.ratio_cut = primary_cut / self.max_cut
        if self.ratio_energy is None and self.energy is not None and self.ground_energy not in (None, 0.0):
            self.ratio_energy = self.energy / self.ground_energy
        if self.eps_per_N is None and primary_cut is not None and self.total_weight is not None and self.n_nodes:
            self.eps_per_N = (self.total_weight - 2.0 * primary_cut) / self.n_nodes
        if self.ratio is None and self.ratio_cut is not None:
            self.ratio = self.ratio_cut

    def to_dict(self) -> Dict[str, Any]:
        """The row as a plain JSON-serializable dict carrying every schema key (``None`` where unset).

        :return: the full-schema row.
        :rtype: Dict[str, Any]
        """
        return asdict(self)
