from typing import List, Optional

import torch

from ..qaoa_models.utils.boundary_transport import boundary_ising_transport_ops
from .gamma_qaoa import GammaQaoa


class GammaQaoaFswap(GammaQaoa):
    """The fSWAP variant of gammaQAOA: exact QAOA until the Gaussian-rank budget is hit, then free-fermionic chord gates."""

    MODEL_NAME = "gammaQAOA-fSWAP"

    def __init__(self, chi_threshold: int = GammaQaoa.DEFAULT_CHI_THRESHOLD, **kwargs) -> None:
        """:param chi_threshold: Gaussian-rank budget; the switch to transported gates happens when a branching would
            exceed it.
        :param kwargs: forwarded to :class:`GammaQaoa`.
        """
        super().__init__(chi_threshold=chi_threshold, **kwargs)
        self.switched_: bool = False
        self.switch_point_: Optional[int] = None
        self._transport_decisions: List[bool] = []
        self._decision_cursor: int = 0

    def forward(self, **kwargs) -> torch.Tensor:
        """Evaluate the energy, re-deriving the switch decisions for this pass.

        :param kwargs: forwarded execution options.
        :return: the cost expectation.
        :rtype: torch.Tensor
        """
        self.switched_ = False
        self.switch_point_ = None
        self._transport_decisions = []
        self._decision_cursor = 0
        return super().forward(**kwargs)

    def get_new_nif_device(self, **kwargs) -> object:
        """The device without an automatic budget: gammaQAOA-fSWAP never prunes, it switches.

        :param kwargs: forwarded device options.
        :return: a fresh patched branch device with an unbounded budget.
        :rtype: SwapAugmentedFermionicDevicePatch
        """
        from ..matchcake_patch import SwapAugmentedFermionicDevicePatch

        kwargs.setdefault("show_progress", False)
        kwargs.setdefault("pfaffian_chunk_size", self.PFAFFIAN_CHUNK_SIZE)
        if self.prune_tol is not None:
            kwargs.setdefault("prune_tol", self.prune_tol)
        kwargs.setdefault("torch_device", self._model_device())
        return SwapAugmentedFermionicDevicePatch(
            wires=self.wires,
            r_dtype=torch.float64,
            c_dtype=torch.complex128,
            chi_threshold=None,
            **kwargs,
        )

    def _prepare_replay(self) -> None:
        """Rewind the transported-edge decision cursor so a fresh replay reproduces the evaluated state."""
        self._decision_cursor = 0

    def _cost_ops_for_edge(
        self, edge_i: int, edge_j: int, angle: torch.Tensor, device: Optional[object] = None
    ) -> List[object]:
        """Branch below the budget; transport (Gaussian) at and past it.

        :param edge_i: first circuit-frame node.
        :param edge_j: second circuit-frame node.
        :param angle: the rotation angle (``2 gamma w_ij``).
        :param device: the executing device, or ``None`` on the replay path.
        :return: the ops.
        :rtype: List[object]
        """
        first, last = min(edge_i, edge_j), max(edge_i, edge_j)
        adjacent = last - first == 1
        wrap_edge = first == 0 and last == self.n_qubits - 1
        if adjacent or wrap_edge:
            return super()._cost_ops_for_edge(edge_i, edge_j, angle, device=device)

        if device is not None:
            if not self.switched_ and 2 * int(device.branch_state.chi) > self.chi_threshold:
                self.switched_ = True
                self.switch_point_ = len(self._transport_decisions)
            self._transport_decisions.append(self.switched_)
            use_transport = self.switched_
        else:
            use_transport = (
                self._transport_decisions[self._decision_cursor]
                if self._decision_cursor < len(self._transport_decisions)
                else self.switched_
            )
            self._decision_cursor += 1

        if not use_transport:
            return super()._cost_ops_for_edge(edge_i, edge_j, angle, device=device)
        return boundary_ising_transport_ops(("X", "X"), angle, self.n_qubits, wires=(first, last))
