import numpy as np
import torch
from matchcake.devices.swap_injection.branch_state import (
    DEGENERATE_OVERLAP_TOL,
    SwapBranchState,
)

from .pair_overlap import gram_pair_overlap_matrix


class ChunkedSwapBranchState(SwapBranchState):
    """A branch state whose pair overlaps are computed lazily, at bounded memory, on the pruned set."""

    @classmethod
    def adopt(cls, state: SwapBranchState) -> "ChunkedSwapBranchState":
        """Re-wrap an existing state, carrying every field across.

        :param state: The state to re-wrap.
        :return: An equivalent state of this class.
        :rtype: ChunkedSwapBranchState
        """
        adopted = cls(state.cov, state.weights, lifted=state.lifted, marker=state.marker)
        adopted.histories = list(state.histories)
        adopted._pair_overlap_sq = state._pair_overlap_sq
        adopted._pair_needs_string = state._pair_needs_string
        return adopted

    def _refresh_pair_overlaps(self) -> None:
        """Mark the overlaps stale instead of rebuilding them here.

        :return: None
        """
        self._pair_overlap_sq = None

    @property
    def string_pair_mask(self) -> np.ndarray:
        """The branch pairs that must be evaluated overlap-free, rebuilding the overlaps if stale.

        :return: Boolean mask of shape ``(chi, chi)``.
        :rtype: np.ndarray
        """
        if self._pair_overlap_sq is None:
            if self.chi < 2:
                self._pair_overlap_sq = np.ones((self.chi, self.chi))
            else:
                with torch.no_grad():
                    self._pair_overlap_sq = gram_pair_overlap_matrix(self.weights, self._pair_needs_string)
        return self._pair_needs_string | (self._pair_overlap_sq < DEGENERATE_OVERLAP_TOL)
