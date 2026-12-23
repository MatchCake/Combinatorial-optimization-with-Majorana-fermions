import math
from typing import Optional

import numpy as np


class HyperplaneRoundingState:
    """Where a best-of-K hyperplane rounding stands.

    :param stage: the draw count the current stage runs to.
    :param spent: the draws completed when the current stage began.
    :param drawn: the draws completed so far.
    :param previous_energy: the best energy when the current stage began; ``inf`` before any draw.
    :param marginal: the relative gain of the last completed stage; ``1.0`` before one has completed.
    :param best_spins: the incumbent assignment, or ``None`` before any draw.
    :param best_energy: its energy; ``inf`` before any draw.
    :param finished: whether the rounding has stopped.
    """

    def __init__(
        self,
        stage: int,
        spent: int = 0,
        drawn: int = 0,
        previous_energy: float = math.inf,
        marginal: float = 1.0,
        best_spins: Optional[np.ndarray] = None,
        best_energy: float = math.inf,
        finished: bool = False,
    ) -> None:
        self.stage = int(stage)
        self.spent = int(spent)
        self.drawn = int(drawn)
        self.previous_energy = float(previous_energy)
        self.marginal = float(marginal)
        self.best_spins = best_spins
        self.best_energy = float(best_energy)
        self.finished = bool(finished)

    def __repr__(self) -> str:
        return (
            f"HyperplaneRoundingState(stage={self.stage}, spent={self.spent}, drawn={self.drawn}, "
            f"best_energy={self.best_energy!r}, finished={self.finished})"
        )
