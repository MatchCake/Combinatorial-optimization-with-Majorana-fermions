import math
from typing import Any, Callable, Tuple


class RoundingBudget:
    """How many random hyperplanes a rounding is allowed.

    :param n_roundings: The number of hyperplanes to draw.
    :raises ValueError: if ``n_roundings`` is not a positive int.
    """

    def __init__(self, n_roundings: int = 10_000_000) -> None:
        if isinstance(n_roundings, bool) or not isinstance(n_roundings, int) or n_roundings < 1:
            raise ValueError(f"n_roundings must be a positive int, got {n_roundings!r}")
        self.n_roundings = int(n_roundings)

    def run(self, evaluate: Callable[[int], Tuple[Any, float]]) -> Tuple[Any, float, int, float]:
        """Spend the budget through ``evaluate`` in two halves, keeping the best candidate.

        :param evaluate: Called with a count of fresh draws; returns the best ``(candidate, energy)`` among them.
        :return: ``(candidate, energy, n_spent, relative_gain_of_the_second_half)``.
        :rtype: Tuple[Any, float, int, float]
        """
        best_candidate, best_energy = None, float("inf")
        spent, marginal = 0, 1.0
        for stage in dict.fromkeys((self.n_roundings // 2 or self.n_roundings, self.n_roundings)):
            previous_energy = best_energy
            candidate, energy = evaluate(stage - spent)
            if energy < best_energy:
                best_candidate, best_energy = candidate, energy
            if previous_energy != float("inf"):
                marginal = abs(best_energy - previous_energy) / max(abs(previous_energy), 1e-30)
            spent = stage
        return best_candidate, float(best_energy), spent, float(marginal)

    def label(self) -> str:
        """A short label for this budget, e.g. ``"1e7"``, ``"2.5e6"`` or ``"256"``.

        :return: The label.
        :rtype: str
        """
        number = float(self.n_roundings)
        if number < 1000.0:
            return str(self.n_roundings)
        exponent = int(math.floor(math.log10(number)))
        mantissa = number / 10.0**exponent
        return f"1e{exponent}" if abs(mantissa - 1.0) < 1e-9 else f"{mantissa:g}e{exponent}"
