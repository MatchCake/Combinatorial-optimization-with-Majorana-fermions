from typing import Optional


class GradientNormStop:
    """Stop a first-order optimisation once its gradient has shrunk by a fixed factor from where it started.

    :param tolerance: Stop when the gradient norm has fallen to this fraction of its initial value.
    """

    def __init__(self, tolerance: float = 1e-4) -> None:
        self.tolerance = float(tolerance)
        self.initial_norm: Optional[float] = None
        self.n_steps = 0
        self._fired = False

    def should_stop(self, gradient_norm: float) -> bool:
        """Record one step's gradient norm and report whether the trajectory has converged.

        :param gradient_norm: The 2-norm of the current gradient.
        :return: ``True`` once the norm has fallen to ``tolerance`` times its first recorded value.
        :rtype: bool
        """
        self.n_steps += 1
        if self.initial_norm is None:
            self.initial_norm = float(gradient_norm)
        if self.tolerance <= 0.0:
            return False
        self._fired = self.initial_norm == 0.0 or float(gradient_norm) <= self.tolerance * self.initial_norm
        return self._fired

    @property
    def converged(self) -> bool:
        """:return: whether the criterion fired, i.e. the trajectory stopped short of the iteration cap.
        :rtype: bool
        """
        return self._fired
