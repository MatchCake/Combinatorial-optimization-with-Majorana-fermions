from typing import Tuple

import numpy as np

RAMP_GAMMA_ENDPOINTS: Tuple[float, float] = (0.1, 0.6)
RAMP_BETA_ENDPOINTS: Tuple[float, float] = (0.6, 0.1)


def linear_ramp_angles(n_layers: int) -> Tuple[np.ndarray, np.ndarray]:
    """The linear-ramp initial angles of QAOA and gammaQAOA.

    :param n_layers: number of QAOA layers.
    :return: the ``(gammas, betas)`` initial angles, each of shape ``(n_layers,)``.
    :rtype: Tuple[numpy.ndarray, numpy.ndarray]
    """
    gammas = np.linspace(RAMP_GAMMA_ENDPOINTS[0], RAMP_GAMMA_ENDPOINTS[1], n_layers)
    betas = np.linspace(RAMP_BETA_ENDPOINTS[0], RAMP_BETA_ENDPOINTS[1], n_layers)
    return gammas, betas
