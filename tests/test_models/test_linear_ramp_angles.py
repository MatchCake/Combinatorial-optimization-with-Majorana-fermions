import numpy as np

from majorana_optimization.qaoa_models.utils.linear_ramp_angles import (
    RAMP_BETA_ENDPOINTS,
    RAMP_GAMMA_ENDPOINTS,
    linear_ramp_angles,
)
from tests.configs import ABSOLUTE_TOLERANCE


class TestLinearRampAngles:
    def test_endpoints_and_shape(self):
        for n_layers in (1, 2, 8, 30):
            gammas, betas = linear_ramp_angles(n_layers)
            assert gammas.shape == (n_layers,)
            assert betas.shape == (n_layers,)
            np.testing.assert_allclose(gammas[0], RAMP_GAMMA_ENDPOINTS[0], atol=ABSOLUTE_TOLERANCE)
            np.testing.assert_allclose(betas[0], RAMP_BETA_ENDPOINTS[0], atol=ABSOLUTE_TOLERANCE)
            if n_layers > 1:
                np.testing.assert_allclose(gammas[-1], RAMP_GAMMA_ENDPOINTS[1], atol=ABSOLUTE_TOLERANCE)
                np.testing.assert_allclose(betas[-1], RAMP_BETA_ENDPOINTS[1], atol=ABSOLUTE_TOLERANCE)

    def test_cost_angles_grow_and_mixer_angles_shrink(self):
        gammas, betas = linear_ramp_angles(16)
        assert np.all(np.diff(gammas) > 0.0)
        assert np.all(np.diff(betas) < 0.0)
