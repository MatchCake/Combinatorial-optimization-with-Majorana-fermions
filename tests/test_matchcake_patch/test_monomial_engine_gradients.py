from typing import Tuple

import numpy as np
import pytest

pytest.importorskip("matchcake")

import pennylane as qml  # noqa: E402
import torch  # noqa: E402
import torch_pfaffian  # noqa: E402

from majorana_optimization.graphs import DenseGraphInstance  # noqa: E402
from majorana_optimization.matchcake_patch import (  # noqa: E402
    LongRangeRxx,
    SwapAugmentedFermionicDevicePatch,
)
from majorana_optimization.matchcake_patch.complex_pfaffian import (  # noqa: E402
    signed_pfaffian_complex,
)
from majorana_optimization.models import GammaQaoa  # noqa: E402
from tests.configs import FINITE_DIFFERENCE_TOLERANCE  # noqa: E402


class TestMonomialEngineGradients:
    @staticmethod
    def _z0_expectation(theta: "torch.Tensor") -> Tuple["torch.Tensor", SwapAugmentedFermionicDevicePatch]:
        """``<Z_0>`` after a single long-range rotation on a basis state, forcing the masked-pair path."""
        n = 4
        ops = [qml.BasisState(np.array([0, 1, 0, 1]), wires=range(n)), LongRangeRxx(theta, wires=[0, 2])]
        device = SwapAugmentedFermionicDevicePatch(wires=n, r_dtype=torch.float64, c_dtype=torch.complex128)
        device.execute_generator(iter(ops), reset=True, apply=True, n_ops=len(ops))
        energy = qml.math.real(device.exact_expval(qml.Z(0)))
        return energy, device

    def test_angle_gradient_matches_finite_differences_on_the_masked_path(self):
        theta = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
        energy, device = self._z0_expectation(theta)
        assert device.branch_state.string_pair_mask.any()
        gradient = float(torch.autograd.grad(energy, theta)[0])

        step = 1e-6
        plus, _ = self._z0_expectation(torch.tensor(0.4 + step, dtype=torch.float64))
        minus, _ = self._z0_expectation(torch.tensor(0.4 - step, dtype=torch.float64))
        finite_difference = (float(plus) - float(minus)) / (2 * step)
        np.testing.assert_allclose(gradient, finite_difference, atol=FINITE_DIFFERENCE_TOLERANCE)

    @staticmethod
    def _model_energy(gamma: np.ndarray, beta: np.ndarray, with_gradient: bool) -> Tuple[float, np.ndarray]:
        """The optimization energy of a small dense instance at the given angles, and its gradient when asked.

        :param gamma: the cost angles.
        :param beta: the mixer angles.
        :param with_gradient: also return the autograd gradient with respect to ``gamma`` and ``beta``.
        :return: the energy and the concatenated gradient (empty when not asked).
        :rtype: Tuple[float, np.ndarray]
        """
        model = GammaQaoa(chi_threshold=8, n_layers=2, n_iterations=1, random_state=0)
        model._set_parameters(torch.as_tensor(DenseGraphInstance(n_nodes=6, seed=3).adjacency, dtype=torch.float64))
        model.gamma_ = torch.nn.Parameter(torch.as_tensor(gamma, dtype=torch.float64))
        model.beta_ = torch.nn.Parameter(torch.as_tensor(beta, dtype=torch.float64))
        if not with_gradient:
            with torch.no_grad():
                return float(model()), np.zeros(0)
        energy = model()
        gradients = torch.autograd.grad(energy, [model.gamma_, model.beta_])
        return float(energy.detach()), torch.cat([gradient.reshape(-1) for gradient in gradients]).numpy()

    @pytest.mark.parametrize(
        "beta",
        [
            [0.3, 0.2],
            [0.0, 0.0],
        ],
    )
    def test_the_energy_gradient_matches_finite_differences_of_the_energy(self, beta):
        """The default CPU path (one Pfaffian per sandwich), at generic and at mixer-free angles."""
        gamma, beta = np.array([0.4, 0.7]), np.array(beta)
        _, gradient = self._model_energy(gamma, beta, with_gradient=True)
        step, finite = 1e-6, []
        for index in range(2):
            for vector, other, first in ((gamma, beta, True), (beta, gamma, False)):
                plus, minus = vector.copy(), vector.copy()
                plus[index] += step
                minus[index] -= step
                high = self._model_energy(plus, other, False)[0] if first else self._model_energy(other, plus, False)[0]
                low = (
                    self._model_energy(minus, other, False)[0] if first else self._model_energy(other, minus, False)[0]
                )
                finite.append((first, index, (high - low) / (2 * step)))
        ordered = [value for first, _, value in sorted(finite, key=lambda item: (not item[0], item[1]))]
        np.testing.assert_allclose(gradient, np.array(ordered), atol=FINITE_DIFFERENCE_TOLERANCE)

    def test_the_pfaffian_wrapper_keeps_a_complex_upstream_gradient_on_an_all_real_result(self):
        generator = torch.Generator().manual_seed(0)
        matrix = torch.randn(6, 6, dtype=torch.complex128, generator=generator)
        matrix[0, :] = 0.0
        matrix[:, 0] = 0.0
        weight = 0.7 - 0.4j

        def gradient(pfaffian) -> np.ndarray:
            leaf = matrix.clone().requires_grad_(True)
            upper = torch.triu(leaf, diagonal=1)
            value = pfaffian((upper - upper.transpose(-1, -2))[None])[0]
            return torch.autograd.grad(torch.real(weight * value), [leaf])[0].numpy()

        np.testing.assert_allclose(
            gradient(signed_pfaffian_complex),
            gradient(lambda skew: torch_pfaffian.pfaffian(skew, sign=True)),
            atol=1e-10,
        )
