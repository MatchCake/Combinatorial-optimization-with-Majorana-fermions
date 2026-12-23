import torch

from majorana_optimization.orbital_sptm import orthonormal_orbitals
from tests.configs import UNIT_NORM_TOLERANCE


class TestOrbitalSptm:
    def test_orthonormal_orbitals_are_orthogonal(self):
        torch.manual_seed(0)
        orbitals = orthonormal_orbitals(torch.randn(6, 6, dtype=torch.float64))
        identity = torch.eye(6, dtype=torch.float64)
        assert torch.allclose(orbitals @ orbitals.T, identity, atol=UNIT_NORM_TOLERANCE)

    def test_orbital_pipeline_is_differentiable(self):
        parameter = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
        orthonormal_orbitals(parameter).pow(2).sum().backward()
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
