import torch

def orthonormal_orbitals(orbital_parameter: torch.Tensor) -> torch.Tensor:
    """Map a raw real ``N x N`` parameter to an orthogonal orbital matrix via thin QR (Stiefel, expm-free).

    :param orbital_parameter: The real ``N x N`` optimisation parameter.
    :return: An orthogonal ``N x N`` orbital matrix (orthonormal columns).
    :rtype: torch.Tensor
    """
    return torch.linalg.qr(orbital_parameter, mode="reduced").Q
