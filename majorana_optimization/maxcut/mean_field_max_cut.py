import torch


class MeanFieldMaxCut:
    """The mean-field energy of a Slater determinant for the MaxCut cost."""


    @staticmethod
    def wick_energy(adjacency: torch.Tensor, orbitals: torch.Tensor) -> torch.Tensor:
        """Mean-field ``<H_ZZ>`` of the Slater determinant with occupied orbitals ``orbitals``.

        :param adjacency: Dense symmetric weighted adjacency ``W``.
        :param orbitals: Occupied-orbital matrix ``C`` with orthonormal columns, shape ``(N, k)``.
        :return: The scalar mean-field energy ``<H_ZZ>``.
        :rtype: torch.Tensor
        """
        density = orbitals @ orbitals.T
        magnetisation = 1.0 - 2.0 * torch.diagonal(density)
        diagonal_term = magnetisation @ adjacency @ magnetisation
        if adjacency.requires_grad:
            raise ValueError(
                "wick_energy does not support a differentiable adjacency: the detach-linearisation that "
                "keeps `W * D` out of the autograd graph doubles the gradient of every linear factor, so "
                "d<H_ZZ>/dW would come back at twice its true value while the energy stayed bit-identical"
            )
        linear_term = (adjacency * density.detach() * density).sum()
        off_diagonal_term = 2.0 * linear_term - linear_term.detach()
        return 0.5 * (diagonal_term - 4.0 * off_diagonal_term)
