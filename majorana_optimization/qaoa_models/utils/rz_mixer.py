import numpy as np
import pennylane as qml
import torch
from matchcake import MatchgateOperation
from matchcake.matchgate_parameter_sets import MatchgateStandardParams
from matchcake.typing import TensorLike
from matchcake.utils.torch_utils import to_tensor
from pennylane.operation import Operation
from pennylane.wires import Wires


class RzMixer(Operation):
    r"""The mixer layer of QAOA in the X basis, as one operation.

    .. math:: \prod_{i} R_{Z_{i}}(\beta_p) R_{Z_{i}}(\beta_p) = \exp{i\beta_p Z_i}
    """

    @staticmethod
    def compute_decomposition(*params, wires=None, **hyperparameters):
        wires = Wires(wires)
        theta = params[0]
        if len(wires) % 2 == 0:
            first_wires, last_wire = wires, None
        else:
            first_wires, last_wire = wires[:-1], wires[-1]
        gates = []
        for wire0, wire1 in zip(first_wires[0:-1:2], first_wires[1::2]):
            gates.append(
                MatchgateOperation(
                    MatchgateStandardParams(
                        a=qml.math.exp(-1j * theta),
                        w=1,
                        z=1,
                        d=qml.math.exp(1j * theta),
                    ),
                    wires=[wire0, wire1],
                    id=r"R_{Z}(\theta)⊗R_{Z}(\theta)",
                )
            )
        if last_wire is None:
            return gates
        gates.append(
            MatchgateOperation(
                MatchgateStandardParams(
                    a=qml.math.exp(-1j * theta / 2),
                    w=qml.math.exp(1j * theta / 2),
                    z=qml.math.exp(-1j * theta / 2),
                    d=qml.math.exp(1j * theta / 2),
                ),
                wires=[first_wires[-1], last_wire],
                id=r"I⊗R_{Z}(\theta)",
            )
        )
        return gates

    def __init__(
        self,
        theta: TensorLike,
        wires=None,
        id=None,
        **kwargs,
    ):
        super().__init__(
            to_tensor(theta),
            wires=wires,
            id=id,
            **kwargs,
        )

    @property
    def single_particle_transition_matrix(self):
        r"""The single-particle transition matrix of the mixer.

        .. math:: R = \begin{bmatrix} \cos(\theta) & \sin(\theta) & 0 & 0 & \dots \\ -\sin(\theta) & \cos(\theta) & 0 &
        0 & \dots \\ 0 & 0 & \cos(\theta) & \sin(\theta) & \dots \\ 0 & 0 & -\sin(\theta) & \cos(\theta) & \dots & & & &
        \ddots \\ \end{bmatrix}
        """
        theta = self.parameters[0]
        dim = 2 * len(self.wires)
        batch_size = 1 if self.batch_size is None else self.batch_size
        sptm = torch.zeros((batch_size, dim, dim), dtype=self.dtype, device=self.device)
        sptm[..., np.arange(dim), np.arange(dim)] = to_tensor(
            qml.math.cos(theta), dtype=self.dtype, device=self.device
        ).reshape(batch_size, -1)
        sptm[..., np.arange(0, dim, 2), np.arange(1, dim, 2)] = to_tensor(
            qml.math.sin(theta), dtype=self.dtype, device=self.device
        ).reshape(batch_size, -1)
        sptm[..., np.arange(1, dim, 2), np.arange(0, dim, 2)] = to_tensor(
            -qml.math.sin(theta), dtype=self.dtype, device=self.device
        ).reshape(batch_size, -1)
        if self.batch_size is None:
            sptm = sptm[0]
        return sptm

    @property
    def device(self):
        return self.parameters[0].device

    @property
    def dtype(self):
        return self.parameters[0].dtype

    @property
    def batch_size(self):
        shape = qml.math.shape(self.parameters[0])
        return shape[0] if len(shape) > 0 else None
