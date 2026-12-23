from functools import cached_property

import numpy as np
from matchcake.typing import TensorLike
from matchcake.utils.torch_utils import to_numpy


class ExactMaxCut:
    def __init__(self, adjacency_matrix: TensorLike):
        self.adjacency_matrix = np.asarray(to_numpy(adjacency_matrix))

    def run(self):
        n_nodes = self.adjacency_matrix.shape[0]
        binary_matrix = (np.bitwise_and(np.arange(2**n_nodes)[:, None], 2 ** np.arange(n_nodes)) > 0).astype(int)[
            :, ::-1
        ]
        mask_tensor = np.bitwise_xor(binary_matrix[..., :, None], binary_matrix[..., None, :])
        cuts = np.einsum("kij,ij->k", mask_tensor, self.adjacency_matrix) / 2
        max_cut_idx = np.argmax(cuts)
        return binary_matrix[max_cut_idx], cuts[max_cut_idx]

    @cached_property
    def output(self):
        return self.run()

    @property
    def max_cut_state(self):
        return self.output[0]

    @property
    def max_cut(self):
        return self.output[1]
