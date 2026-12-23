from typing import Optional

import torch

from .torch_maxcut import TorchMaxcutModel


class MatchgateQaoaMaxcutModel(TorchMaxcutModel):
    MODEL_NAME = "gammaQAOA-truncation"
    DEFAULT_N_LAYERS = 30
    DEFAULT_OPTIMIZER = "Adam"

    def __init__(
        self,
        n_layers: int = DEFAULT_N_LAYERS,
        n_shots: int = TorchMaxcutModel.DEFAULT_N_SHOTS,
        random_state: int = TorchMaxcutModel.DEFAULT_RANDOM_STATE,
        optimizer: str = DEFAULT_OPTIMIZER,
        learning_rate: float = TorchMaxcutModel.DEFAULT_LEARNING_RATE,
        n_iterations: int = TorchMaxcutModel.DEFAULT_N_ITERATIONS,
        **kwargs,
    ):
        super().__init__(
            n_shots=n_shots,
            random_state=random_state,
            optimizer=optimizer,
            learning_rate=learning_rate,
            n_iterations=n_iterations,
            **kwargs,
        )
        self.n_layers = n_layers
        self.gamma_: Optional[torch.nn.Parameter] = None
        self.beta_: Optional[torch.nn.Parameter] = None
