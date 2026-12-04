import torch
from torch import nn
from dataclasses import dataclass


@dataclass
class NetworkDimensions:

    input_dim: int
    hidden_dim: int
    output_dim: int
    num_hidden: int


class MLP(nn.Module):
    """Fully connected Multi-layer Perceptron with tanh activation and Xavier unifrom initialisation."""

    def __init__(self, nd: NetworkDimensions) -> None:

        super().__init__()

        self.layers = nn.ModuleList([
            nn.Linear(nd.input_dim, nd.hidden_dim) 
            + nn.Linear(nd.hidden_dim, nd.hidden_dim) for _ in range(nd.num_hidden) 
            + nn.Linear(nd.hidden_dim, nd.output_dim)
            ])

        self.__initialise()

    def __initialise(self) -> None:
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain('tanh'))
            nn.init.zeros_(layer.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model."""
        for layer in self.layers[:-1]:
            z = torch.tanh(layer(z))
        return self.layers[-1](z)

