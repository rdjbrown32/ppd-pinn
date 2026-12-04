from torch import nn
import torch.nn.functional as f
from pinn.neural_networks.mlp import MLP, NetworkDimensions


class InversePinn(nn.Module):
    """Generalised inverse PINN to solve for absorption (alpha)."""

    def __init__(self, intensity_nd: NetworkDimensions, absorption_nd: NetworkDimensions) -> None:
        super().__init__()

        self.intensity_network = MLP(intensity_nd)
        self.absorption_network = MLP(absorption_nd)

        def intensity(self, x):
            return self.intensity_network(x)

        def absorption(self, x):
            return f.softplus(self.absorption_network(x))