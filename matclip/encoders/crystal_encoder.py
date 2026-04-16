"""
Crystal Graph Encoder (CGCNN-style)

Encodes crystal structures as graphs using message-passing neural networks.
Based on the Crystal Graph Convolutional Neural Network (CGCNN) architecture
from Xie & Grossman, PRL 2018.

Nodes = atoms (features: learned element embedding)
Edges = bonds within cutoff (features: Gaussian-expanded interatomic distance)
"""

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.data import Data, Batch


class GaussianExpansion(nn.Module):
    """Expand interatomic distances using Gaussian basis functions."""

    def __init__(self, dmin: float = 0.0, dmax: float = 8.0, num_gaussians: int = 41):
        super().__init__()
        self.dmin = dmin
        self.dmax = dmax
        offset = torch.linspace(dmin, dmax, num_gaussians)
        self.register_buffer("offset", offset)
        self.gamma = 1.0 / (offset[1] - offset[0]).item()

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Args:
            distances: (E, 1) tensor of interatomic distances

        Returns:
            (E, num_gaussians) tensor of expanded distances
        """
        return torch.exp(-self.gamma * (distances - self.offset) ** 2)


class CGCNNConv(MessagePassing):
    """
    CGCNN-style convolution layer.

    Message: sigmoid(W_f * [x_i, x_j, e_ij] + b_f) * softplus(W_s * [x_i, x_j, e_ij] + b_s)
    Update: x_i + BatchNorm(aggregated_messages)
    """

    def __init__(self, atom_dim: int, edge_dim: int):
        super().__init__(aggr="add", node_dim=0)
        self.atom_dim = atom_dim

        # Filter and core networks
        self.fc_full = nn.Linear(2 * atom_dim + edge_dim, 2 * atom_dim)
        self.bn1 = nn.BatchNorm1d(2 * atom_dim)
        self.bn2 = nn.BatchNorm1d(atom_dim)
        self.softplus = nn.Softplus()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        out = self.bn2(out)
        return x + out  # Residual connection

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x_i, x_j, edge_attr], dim=-1)
        z = self.fc_full(z)
        z = self.bn1(z)

        # Split into filter and core
        filter_gate, core = z.chunk(2, dim=-1)
        return self.sigmoid(filter_gate) * self.softplus(core)


class CrystalGraphEncoder(nn.Module):
    """
    Full crystal structure encoder.

    Architecture:
        Element Embedding → CGCNN Conv × N → Global Pooling → Output
    """

    def __init__(
        self,
        atom_feature_dim: int = 92,
        edge_feature_dim: int = 41,
        hidden_dim: int = 256,
        num_conv_layers: int = 4,
        num_gaussian: int = 41,
        cutoff: float = 8.0,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Atom embedding: atomic number → dense vector
        # 119 = max atomic number (Oganesson) + 1
        self.atom_embedding = nn.Embedding(119, hidden_dim)

        # Gaussian distance expansion for edge features
        self.distance_expansion = GaussianExpansion(
            dmin=0.0, dmax=cutoff, num_gaussians=num_gaussian
        )

        # CGCNN convolutional layers
        self.convs = nn.ModuleList([
            CGCNNConv(atom_dim=hidden_dim, edge_dim=num_gaussian)
            for _ in range(num_conv_layers)
        ])

        # Output MLP
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, data: Data) -> torch.Tensor:
        """
        Encode a batch of crystal graphs.

        Args:
            data: PyG Batch object with x (atomic numbers), edge_index, edge_attr (distances).

        Returns:
            (B, hidden_dim) tensor of crystal embeddings.
        """
        # Embed atoms
        x = self.atom_embedding(data.x)

        # Expand edge distances to Gaussian features
        edge_attr = self.distance_expansion(data.edge_attr)

        # Message passing
        for conv in self.convs:
            x = conv(x, data.edge_index, edge_attr)

        # Global mean pooling over atoms → one vector per crystal
        x = global_mean_pool(x, data.batch)

        # Output projection
        x = self.output_mlp(x)

        return x
