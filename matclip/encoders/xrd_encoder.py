"""
XRD Pattern Encoder

1D convolutional encoder for X-ray diffraction patterns.
Treats the discretized XRD signal as a 1D "image" and extracts
hierarchical features using a ResNet-style architecture.
"""

import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    """1D Residual block with two convolutions and skip connection."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Skip connection with projection if dimensions change
        self.skip = nn.Identity()
        if in_channels != out_channels or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class XRDEncoder(nn.Module):
    """
    1D ResNet encoder for XRD patterns.

    Architecture:
        Input (B, 512) → Conv stem → ResBlock × N → Global Avg Pool → Output (B, hidden_dim)
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dims: list[int] = None,
        kernel_sizes: list[int] = None,
        pool_sizes: list[int] = None,
        output_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [64, 128, 256]
        if kernel_sizes is None:
            kernel_sizes = [7, 5, 3]
        if pool_sizes is None:
            pool_sizes = [2, 2, 2]

        self.output_dim = output_dim

        # Initial convolution stem
        self.stem = nn.Sequential(
            nn.Conv1d(1, hidden_dims[0], kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )

        # Residual blocks with progressive downsampling
        layers = []
        in_channels = hidden_dims[0]
        for dim, ks, ps in zip(hidden_dims, kernel_sizes, pool_sizes):
            layers.append(ResBlock1D(in_channels, dim, kernel_size=ks))
            layers.append(ResBlock1D(dim, dim, kernel_size=ks))
            if ps > 1:
                layers.append(nn.MaxPool1d(ps))
            in_channels = dim

        self.res_layers = nn.Sequential(*layers)

        # Global average pooling + output projection
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[-1], output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=True),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode XRD patterns.

        Args:
            x: (B, num_points) tensor of XRD intensities.

        Returns:
            (B, output_dim) tensor of XRD embeddings.
        """
        # Add channel dimension: (B, num_points) → (B, 1, num_points)
        x = x.unsqueeze(1)

        x = self.stem(x)
        x = self.res_layers(x)
        x = self.head(x)

        return x
