"""
MatCLIP: Multi-Modal Contrastive Learning for Materials Science

The unified model that ties together all three encoders (crystal, XRD, text)
with projection heads into a shared embedding space.

Inspired by CLIP (Radford et al., 2021) and ImageBind (Girdhar et al., 2023).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .crystal_encoder import CrystalGraphEncoder
from .xrd_encoder import XRDEncoder
from .text_encoder import TextEncoder


class ProjectionHead(nn.Module):
    """
    MLP projection head that maps encoder outputs to the shared embedding space.

    Each modality gets its own projection head, but they all output vectors
    in the same d-dimensional space where contrastive learning happens.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        output_dim: int = 256,
        num_layers: int = 2,
        normalize: bool = True,
    ):
        super().__init__()
        self.normalize = normalize

        layers = []
        current_dim = input_dim
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
            ])
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        if self.normalize:
            x = F.normalize(x, p=2, dim=-1)
        return x


class MatCLIPModel(nn.Module):
    """
    MatCLIP: Multi-Modal Contrastive Model for Materials Science.

    Encodes crystal structures, XRD patterns, and text descriptions into
    a shared embedding space using modality-specific encoders + projection heads.

    Training uses InfoNCE contrastive loss between modality pairs:
        - Crystal ↔ Text
        - Crystal ↔ XRD
        - (Optional) XRD ↔ Text
    """

    def __init__(
        self,
        # Crystal encoder params
        atom_feature_dim: int = 92,
        edge_feature_dim: int = 41,
        crystal_hidden_dim: int = 256,
        num_conv_layers: int = 4,
        num_gaussian: int = 41,
        cutoff: float = 8.0,
        # XRD encoder params
        xrd_input_dim: int = 512,
        xrd_hidden_dims: list[int] = None,
        xrd_output_dim: int = 256,
        # Text encoder params
        text_model_name: str = "m3rg-iitd/matscibert",
        text_freeze_layers: int = 8,
        # Projection params
        shared_dim: int = 256,
        projection_hidden_dim: int = 512,
        projection_layers: int = 2,
        normalize_embeddings: bool = True,
        # Temperature
        learnable_temperature: bool = True,
        initial_temperature: float = 0.07,
    ):
        super().__init__()

        # --- Modality Encoders ---
        self.crystal_encoder = CrystalGraphEncoder(
            atom_feature_dim=atom_feature_dim,
            edge_feature_dim=edge_feature_dim,
            hidden_dim=crystal_hidden_dim,
            num_conv_layers=num_conv_layers,
            num_gaussian=num_gaussian,
            cutoff=cutoff,
        )

        self.xrd_encoder = XRDEncoder(
            input_dim=xrd_input_dim,
            hidden_dims=xrd_hidden_dims,
            output_dim=xrd_output_dim,
        )

        self.text_encoder = TextEncoder(
            model_name=text_model_name,
            freeze_layers=text_freeze_layers,
        )

        # --- Projection Heads ---
        self.crystal_projection = ProjectionHead(
            input_dim=crystal_hidden_dim,
            hidden_dim=projection_hidden_dim,
            output_dim=shared_dim,
            num_layers=projection_layers,
            normalize=normalize_embeddings,
        )

        self.xrd_projection = ProjectionHead(
            input_dim=xrd_output_dim,
            hidden_dim=projection_hidden_dim,
            output_dim=shared_dim,
            num_layers=projection_layers,
            normalize=normalize_embeddings,
        )

        self.text_projection = ProjectionHead(
            input_dim=self.text_encoder.output_dim,  # 768 for BERT-base
            hidden_dim=projection_hidden_dim,
            output_dim=shared_dim,
            num_layers=projection_layers,
            normalize=normalize_embeddings,
        )

        # --- Learnable Temperature ---
        if learnable_temperature:
            # Log-parameterized temperature (CLIP-style)
            self.log_temperature = nn.Parameter(
                torch.tensor(initial_temperature).log()
            )
        else:
            self.register_buffer(
                "log_temperature", torch.tensor(initial_temperature).log()
            )

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def encode_crystal(self, crystal_data) -> torch.Tensor:
        """Encode crystal structures → shared embedding space."""
        h = self.crystal_encoder(crystal_data)
        return self.crystal_projection(h)

    def encode_xrd(self, xrd: torch.Tensor) -> torch.Tensor:
        """Encode XRD patterns → shared embedding space."""
        h = self.xrd_encoder(xrd)
        return self.xrd_projection(h)

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """Encode text descriptions → shared embedding space."""
        h = self.text_encoder(texts)
        return self.text_projection(h)

    def forward(self, crystal_data, xrd: torch.Tensor, texts: list[str]) -> dict[str, torch.Tensor]:
        """
        Forward pass: encode all modalities into the shared space.

        Args:
            crystal_data: PyG Batch of crystal graphs.
            xrd: (B, num_points) tensor of XRD patterns.
            texts: List of B text description strings.

        Returns:
            Dictionary with:
                - "crystal_emb": (B, shared_dim)
                - "xrd_emb": (B, shared_dim)
                - "text_emb": (B, shared_dim)
                - "temperature": scalar
        """
        crystal_emb = self.encode_crystal(crystal_data)
        xrd_emb = self.encode_xrd(xrd)
        text_emb = self.encode_text(texts)

        return {
            "crystal_emb": crystal_emb,
            "xrd_emb": xrd_emb,
            "text_emb": text_emb,
            "temperature": self.temperature,
        }

    def get_similarity_matrix(self, emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
        """
        Compute scaled cosine similarity matrix between two sets of embeddings.

        Args:
            emb_a: (B, D) normalized embeddings.
            emb_b: (B, D) normalized embeddings.

        Returns:
            (B, B) similarity matrix scaled by temperature.
        """
        return (emb_a @ emb_b.T) / self.temperature
