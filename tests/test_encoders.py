"""
Unit tests for MatCLIP encoders.

Tests that each encoder produces correct output shapes and that
the full model forward pass works end-to-end.
"""

import torch
import pytest


def test_xrd_encoder_shape():
    """XRD encoder should output (B, output_dim) from (B, num_points) input."""
    from matclip.encoders.xrd_encoder import XRDEncoder

    encoder = XRDEncoder(input_dim=512, output_dim=256)
    x = torch.randn(4, 512)  # batch of 4, 512-point XRD patterns
    out = encoder(x)
    assert out.shape == (4, 256), f"Expected (4, 256), got {out.shape}"


def test_xrd_encoder_different_batch_sizes():
    """XRD encoder should handle various batch sizes."""
    from matclip.encoders.xrd_encoder import XRDEncoder

    encoder = XRDEncoder(input_dim=512, output_dim=128)
    for bs in [1, 2, 8, 16]:
        x = torch.randn(bs, 512)
        out = encoder(x)
        assert out.shape == (bs, 128)


def test_crystal_encoder_shape():
    """Crystal encoder should output (B, hidden_dim) from a batch of graphs."""
    from matclip.encoders.crystal_encoder import CrystalGraphEncoder
    from torch_geometric.data import Data, Batch

    encoder = CrystalGraphEncoder(hidden_dim=256, num_conv_layers=2)

    # Create two simple crystal graphs
    graphs = []
    for _ in range(3):
        num_atoms = 8
        data = Data(
            x=torch.randint(1, 100, (num_atoms,)),  # atomic numbers
            edge_index=torch.randint(0, num_atoms, (2, 20)),
            edge_attr=torch.rand(20, 1),  # distances
            num_nodes=num_atoms,
        )
        graphs.append(data)

    batch = Batch.from_data_list(graphs)
    out = encoder(batch)
    assert out.shape == (3, 256), f"Expected (3, 256), got {out.shape}"


def test_gaussian_expansion():
    """Gaussian expansion should produce correct output dimensions."""
    from matclip.encoders.crystal_encoder import GaussianExpansion

    expansion = GaussianExpansion(dmin=0.0, dmax=8.0, num_gaussians=41)
    distances = torch.rand(10, 1) * 8  # 10 distances in [0, 8]
    out = expansion(distances)
    assert out.shape == (10, 41)


def test_infonce_loss():
    """InfoNCE loss should produce scalar loss and accuracy in [0, 1]."""
    from matclip.losses.contrastive import InfoNCELoss

    loss_fn = InfoNCELoss()
    emb_a = torch.randn(8, 256)
    emb_b = torch.randn(8, 256)
    emb_a = torch.nn.functional.normalize(emb_a, dim=-1)
    emb_b = torch.nn.functional.normalize(emb_b, dim=-1)
    temperature = torch.tensor(0.07)

    result = loss_fn(emb_a, emb_b, temperature)
    assert result["loss"].ndim == 0, "Loss should be scalar"
    assert 0.0 <= result["accuracy"].item() <= 1.0


def test_multimodal_loss():
    """Multi-modal loss should combine all pair losses."""
    from matclip.losses.contrastive import MultiModalContrastiveLoss

    loss_fn = MultiModalContrastiveLoss()
    B, D = 8, 256
    crystal = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    xrd = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    text = torch.nn.functional.normalize(torch.randn(B, D), dim=-1)
    temp = torch.tensor(0.07)

    result = loss_fn(crystal, xrd, text, temp)
    assert "loss_total" in result
    assert "loss_crystal_text" in result
    assert "loss_crystal_xrd" in result
    assert result["loss_total"].item() > 0


def test_retrieval_metrics():
    """Retrieval metrics should work with perfect and random embeddings."""
    from matclip.utils.metrics import RetrievalMetrics

    D = 128

    # Perfect retrieval: identical query and key
    emb = torch.nn.functional.normalize(torch.randn(50, D), dim=-1)
    metrics = RetrievalMetrics.compute_retrieval_metrics(emb, emb, k_values=[1, 5])
    assert metrics["recall@1"] == 1.0, "Perfect match should give Recall@1 = 1.0"
    assert metrics["mrr"] == 1.0, "Perfect match should give MRR = 1.0"


def test_projection_head():
    """Projection head should produce normalized outputs of correct dimension."""
    from matclip.encoders.matclip_model import ProjectionHead

    proj = ProjectionHead(input_dim=768, hidden_dim=512, output_dim=256, normalize=True)
    x = torch.randn(4, 768)
    out = proj(x)
    assert out.shape == (4, 256)

    # Check L2 normalization
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5), "Output should be L2-normalized"


def test_text_builder():
    """Text builder should produce non-empty descriptions."""
    from matclip.data.text_builder import TextDescriptionBuilder

    builder = TextDescriptionBuilder()
    material = {
        "formula": "Si",
        "crystal_system": "cubic",
        "space_group": "Fd-3m",
        "band_gap": 1.12,
        "is_metal": False,
        "is_magnetic": False,
        "formation_energy": 0.0,
        "is_stable": True,
        "density": 2.33,
        "nsites": 2,
        "elements": ["Si"],
        "nelements": 1,
    }
    desc = builder.build_description(material)
    assert len(desc) > 50, "Description should be detailed"
    assert "Si" in desc
    assert "cubic" in desc
    assert "1.12" in desc


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
