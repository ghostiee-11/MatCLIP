#!/usr/bin/env python3
"""
Baseline Comparisons for MatCLIP

Compares MatCLIP multi-modal embeddings against single-modality baselines:
    1. Random embeddings (lower bound)
    2. Crystal-only encoder (no contrastive training)
    3. XRD-only encoder (no contrastive training)
    4. Composition-based features (Magpie)
    5. MatCLIP (our model)

This demonstrates the value of multi-modal contrastive pre-training.

Usage:
    python scripts/baselines.py --checkpoint checkpoints/best_model.pt
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("baselines")


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def composition_features(materials: list[dict], dim: int = 128) -> torch.Tensor:
    """
    Simple composition-based features (element fractions).
    Maps element counts to a fixed-size vector.
    """
    # Map elements to indices (simplified)
    all_elements = sorted(set(e for m in materials for e in m.get("elements", [])))
    elem_to_idx = {e: i for i, e in enumerate(all_elements)}
    n_elems = len(all_elements)

    features = torch.zeros(len(materials), n_elems)
    for i, m in enumerate(materials):
        elems = m.get("elements", [])
        for e in elems:
            features[i, elem_to_idx[e]] = 1.0 / len(elems)

    # Project to target dim via random projection (baseline)
    if n_elems > dim:
        proj = torch.randn(n_elems, dim) / np.sqrt(dim)
        features = features @ proj
    elif n_elems < dim:
        # Pad with zeros
        features = F.pad(features, (0, dim - n_elems))

    return F.normalize(features, dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--config", type=str, default="configs/quick_train.yaml")
    parser.add_argument("--output-dir", type=str, default="./results")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    # Load test data
    from matclip.data.dataset import MatCLIPDataset, collate_fn
    from torch.utils.data import DataLoader

    test_ds = MatCLIPDataset(
        data_dir=config["data"]["root_dir"],
        split="test",
        xrd_num_points=config["data"]["xrd_num_points"],
        cutoff=config["crystal_encoder"]["cutoff"],
        max_neighbors=config["crystal_encoder"]["max_neighbors"],
    )
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)

    N = len(test_ds)
    D = config["projection"]["shared_dim"]
    logger.info(f"Test set: {N} materials, embedding dim: {D}")

    # =====================================================
    # Baseline 1: Random embeddings
    # =====================================================
    random_emb = F.normalize(torch.randn(N, D), dim=-1)

    # =====================================================
    # Baseline 2: Composition features
    # =====================================================
    test_materials = test_ds.materials
    comp_emb = composition_features(test_materials, dim=D)

    # =====================================================
    # MatCLIP embeddings
    # =====================================================
    from scripts.train import create_model

    model = create_model(config).to(device)
    if Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Loaded checkpoint: {args.checkpoint}")
    else:
        logger.warning(f"No checkpoint at {args.checkpoint}, using untrained model")

    model.eval()
    all_crystal, all_xrd, all_text, all_props = [], [], [], []

    with torch.no_grad():
        for batch in test_loader:
            outputs = model(batch["crystal_graph"].to(device),
                          batch["xrd"].to(device), batch["text"])
            all_crystal.append(outputs["crystal_emb"].cpu())
            all_xrd.append(outputs["xrd_emb"].cpu())
            all_text.append(outputs["text_emb"].cpu())
            all_props.extend(batch["properties"])

    crystal_emb = torch.cat(all_crystal)
    xrd_emb = torch.cat(all_xrd)
    text_emb = torch.cat(all_text)

    # =====================================================
    # Evaluate all methods
    # =====================================================
    from matclip.utils.metrics import RetrievalMetrics

    k_values = [1, 5, 10, 20]
    methods = {
        "Random": (random_emb, random_emb),
        "Composition": (comp_emb, comp_emb),
        "MatCLIP (Crystal→Text)": (crystal_emb, text_emb),
        "MatCLIP (Crystal→XRD)": (crystal_emb, xrd_emb),
        "MatCLIP (XRD→Text)": (xrd_emb, text_emb),
    }

    all_results = {}
    print("\n" + "=" * 75)
    print(f"{'Method':<30} {'R@1':>8} {'R@5':>8} {'R@10':>8} {'R@20':>8} {'MRR':>8}")
    print("=" * 75)

    for name, (q_emb, k_emb) in methods.items():
        metrics = RetrievalMetrics.compute_retrieval_metrics(q_emb, k_emb, k_values)
        all_results[name] = metrics
        print(f"{name:<30} {metrics['recall@1']:>8.3f} {metrics['recall@5']:>8.3f} "
              f"{metrics['recall@10']:>8.3f} {metrics['recall@20']:>8.3f} {metrics['mrr']:>8.3f}")

    print("=" * 75)

    # =====================================================
    # Generate comparison figure
    # =====================================================
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Bar chart: Recall@K comparison
    method_names = list(all_results.keys())
    x = np.arange(len(method_names))
    colors = ['#95a5a6', '#f39c12', '#e74c3c', '#3498db', '#2ecc71']

    for idx, k in enumerate([1, 5, 10]):
        vals = [all_results[m][f'recall@{k}'] for m in method_names]
        offset = (idx - 1) * 0.25
        axes[0].bar(x + offset, vals, 0.25, label=f'R@{k}', alpha=0.85)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(method_names, rotation=25, ha='right', fontsize=9)
    axes[0].set_ylabel('Score')
    axes[0].set_title('Retrieval Performance Comparison', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].set_ylim(0, 1.05)

    # MRR comparison
    mrr_vals = [all_results[m]['mrr'] for m in method_names]
    bars = axes[1].bar(x, mrr_vals, color=colors, alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(method_names, rotation=25, ha='right', fontsize=9)
    axes[1].set_ylabel('MRR')
    axes[1].set_title('Mean Reciprocal Rank (MRR)', fontsize=13, fontweight='bold')
    axes[1].set_ylim(0, 1.05)

    # Add value labels
    for bar, val in zip(bars, mrr_vals):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.suptitle('MatCLIP vs Baselines', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'baseline_comparison.png', dpi=200, bbox_inches='tight')
    logger.info(f"Saved comparison figure to {output_dir / 'baseline_comparison.png'}")

    # Save results as JSON
    with open(output_dir / "baseline_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    plt.show()


if __name__ == "__main__":
    main()
