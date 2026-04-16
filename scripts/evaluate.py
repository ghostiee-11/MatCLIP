#!/usr/bin/env python3
"""
MatCLIP Evaluation Script

Comprehensive evaluation of a trained MatCLIP model:
    1. Cross-modal retrieval (Crystal↔Text, Crystal↔XRD)
    2. Zero-shot classification (metal/insulator, crystal system)
    3. Embedding space visualization (t-SNE, UMAP)
    4. Alignment and uniformity metrics

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --config configs/default.yaml
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("evaluate")


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Evaluate MatCLIP")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default="./results")
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    from scripts.train import create_model
    model = create_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    logger.info(f"Loaded model from {args.checkpoint} (epoch {checkpoint.get('epoch', '?')})")

    # Load data
    from matclip.data.dataset import MatCLIPDataset, collate_fn
    from torch.utils.data import DataLoader

    dataset = MatCLIPDataset(
        data_dir=config["data"]["root_dir"],
        split=args.split,
        xrd_num_points=config["data"]["xrd_num_points"],
        cutoff=config["crystal_encoder"]["cutoff"],
        max_neighbors=config["crystal_encoder"]["max_neighbors"],
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        collate_fn=collate_fn,
    )

    # Encode all samples
    logger.info("Encoding all samples...")
    all_crystal_emb, all_xrd_emb, all_text_emb = [], [], []
    all_properties = []

    with torch.no_grad():
        for batch in dataloader:
            crystal_data = batch["crystal_graph"].to(device)
            xrd = batch["xrd"].to(device)
            texts = batch["text"]

            outputs = model(crystal_data, xrd, texts)
            all_crystal_emb.append(outputs["crystal_emb"].cpu())
            all_xrd_emb.append(outputs["xrd_emb"].cpu())
            all_text_emb.append(outputs["text_emb"].cpu())
            all_properties.extend(batch["properties"])

    crystal_emb = torch.cat(all_crystal_emb)
    xrd_emb = torch.cat(all_xrd_emb)
    text_emb = torch.cat(all_text_emb)
    logger.info(f"Encoded {len(crystal_emb)} samples")

    # === 1. RETRIEVAL METRICS ===
    logger.info("\n" + "=" * 60)
    logger.info("RETRIEVAL METRICS")
    logger.info("=" * 60)

    from matclip.utils.metrics import RetrievalMetrics

    k_values = config["evaluation"]["retrieval_k"]

    # Crystal → Text retrieval
    ct_metrics = RetrievalMetrics.compute_retrieval_metrics(crystal_emb, text_emb, k_values)
    logger.info("Crystal → Text Retrieval:")
    for k, v in ct_metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    # Crystal → XRD retrieval
    cx_metrics = RetrievalMetrics.compute_retrieval_metrics(crystal_emb, xrd_emb, k_values)
    logger.info("Crystal → XRD Retrieval:")
    for k, v in cx_metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    # XRD → Text retrieval
    xt_metrics = RetrievalMetrics.compute_retrieval_metrics(xrd_emb, text_emb, k_values)
    logger.info("XRD → Text Retrieval:")
    for k, v in xt_metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    # === 2. ALIGNMENT & UNIFORMITY ===
    logger.info("\n" + "=" * 60)
    logger.info("ALIGNMENT & UNIFORMITY")
    logger.info("=" * 60)

    au_ct = RetrievalMetrics.compute_alignment_uniformity(crystal_emb, text_emb)
    au_cx = RetrievalMetrics.compute_alignment_uniformity(crystal_emb, xrd_emb)
    logger.info(f"Crystal-Text: alignment={au_ct['alignment']:.4f}, uniformity_a={au_ct['uniformity_a']:.4f}")
    logger.info(f"Crystal-XRD:  alignment={au_cx['alignment']:.4f}, uniformity_a={au_cx['uniformity_a']:.4f}")

    # === 3. ZERO-SHOT CLASSIFICATION ===
    logger.info("\n" + "=" * 60)
    logger.info("ZERO-SHOT CLASSIFICATION")
    logger.info("=" * 60)

    # Metal vs Non-metal classification
    metal_labels = []
    valid_mask = []
    for prop in all_properties:
        if prop.get("is_metal") is not None:
            metal_labels.append(1 if prop["is_metal"] else 0)
            valid_mask.append(True)
        else:
            metal_labels.append(0)
            valid_mask.append(False)

    valid_mask = torch.tensor(valid_mask)
    if valid_mask.sum() > 0:
        metal_labels = torch.tensor(metal_labels)[valid_mask]
        valid_crystal_emb = crystal_emb[valid_mask]

        # Create text prompts for each class
        class_texts = [
            "This material is an insulator or semiconductor with a band gap.",
            "This material is a metal with no band gap and high electrical conductivity.",
        ]
        with torch.no_grad():
            class_text_emb = model.encode_text(class_texts).cpu()

        zs_results = RetrievalMetrics.zero_shot_classification(
            valid_crystal_emb, class_text_emb, metal_labels
        )
        logger.info(f"Metal/Non-metal zero-shot accuracy: {zs_results['accuracy']:.4f}")
        logger.info(f"Metal/Non-metal macro F1: {zs_results['macro_f1']:.4f}")

    # Crystal system classification
    system_map = {}
    system_labels = []
    system_valid = []
    for prop in all_properties:
        cs = prop.get("crystal_system")
        if cs and cs != "unknown":
            if cs not in system_map:
                system_map[cs] = len(system_map)
            system_labels.append(system_map[cs])
            system_valid.append(True)
        else:
            system_labels.append(0)
            system_valid.append(False)

    system_valid = torch.tensor(system_valid)
    if system_valid.sum() > 10:
        system_labels = torch.tensor(system_labels)[system_valid]
        valid_crystal_emb = crystal_emb[system_valid]

        system_texts = [
            f"This material has a {name} crystal system."
            for name in system_map.keys()
        ]
        with torch.no_grad():
            system_text_emb = model.encode_text(system_texts).cpu()

        zs_system = RetrievalMetrics.zero_shot_classification(
            valid_crystal_emb, system_text_emb, system_labels
        )
        logger.info(f"Crystal system zero-shot accuracy: {zs_system['accuracy']:.4f}")
        logger.info(f"Crystal system macro F1: {zs_system['macro_f1']:.4f}")
        for name, acc in zip(system_map.keys(), zs_system["per_class_accuracy"]):
            logger.info(f"  {name}: {acc:.4f}")

    # === 4. EMBEDDING VISUALIZATION ===
    logger.info("\n" + "=" * 60)
    logger.info("EMBEDDING VISUALIZATION")
    logger.info("=" * 60)

    from matclip.utils.visualization import EmbeddingVisualizer

    # Prepare labels for visualization
    crystal_systems = np.array([
        prop.get("crystal_system", "unknown") for prop in all_properties
    ])

    # t-SNE of crystal embeddings colored by crystal system
    EmbeddingVisualizer.plot_tsne(
        crystal_emb.numpy(),
        crystal_systems,
        title="Crystal Embeddings by Crystal System (t-SNE)",
        save_path=str(output_dir / "tsne_crystal_by_system.png"),
        perplexity=config["evaluation"]["tsne_perplexity"],
    )
    logger.info(f"Saved t-SNE plot to {output_dir / 'tsne_crystal_by_system.png'}")

    # Combined multi-modal t-SNE
    N = len(crystal_emb)
    combined_emb = torch.cat([crystal_emb, xrd_emb, text_emb]).numpy()
    combined_labels = np.concatenate([crystal_systems, crystal_systems, crystal_systems])
    modality_ids = np.array([0] * N + [1] * N + [2] * N)

    EmbeddingVisualizer.plot_tsne(
        combined_emb,
        combined_labels,
        modality_ids=modality_ids,
        modality_names=["Crystal", "XRD", "Text"],
        title="Multi-Modal Embedding Space (t-SNE)",
        save_path=str(output_dir / "tsne_multimodal.png"),
    )
    logger.info(f"Saved multi-modal t-SNE to {output_dir / 'tsne_multimodal.png'}")

    # Save all metrics
    results = {
        "retrieval_crystal_text": ct_metrics,
        "retrieval_crystal_xrd": cx_metrics,
        "retrieval_xrd_text": xt_metrics,
        "alignment_crystal_text": au_ct,
        "alignment_crystal_xrd": au_cx,
    }
    with open(output_dir / "evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nAll results saved to {output_dir}")


if __name__ == "__main__":
    main()
