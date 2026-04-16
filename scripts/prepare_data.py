#!/usr/bin/env python3
"""
Data Preparation Script for MatCLIP

Downloads data from Materials Project, generates XRD patterns, builds text
descriptions, and creates train/val/test splits.

Usage:
    python scripts/prepare_data.py --config configs/default.yaml
    python scripts/prepare_data.py --api-key YOUR_MP_API_KEY --num-materials 10000
"""

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("prepare_data")


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Prepare MatCLIP training data")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--api-key", type=str, default=None, help="Materials Project API key")
    parser.add_argument("--num-materials", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default="./data")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config["data"]

    api_key = args.api_key or data_cfg.get("materials_project_api_key") or os.environ.get("MP_API_KEY")
    num_materials = args.num_materials or data_cfg.get("num_materials", 10000)
    data_dir = Path(args.data_dir)

    # Step 1: Download from Materials Project
    logger.info("=" * 60)
    logger.info("STEP 1: Downloading from Materials Project")
    logger.info("=" * 60)

    from matclip.data.mp_downloader import MaterialsProjectDownloader

    downloader = MaterialsProjectDownloader(api_key=api_key, data_dir=str(data_dir))
    materials = downloader.download(num_materials=num_materials, stable_only=True)
    logger.info(f"Downloaded {len(materials)} materials")

    # Step 2: Generate XRD patterns
    logger.info("=" * 60)
    logger.info("STEP 2: Generating XRD patterns")
    logger.info("=" * 60)

    from matclip.data.xrd_generator import XRDGenerator

    xrd_gen = XRDGenerator(
        wavelength=data_cfg.get("xrd_wavelength", "CuKa"),
        two_theta_range=tuple(data_cfg.get("xrd_two_theta_range", [5, 90])),
        num_points=data_cfg.get("xrd_num_points", 512),
    )

    xrd_patterns = []
    valid_indices = []
    for i, mat in enumerate(materials):
        xrd = xrd_gen.generate(mat["structure_dict"])
        if xrd is not None:
            xrd_patterns.append(xrd)
            valid_indices.append(i)
        else:
            logger.warning(f"XRD generation failed for {mat['material_id']}")

    # Keep only materials with successful XRD generation
    materials = [materials[i] for i in valid_indices]
    xrd_patterns = np.array(xrd_patterns)
    logger.info(f"Generated XRD patterns for {len(materials)} materials")

    # Step 3: Build text descriptions
    logger.info("=" * 60)
    logger.info("STEP 3: Building text descriptions")
    logger.info("=" * 60)

    from matclip.data.text_builder import TextDescriptionBuilder

    text_builder = TextDescriptionBuilder()
    for mat in materials:
        mat["text_description"] = text_builder.build_description(mat)

    logger.info(f"Sample description: {materials[0]['text_description'][:200]}...")

    # Step 4: Train/Val/Test split
    logger.info("=" * 60)
    logger.info("STEP 4: Creating train/val/test splits")
    logger.info("=" * 60)

    train_ratio = data_cfg.get("train_ratio", 0.8)
    val_ratio = data_cfg.get("val_ratio", 0.1)

    # First split: train+val vs test
    indices = np.arange(len(materials))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=1 - train_ratio - val_ratio, random_state=42
    )
    # Second split: train vs val
    relative_val_ratio = val_ratio / (train_ratio + val_ratio)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=relative_val_ratio, random_state=42
    )

    logger.info(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # Step 5: Save processed data
    logger.info("=" * 60)
    logger.info("STEP 5: Saving processed data")
    logger.info("=" * 60)

    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    splits = {"train": train_idx, "val": val_idx, "test": test_idx}

    for split_name, split_idx in splits.items():
        # Save material data (JSON)
        split_materials = [materials[i] for i in split_idx]
        json_path = processed_dir / f"{split_name}.json"
        with open(json_path, "w") as f:
            json.dump(split_materials, f, indent=2, default=str)

        # Save XRD patterns (numpy)
        xrd_path = processed_dir / f"{split_name}_xrd.npy"
        np.save(xrd_path, xrd_patterns[split_idx])

        logger.info(f"Saved {split_name}: {len(split_idx)} samples → {json_path}")

    # Save dataset statistics
    stats = {
        "total_materials": len(materials),
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": len(test_idx),
        "xrd_num_points": data_cfg.get("xrd_num_points", 512),
        "unique_elements": len(set(e for m in materials for e in m.get("elements", []))),
        "crystal_systems": list(set(m.get("crystal_system", "unknown") for m in materials)),
        "band_gap_range": [
            float(min(m["band_gap"] for m in materials if m.get("band_gap") is not None)),
            float(max(m["band_gap"] for m in materials if m.get("band_gap") is not None)),
        ],
    }
    with open(processed_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    logger.info("=" * 60)
    logger.info("Data preparation complete!")
    logger.info(f"Processed data saved to {processed_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
