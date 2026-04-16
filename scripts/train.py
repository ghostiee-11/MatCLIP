#!/usr/bin/env python3
"""
MatCLIP Training Script

Trains the multi-modal contrastive model on paired (crystal, XRD, text) data.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --epochs 50 --batch-size 32
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train")


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model(config: dict):
    """Create MatCLIP model from config."""
    from matclip.encoders.matclip_model import MatCLIPModel

    crystal_cfg = config["crystal_encoder"]
    xrd_cfg = config["xrd_encoder"]
    text_cfg = config["text_encoder"]
    proj_cfg = config["projection"]
    contrastive_cfg = config["contrastive"]

    model = MatCLIPModel(
        atom_feature_dim=crystal_cfg["atom_feature_dim"],
        edge_feature_dim=crystal_cfg["edge_feature_dim"],
        crystal_hidden_dim=crystal_cfg["hidden_dim"],
        num_conv_layers=crystal_cfg["num_conv_layers"],
        num_gaussian=crystal_cfg["num_gaussian"],
        cutoff=crystal_cfg["cutoff"],
        xrd_input_dim=xrd_cfg["input_dim"],
        xrd_hidden_dims=xrd_cfg["hidden_dims"],
        xrd_output_dim=256,
        text_model_name=text_cfg["model_name"],
        text_freeze_layers=text_cfg["freeze_layers"],
        shared_dim=proj_cfg["shared_dim"],
        projection_hidden_dim=proj_cfg["hidden_dim"],
        projection_layers=proj_cfg["num_layers"],
        normalize_embeddings=proj_cfg["normalize"],
        initial_temperature=contrastive_cfg["temperature"],
    )

    return model


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, epoch, config):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_acc_ct = 0.0
    total_acc_cx = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        crystal_data = batch["crystal_graph"].to(device)
        xrd = batch["xrd"].to(device)
        texts = batch["text"]

        optimizer.zero_grad()

        # Mixed precision forward pass
        with torch.amp.autocast(device_type="cuda", enabled=config["training"]["mixed_precision"] and device.type == "cuda"):
            outputs = model(crystal_data, xrd, texts)
            loss_dict = criterion(
                outputs["crystal_emb"],
                outputs["xrd_emb"],
                outputs["text_emb"],
                outputs["temperature"],
            )
            loss = loss_dict["loss_total"]

        # Backward pass
        if config["training"]["mixed_precision"] and device.type == "cuda":
            scaler.scale(loss).backward()
            if config["training"]["grad_clip_norm"] > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config["training"]["grad_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if config["training"]["grad_clip_norm"] > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config["training"]["grad_clip_norm"])
            optimizer.step()

        total_loss += loss.item()
        total_acc_ct += loss_dict.get("acc_crystal_text", torch.tensor(0.0)).item()
        total_acc_cx += loss_dict.get("acc_crystal_xrd", torch.tensor(0.0)).item()
        num_batches += 1

        # Log every N batches
        if batch_idx % config["logging"]["log_every"] == 0:
            logger.info(
                f"Epoch {epoch} [{batch_idx}/{len(dataloader)}] "
                f"Loss: {loss.item():.4f} "
                f"Acc(C↔T): {loss_dict.get('acc_crystal_text', 0):.3f} "
                f"Acc(C↔X): {loss_dict.get('acc_crystal_xrd', 0):.3f} "
                f"Temp: {outputs['temperature'].item():.4f}"
            )

    return {
        "loss": total_loss / max(num_batches, 1),
        "acc_crystal_text": total_acc_ct / max(num_batches, 1),
        "acc_crystal_xrd": total_acc_cx / max(num_batches, 1),
    }


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Validate on the validation set."""
    model.eval()
    total_loss = 0.0
    all_crystal_emb = []
    all_xrd_emb = []
    all_text_emb = []
    all_properties = []
    num_batches = 0

    for batch in dataloader:
        crystal_data = batch["crystal_graph"].to(device)
        xrd = batch["xrd"].to(device)
        texts = batch["text"]

        outputs = model(crystal_data, xrd, texts)
        loss_dict = criterion(
            outputs["crystal_emb"],
            outputs["xrd_emb"],
            outputs["text_emb"],
            outputs["temperature"],
        )

        total_loss += loss_dict["loss_total"].item()
        num_batches += 1

        all_crystal_emb.append(outputs["crystal_emb"].cpu())
        all_xrd_emb.append(outputs["xrd_emb"].cpu())
        all_text_emb.append(outputs["text_emb"].cpu())
        all_properties.extend(batch["properties"])

    # Concatenate all embeddings
    crystal_emb = torch.cat(all_crystal_emb, dim=0)
    xrd_emb = torch.cat(all_xrd_emb, dim=0)
    text_emb = torch.cat(all_text_emb, dim=0)

    # Compute retrieval metrics
    from matclip.utils.metrics import RetrievalMetrics

    retrieval_ct = RetrievalMetrics.compute_retrieval_metrics(crystal_emb, text_emb)
    retrieval_cx = RetrievalMetrics.compute_retrieval_metrics(crystal_emb, xrd_emb)
    alignment = RetrievalMetrics.compute_alignment_uniformity(crystal_emb, text_emb)

    return {
        "loss": total_loss / max(num_batches, 1),
        "retrieval_crystal_text": retrieval_ct,
        "retrieval_crystal_xrd": retrieval_cx,
        "alignment": alignment,
    }


def main():
    parser = argparse.ArgumentParser(description="Train MatCLIP")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint")
    args = parser.parse_args()

    config = load_config(args.config)

    # Override config with CLI args
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["data"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["learning_rate"] = args.lr

    set_seed(config["training"]["seed"])

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Data
    from matclip.data.dataset import MatCLIPDataset, collate_fn

    train_dataset = MatCLIPDataset(
        data_dir=config["data"]["root_dir"],
        split="train",
        max_text_length=config["data"]["max_text_length"],
        xrd_num_points=config["data"]["xrd_num_points"],
        cutoff=config["crystal_encoder"]["cutoff"],
        max_neighbors=config["crystal_encoder"]["max_neighbors"],
    )
    val_dataset = MatCLIPDataset(
        data_dir=config["data"]["root_dir"],
        split="val",
        max_text_length=config["data"]["max_text_length"],
        xrd_num_points=config["data"]["xrd_num_points"],
        cutoff=config["crystal_encoder"]["cutoff"],
        max_neighbors=config["crystal_encoder"]["max_neighbors"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,  # Important for contrastive learning
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Model
    model = create_model(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {total_params:,} total params, {trainable_params:,} trainable")

    # Loss
    from matclip.losses.contrastive import MultiModalContrastiveLoss
    criterion = MultiModalContrastiveLoss(
        loss_weights=config["contrastive"]["loss_weights"],
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    # Scheduler (cosine annealing with warmup)
    num_epochs = config["training"]["epochs"]
    warmup_epochs = config["training"]["warmup_epochs"]

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
        return 0.5 * (1 + __import__("math").cos(__import__("math").pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Mixed precision scaler
    scaler = torch.amp.GradScaler(enabled=config["training"]["mixed_precision"] and device.type == "cuda")

    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        logger.info(f"Resumed from epoch {start_epoch}")

    # Checkpoint directory
    ckpt_dir = Path(config["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # WandB
    if config["logging"]["use_wandb"]:
        import wandb
        wandb.init(project=config["logging"]["project_name"], config=config)
        wandb.watch(model, log_freq=100)

    # Training loop
    best_val_loss = float("inf")
    logger.info("Starting training...")

    for epoch in range(start_epoch, num_epochs):
        t0 = time.time()

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, config
        )

        # Validate
        val_metrics = {}
        if (epoch + 1) % config["training"]["eval_every"] == 0:
            val_metrics = validate(model, val_loader, criterion, device)

            logger.info(
                f"Epoch {epoch} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"R@1(C↔T): {val_metrics['retrieval_crystal_text'].get('recall@1', 0):.3f} | "
                f"R@1(C↔X): {val_metrics['retrieval_crystal_xrd'].get('recall@1', 0):.3f} | "
                f"MRR(C↔T): {val_metrics['retrieval_crystal_text'].get('mrr', 0):.3f} | "
                f"Align: {val_metrics['alignment'].get('alignment', 0):.3f} | "
                f"Time: {time.time() - t0:.1f}s"
            )

            # Save best model
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "config": config,
                }, ckpt_dir / "best_model.pt")
                logger.info(f"Saved best model (val_loss={best_val_loss:.4f})")
        else:
            logger.info(
                f"Epoch {epoch} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Acc(C↔T): {train_metrics['acc_crystal_text']:.3f} | "
                f"Acc(C↔X): {train_metrics['acc_crystal_xrd']:.3f} | "
                f"Time: {time.time() - t0:.1f}s"
            )

        scheduler.step()

        # Periodic checkpoint
        if (epoch + 1) % config["training"]["save_every"] == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
            }, ckpt_dir / f"checkpoint_epoch{epoch}.pt")

        # WandB logging
        if config["logging"]["use_wandb"]:
            log_dict = {f"train/{k}": v for k, v in train_metrics.items()}
            if val_metrics:
                log_dict[f"val/loss"] = val_metrics["loss"]
                for k, v in val_metrics["retrieval_crystal_text"].items():
                    log_dict[f"val/ct_{k}"] = v
                for k, v in val_metrics["retrieval_crystal_xrd"].items():
                    log_dict[f"val/cx_{k}"] = v
                for k, v in val_metrics["alignment"].items():
                    log_dict[f"val/{k}"] = v
            log_dict["lr"] = optimizer.param_groups[0]["lr"]
            wandb.log(log_dict, step=epoch)

    logger.info("Training complete!")
    logger.info(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
