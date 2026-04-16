"""
Contrastive Losses for MatCLIP

Implements InfoNCE loss (the core of CLIP-style contrastive learning)
and multi-modal variants for training across modality pairs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """
    InfoNCE / NT-Xent contrastive loss.

    For a batch of B paired samples (a_i, b_i), the loss encourages:
        - sim(a_i, b_i) to be high (positive pairs along the diagonal)
        - sim(a_i, b_j) for i≠j to be low (negative pairs)

    This is the same loss used in CLIP, SimCLR, and ImageBind.

    Loss = 0.5 * (CE(sim, labels) + CE(sim.T, labels))
    where labels = [0, 1, 2, ..., B-1] (diagonal is positive)
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        temperature: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute symmetric InfoNCE loss.

        Args:
            emb_a: (B, D) L2-normalized embeddings from modality A.
            emb_b: (B, D) L2-normalized embeddings from modality B.
            temperature: Scalar temperature parameter.

        Returns:
            Dictionary with:
                - "loss": scalar loss value
                - "accuracy": fraction of correct retrievals (for monitoring)
                - "sim_pos_mean": mean positive pair similarity
                - "sim_neg_mean": mean negative pair similarity
        """
        batch_size = emb_a.shape[0]
        device = emb_a.device

        # Cosine similarity matrix scaled by temperature
        logits = (emb_a @ emb_b.T) / temperature  # (B, B)

        # Labels: diagonal entries are positive pairs
        labels = torch.arange(batch_size, device=device)

        # Symmetric loss: a→b and b→a
        loss_a2b = F.cross_entropy(logits, labels)
        loss_b2a = F.cross_entropy(logits.T, labels)
        loss = 0.5 * (loss_a2b + loss_b2a)

        # Monitoring metrics
        with torch.no_grad():
            # Retrieval accuracy (how often the correct pair is top-1)
            pred_a2b = logits.argmax(dim=1)
            pred_b2a = logits.T.argmax(dim=1)
            acc = 0.5 * (
                (pred_a2b == labels).float().mean()
                + (pred_b2a == labels).float().mean()
            )

            # Positive vs negative similarity (for monitoring training health)
            sim_matrix = emb_a @ emb_b.T
            pos_mask = torch.eye(batch_size, device=device, dtype=torch.bool)
            sim_pos = sim_matrix[pos_mask].mean()
            sim_neg = sim_matrix[~pos_mask].mean()

        return {
            "loss": loss,
            "accuracy": acc,
            "sim_pos_mean": sim_pos,
            "sim_neg_mean": sim_neg,
        }


class MultiModalContrastiveLoss(nn.Module):
    """
    Combined contrastive loss across multiple modality pairs.

    Computes InfoNCE for each pair and returns a weighted sum:
        L = w1 * L(crystal, text) + w2 * L(crystal, xrd) + w3 * L(xrd, text)
    """

    def __init__(
        self,
        loss_weights: dict[str, float] = None,
    ):
        super().__init__()
        self.infonce = InfoNCELoss()

        if loss_weights is None:
            loss_weights = {
                "crystal_text": 1.0,
                "crystal_xrd": 1.0,
                "xrd_text": 0.5,
            }
        self.loss_weights = loss_weights

    def forward(
        self,
        crystal_emb: torch.Tensor,
        xrd_emb: torch.Tensor,
        text_emb: torch.Tensor,
        temperature: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute multi-modal contrastive loss.

        Args:
            crystal_emb: (B, D) crystal structure embeddings.
            xrd_emb: (B, D) XRD pattern embeddings.
            text_emb: (B, D) text description embeddings.
            temperature: Scalar temperature.

        Returns:
            Dictionary with total loss and per-pair metrics.
        """
        results = {}
        total_loss = torch.tensor(0.0, device=crystal_emb.device)

        # Crystal ↔ Text
        if self.loss_weights.get("crystal_text", 0) > 0:
            ct = self.infonce(crystal_emb, text_emb, temperature)
            total_loss = total_loss + self.loss_weights["crystal_text"] * ct["loss"]
            results["loss_crystal_text"] = ct["loss"]
            results["acc_crystal_text"] = ct["accuracy"]
            results["sim_pos_crystal_text"] = ct["sim_pos_mean"]
            results["sim_neg_crystal_text"] = ct["sim_neg_mean"]

        # Crystal ↔ XRD
        if self.loss_weights.get("crystal_xrd", 0) > 0:
            cx = self.infonce(crystal_emb, xrd_emb, temperature)
            total_loss = total_loss + self.loss_weights["crystal_xrd"] * cx["loss"]
            results["loss_crystal_xrd"] = cx["loss"]
            results["acc_crystal_xrd"] = cx["accuracy"]
            results["sim_pos_crystal_xrd"] = cx["sim_pos_mean"]
            results["sim_neg_crystal_xrd"] = cx["sim_neg_mean"]

        # XRD ↔ Text (optional cross-pair)
        if self.loss_weights.get("xrd_text", 0) > 0:
            xt = self.infonce(xrd_emb, text_emb, temperature)
            total_loss = total_loss + self.loss_weights["xrd_text"] * xt["loss"]
            results["loss_xrd_text"] = xt["loss"]
            results["acc_xrd_text"] = xt["accuracy"]
            results["sim_pos_xrd_text"] = xt["sim_pos_mean"]
            results["sim_neg_xrd_text"] = xt["sim_neg_mean"]

        results["loss_total"] = total_loss
        results["temperature"] = temperature.detach()

        return results
