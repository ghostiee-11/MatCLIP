"""
Evaluation Metrics for MatCLIP

Implements retrieval metrics, zero-shot classification, and embedding quality measures.

Key Metrics:
    - Recall@K: Is the correct match in the top-K retrieved results?
    - MRR (Mean Reciprocal Rank): Average of 1/rank of correct match
    - Alignment: Mean cosine similarity of positive pairs (higher = better)
    - Uniformity: How uniformly embeddings cover the hypersphere (lower = better)
    - Zero-shot classification accuracy using text prompts
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional


class RetrievalMetrics:
    """Compute retrieval and embedding quality metrics."""

    @staticmethod
    @torch.no_grad()
    def compute_retrieval_metrics(
        query_emb: torch.Tensor,
        key_emb: torch.Tensor,
        k_values: list[int] = None,
    ) -> dict[str, float]:
        """
        Compute retrieval metrics (Recall@K, MRR, Median Rank).

        Assumes query_emb[i] should match key_emb[i] (diagonal = positive pairs).

        Args:
            query_emb: (N, D) normalized query embeddings.
            key_emb: (N, D) normalized key embeddings.
            k_values: List of K values for Recall@K.

        Returns:
            Dictionary of metric name → value.
        """
        if k_values is None:
            k_values = [1, 5, 10, 20]

        N = query_emb.shape[0]

        # Similarity matrix
        sim = query_emb @ key_emb.T  # (N, N)

        # Rank of correct match for each query
        # For query i, the correct key is i (diagonal)
        correct_sim = sim.diag().unsqueeze(1)  # (N, 1)
        ranks = (sim >= correct_sim).sum(dim=1)  # rank (1-indexed)

        metrics = {}

        # Recall@K
        for k in k_values:
            recall = (ranks <= k).float().mean().item()
            metrics[f"recall@{k}"] = recall

        # Mean Reciprocal Rank
        mrr = (1.0 / ranks.float()).mean().item()
        metrics["mrr"] = mrr

        # Median Rank
        metrics["median_rank"] = ranks.float().median().item()

        # Mean Rank
        metrics["mean_rank"] = ranks.float().mean().item()

        return metrics

    @staticmethod
    @torch.no_grad()
    def compute_alignment_uniformity(
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        alpha: float = 2.0,
    ) -> dict[str, float]:
        """
        Compute alignment and uniformity metrics (Wang & Isola, ICML 2020).

        - Alignment: Mean cosine similarity of positive pairs.
          High alignment = positive pairs are close.

        - Uniformity: Log of average pairwise Gaussian potential.
          Low uniformity = embeddings are well-spread on the hypersphere.

        Args:
            emb_a: (N, D) normalized embeddings from modality A.
            emb_b: (N, D) normalized embeddings from modality B.
            alpha: Gaussian kernel bandwidth for uniformity.

        Returns:
            {"alignment": float, "uniformity_a": float, "uniformity_b": float}
        """
        # Alignment: average similarity of positive pairs
        alignment = F.cosine_similarity(emb_a, emb_b, dim=1).mean().item()

        # Uniformity: how spread out the embeddings are
        def _uniformity(emb):
            sq_pdist = torch.cdist(emb, emb, p=2).pow(2)
            N = emb.shape[0]
            # Exclude diagonal
            mask = ~torch.eye(N, dtype=torch.bool, device=emb.device)
            return torch.log(torch.exp(-alpha * sq_pdist[mask]).mean()).item()

        return {
            "alignment": alignment,
            "uniformity_a": _uniformity(emb_a),
            "uniformity_b": _uniformity(emb_b),
        }

    @staticmethod
    @torch.no_grad()
    def zero_shot_classification(
        sample_emb: torch.Tensor,
        class_text_emb: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, float]:
        """
        Zero-shot classification using text prompts (CLIP-style).

        Example: classify materials as "metal" vs "insulator" by computing
        similarity to text embeddings of "This material is a metal" and
        "This material is an insulator".

        Args:
            sample_emb: (N, D) normalized sample embeddings (from crystal or XRD encoder).
            class_text_emb: (C, D) normalized text embeddings for C classes.
            labels: (N,) ground-truth class indices.

        Returns:
            {"accuracy": float, "per_class_accuracy": list[float]}
        """
        # Similarity between each sample and each class text
        sim = sample_emb @ class_text_emb.T  # (N, C)
        predictions = sim.argmax(dim=1)

        # Overall accuracy
        accuracy = (predictions == labels).float().mean().item()

        # Per-class accuracy
        num_classes = class_text_emb.shape[0]
        per_class_acc = []
        for c in range(num_classes):
            mask = labels == c
            if mask.sum() > 0:
                class_acc = (predictions[mask] == c).float().mean().item()
                per_class_acc.append(class_acc)
            else:
                per_class_acc.append(0.0)

        # Macro F1
        # Simple multi-class: compute per-class precision and recall
        f1_scores = []
        for c in range(num_classes):
            tp = ((predictions == c) & (labels == c)).sum().float()
            fp = ((predictions == c) & (labels != c)).sum().float()
            fn = ((predictions != c) & (labels == c)).sum().float()
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            f1_scores.append(f1.item())

        return {
            "accuracy": accuracy,
            "macro_f1": np.mean(f1_scores),
            "per_class_accuracy": per_class_acc,
        }
