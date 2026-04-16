"""
Embedding Visualization

Provides t-SNE and UMAP visualizations of the shared embedding space.
These visualizations are critical for the paper - they show that the model
learns meaningful structure (e.g., materials cluster by family/property).
"""

import numpy as np
import torch
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


class EmbeddingVisualizer:
    """Visualize embeddings using dimensionality reduction."""

    @staticmethod
    def plot_tsne(
        embeddings: np.ndarray,
        labels: np.ndarray,
        label_names: Optional[list[str]] = None,
        modality_ids: Optional[np.ndarray] = None,
        modality_names: Optional[list[str]] = None,
        title: str = "MatCLIP Embedding Space (t-SNE)",
        save_path: Optional[str] = None,
        perplexity: int = 30,
        figsize: tuple[int, int] = (12, 8),
    ) -> plt.Figure:
        """
        Create a t-SNE visualization of the embedding space.

        Args:
            embeddings: (N, D) array of embeddings.
            labels: (N,) array of class labels (e.g., crystal system).
            label_names: Names for each label class.
            modality_ids: (N,) array indicating modality (0=crystal, 1=xrd, 2=text).
            modality_names: Names for each modality.
            title: Plot title.
            save_path: Path to save the figure.
            perplexity: t-SNE perplexity parameter.
            figsize: Figure size.

        Returns:
            matplotlib Figure.
        """
        from sklearn.manifold import TSNE

        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        coords = tsne.fit_transform(embeddings)

        fig, ax = plt.subplots(1, 1, figsize=figsize)

        unique_labels = np.unique(labels)
        cmap = plt.cm.get_cmap("tab10", len(unique_labels))

        if modality_ids is not None:
            # Different markers for different modalities
            markers = ["o", "s", "^"]  # circle, square, triangle
            if modality_names is None:
                modality_names = ["Crystal", "XRD", "Text"]

            for mod_id, (marker, mod_name) in enumerate(zip(markers, modality_names)):
                mod_mask = modality_ids == mod_id
                for i, label in enumerate(unique_labels):
                    mask = mod_mask & (labels == label)
                    name = label_names[i] if label_names else str(label)
                    ax.scatter(
                        coords[mask, 0], coords[mask, 1],
                        c=[cmap(i)], marker=marker, alpha=0.6, s=30,
                        label=f"{mod_name}-{name}" if mod_id == 0 else None,
                    )
        else:
            for i, label in enumerate(unique_labels):
                mask = labels == label
                name = label_names[i] if label_names else str(label)
                ax.scatter(
                    coords[mask, 0], coords[mask, 1],
                    c=[cmap(i)], alpha=0.6, s=30, label=name,
                )

        ax.set_title(title, fontsize=14)
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")

        return fig

    @staticmethod
    def plot_umap(
        embeddings: np.ndarray,
        labels: np.ndarray,
        label_names: Optional[list[str]] = None,
        title: str = "MatCLIP Embedding Space (UMAP)",
        save_path: Optional[str] = None,
        n_neighbors: int = 15,
        figsize: tuple[int, int] = (12, 8),
    ) -> plt.Figure:
        """Create a UMAP visualization of the embedding space."""
        import umap

        reducer = umap.UMAP(n_neighbors=n_neighbors, random_state=42)
        coords = reducer.fit_transform(embeddings)

        fig, ax = plt.subplots(1, 1, figsize=figsize)

        unique_labels = np.unique(labels)
        cmap = plt.cm.get_cmap("tab10", len(unique_labels))

        for i, label in enumerate(unique_labels):
            mask = labels == label
            name = label_names[i] if label_names else str(label)
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                c=[cmap(i)], alpha=0.6, s=30, label=name,
            )

        ax.set_title(title, fontsize=14)
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")

        return fig

    @staticmethod
    def plot_retrieval_examples(
        query_emb: np.ndarray,
        key_emb: np.ndarray,
        query_labels: list[str],
        key_labels: list[str],
        query_modality: str = "XRD",
        key_modality: str = "Crystal",
        num_queries: int = 5,
        top_k: int = 5,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Visualize top-K retrieval results for sample queries.
        Shows which materials are retrieved given a query from another modality.
        """
        sim = query_emb @ key_emb.T
        fig, axes = plt.subplots(num_queries, 1, figsize=(14, 3 * num_queries))
        if num_queries == 1:
            axes = [axes]

        for i, ax in enumerate(axes):
            query_idx = i
            scores = sim[query_idx]
            top_indices = np.argsort(-scores)[:top_k]

            bars = ax.barh(
                range(top_k),
                scores[top_indices][::-1],
                color=["green" if idx == query_idx else "steelblue" for idx in top_indices[::-1]],
            )
            ax.set_yticks(range(top_k))
            ax.set_yticklabels([key_labels[idx] for idx in top_indices[::-1]])
            ax.set_xlabel("Cosine Similarity")
            ax.set_title(f"Query ({query_modality}): {query_labels[query_idx]}")

        plt.suptitle(f"{query_modality} → {key_modality} Retrieval", fontsize=14, y=1.02)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")

        return fig
