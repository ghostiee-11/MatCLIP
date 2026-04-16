"""
Text Encoder

Wraps a pre-trained MatSciBERT / SciBERT model as the text modality encoder.
Uses the [CLS] token representation as the text embedding.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class TextEncoder(nn.Module):
    """
    Text encoder using a pre-trained transformer model (MatSciBERT).

    Architecture:
        Text → Tokenizer → MatSciBERT → [CLS] pooling → Output
    """

    def __init__(
        self,
        model_name: str = "m3rg-iitd/matscibert",
        output_dim: int = 768,
        freeze_layers: int = 8,
        pooling: str = "cls",
        max_length: int = 256,
    ):
        """
        Args:
            model_name: HuggingFace model name. Options:
                - "m3rg-iitd/matscibert" (MatSciBERT, recommended)
                - "allenai/scibert_scivocab_uncased" (SciBERT, fallback)
                - "bert-base-uncased" (generic BERT)
            output_dim: Output embedding dimension (matches model hidden size).
            freeze_layers: Number of transformer layers to freeze (from bottom).
            pooling: Pooling strategy. One of "cls", "mean".
            max_length: Maximum tokenized sequence length.
        """
        super().__init__()

        self.model_name = model_name
        self.pooling = pooling
        self.max_length = max_length
        self.output_dim = output_dim

        # Load pre-trained model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)

        # Freeze early layers to save compute and prevent catastrophic forgetting
        self._freeze_layers(freeze_layers)

    def _freeze_layers(self, num_layers: int):
        """Freeze the embedding layer and first `num_layers` transformer layers."""
        # Freeze embeddings
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False

        # Freeze encoder layers
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < num_layers:
                for param in layer.parameters():
                    param.requires_grad = False

    def tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Tokenize a batch of text strings."""
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return encoded

    def forward(self, texts: list[str]) -> torch.Tensor:
        """
        Encode a batch of text descriptions.

        Args:
            texts: List of text strings.

        Returns:
            (B, output_dim) tensor of text embeddings.
        """
        # Tokenize
        encoded = self.tokenize(texts)

        # Move to same device as model
        device = next(self.bert.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}

        # Forward pass through BERT
        outputs = self.bert(**encoded)

        # Pool to get fixed-size representation
        if self.pooling == "cls":
            # Use [CLS] token representation
            embeddings = outputs.last_hidden_state[:, 0, :]
        elif self.pooling == "mean":
            # Mean pooling over non-padding tokens
            attention_mask = encoded["attention_mask"].unsqueeze(-1)
            token_embeddings = outputs.last_hidden_state
            embeddings = (token_embeddings * attention_mask).sum(1) / attention_mask.sum(1)
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling}")

        return embeddings
