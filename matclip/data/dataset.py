"""
MatCLIP Dataset

PyTorch dataset that provides paired (crystal_graph, xrd_pattern, text_description)
samples for contrastive training.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class MatCLIPDataset(Dataset):
    """
    Multi-modal materials dataset.

    Each sample contains:
        - crystal_graph: PyG Data object (nodes=atoms, edges=bonds)
        - xrd_pattern: 1D tensor of discretized XRD intensities
        - text: raw text description string
        - properties: dict of material properties (for evaluation)
    """

    def __init__(
        self,
        data_dir: str = "./data",
        split: str = "train",
        max_text_length: int = 256,
        xrd_num_points: int = 512,
        cutoff: float = 8.0,
        max_neighbors: int = 12,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_text_length = max_text_length
        self.xrd_num_points = xrd_num_points
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors

        self.processed_dir = self.data_dir / "processed"
        self._load_data()

    def _load_data(self):
        """Load pre-processed data from disk."""
        split_file = self.processed_dir / f"{self.split}.json"

        if not split_file.exists():
            raise FileNotFoundError(
                f"Processed data not found at {split_file}. "
                f"Run `python scripts/prepare_data.py` first."
            )

        with open(split_file) as f:
            self.materials = json.load(f)

        # Load pre-computed XRD patterns
        xrd_file = self.processed_dir / f"{self.split}_xrd.npy"
        if xrd_file.exists():
            self.xrd_patterns = np.load(xrd_file)
        else:
            self.xrd_patterns = None
            logger.warning("Pre-computed XRD patterns not found; will generate on-the-fly.")

        logger.info(f"Loaded {len(self.materials)} materials for {self.split} split")

    def __len__(self) -> int:
        return len(self.materials)

    def __getitem__(self, idx: int) -> dict:
        material = self.materials[idx]

        # 1. Build crystal graph
        crystal_graph = self._build_crystal_graph(material["structure_dict"])

        # 2. Get XRD pattern
        if self.xrd_patterns is not None:
            xrd = torch.tensor(self.xrd_patterns[idx], dtype=torch.float32)
        else:
            from .xrd_generator import XRDGenerator
            gen = XRDGenerator(num_points=self.xrd_num_points)
            xrd_np = gen.generate(material["structure_dict"])
            xrd = torch.tensor(xrd_np, dtype=torch.float32) if xrd_np is not None else torch.zeros(self.xrd_num_points)

        # 3. Get text description
        text = material.get("text_description", material.get("formula", "unknown material"))

        # 4. Properties for evaluation
        properties = {
            "material_id": material.get("material_id", ""),
            "formula": material.get("formula", ""),
            "band_gap": material.get("band_gap"),
            "is_metal": material.get("is_metal"),
            "crystal_system": material.get("crystal_system"),
        }

        return {
            "crystal_graph": crystal_graph,
            "xrd": xrd,
            "text": text,
            "properties": properties,
        }

    def _build_crystal_graph(self, structure_dict: dict):
        """
        Convert a pymatgen structure dict to a PyTorch Geometric Data object.

        Nodes: atoms (features = one-hot element encoding)
        Edges: bonds within cutoff distance (features = Gaussian-expanded distance)
        """
        from pymatgen.core import Structure
        from torch_geometric.data import Data

        structure = Structure.from_dict(structure_dict)

        # Node features: atomic number (will be embedded later)
        atomic_numbers = torch.tensor(
            [site.specie.Z for site in structure], dtype=torch.long
        )

        # Build edges using neighbor list
        edge_index, edge_attr = self._get_edges(structure)

        data = Data(
            x=atomic_numbers,
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=len(structure),
        )

        return data

    def _get_edges(self, structure):
        """Build edge list from crystal structure using distance cutoff."""
        neighbors = structure.get_all_neighbors(self.cutoff)

        src_list, dst_list, dist_list = [], [], []

        for i, site_neighbors in enumerate(neighbors):
            # Sort by distance and take max_neighbors closest
            site_neighbors = sorted(site_neighbors, key=lambda x: x.nn_distance)
            for neighbor in site_neighbors[: self.max_neighbors]:
                j = neighbor.index
                d = neighbor.nn_distance
                src_list.append(i)
                dst_list.append(j)
                dist_list.append(d)

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(dist_list, dtype=torch.float32).unsqueeze(-1)

        return edge_index, edge_attr


def collate_fn(batch: list[dict]) -> dict:
    """
    Custom collate function for MatCLIP batches.

    Handles variable-size crystal graphs using PyG batching.
    """
    from torch_geometric.data import Batch

    crystal_graphs = [item["crystal_graph"] for item in batch]
    xrd_patterns = torch.stack([item["xrd"] for item in batch])
    texts = [item["text"] for item in batch]
    properties = [item["properties"] for item in batch]

    return {
        "crystal_graph": Batch.from_data_list(crystal_graphs),
        "xrd": xrd_patterns,
        "text": texts,
        "properties": properties,
    }
