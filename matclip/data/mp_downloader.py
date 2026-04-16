"""
Materials Project Data Downloader

Downloads crystal structures and properties from the Materials Project API.
Requires an API key: set MP_API_KEY environment variable or pass directly.
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


class MaterialsProjectDownloader:
    """Download and cache materials data from the Materials Project."""

    # Properties to fetch for each material
    FIELDS = [
        "material_id",
        "formula_pretty",
        "structure",
        "band_gap",
        "formation_energy_per_atom",
        "energy_above_hull",
        "is_stable",
        "symmetry",
        "density",
        "volume",
        "nsites",
        "elements",
        "nelements",
        "is_metal",
        "is_magnetic",
        "total_magnetization",
        "ordering",
    ]

    def __init__(self, api_key: Optional[str] = None, data_dir: str = "./data"):
        self.api_key = api_key or os.environ.get("MP_API_KEY", "")
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir = self.data_dir / "raw"
        self.raw_dir.mkdir(exist_ok=True)

    def download(self, num_materials: int = 10000, stable_only: bool = True) -> list[dict]:
        """
        Download materials from Materials Project.

        Args:
            num_materials: Maximum number of materials to download.
            stable_only: If True, only download thermodynamically stable materials.

        Returns:
            List of material dictionaries with structure and properties.
        """
        from mp_api.client import MPRester

        cache_file = self.raw_dir / f"mp_data_n{num_materials}_stable{stable_only}.json"

        if cache_file.exists():
            logger.info(f"Loading cached data from {cache_file}")
            return self._load_cache(cache_file)

        if not self.api_key:
            raise ValueError(
                "Materials Project API key required. "
                "Set MP_API_KEY environment variable or pass api_key parameter. "
                "Get your key at https://materialsproject.org/api"
            )

        logger.info(f"Downloading up to {num_materials} materials from Materials Project...")

        with MPRester(self.api_key) as mpr:
            criteria = {}
            if stable_only:
                criteria["is_stable"] = True

            docs = mpr.materials.summary.search(
                is_stable=stable_only if stable_only else None,
                fields=self.FIELDS,
                num_chunks=None,
                chunk_size=min(1000, num_materials),
            )

            materials = []
            for doc in tqdm(docs[:num_materials], desc="Processing materials"):
                mat = self._process_doc(doc)
                if mat is not None:
                    materials.append(mat)

        logger.info(f"Downloaded {len(materials)} materials")
        self._save_cache(materials, cache_file)
        return materials

    def _process_doc(self, doc) -> Optional[dict]:
        """Convert an MPRester document to a serializable dictionary."""
        try:
            structure = doc.structure
            mat = {
                "material_id": str(doc.material_id),
                "formula": doc.formula_pretty,
                "structure_dict": structure.as_dict(),
                "band_gap": float(doc.band_gap) if doc.band_gap is not None else None,
                "formation_energy": float(doc.formation_energy_per_atom) if doc.formation_energy_per_atom is not None else None,
                "energy_above_hull": float(doc.energy_above_hull) if doc.energy_above_hull is not None else None,
                "is_stable": bool(doc.is_stable) if doc.is_stable is not None else None,
                "space_group": doc.symmetry.symbol if doc.symmetry else None,
                "crystal_system": doc.symmetry.crystal_system.value if doc.symmetry and doc.symmetry.crystal_system else None,
                "density": float(doc.density) if doc.density is not None else None,
                "volume": float(doc.volume) if doc.volume is not None else None,
                "nsites": int(doc.nsites) if doc.nsites is not None else None,
                "elements": [str(e) for e in doc.elements] if doc.elements else [],
                "nelements": int(doc.nelements) if doc.nelements is not None else None,
                "is_metal": bool(doc.is_metal) if doc.is_metal is not None else None,
                "is_magnetic": bool(doc.is_magnetic) if doc.is_magnetic is not None else None,
                "total_magnetization": float(doc.total_magnetization) if doc.total_magnetization is not None else None,
            }
            return mat
        except Exception as e:
            logger.warning(f"Failed to process material: {e}")
            return None

    def _save_cache(self, materials: list[dict], path: Path):
        """Save materials data to JSON cache."""
        logger.info(f"Caching {len(materials)} materials to {path}")
        with open(path, "w") as f:
            json.dump(materials, f, indent=2, default=str)

    def _load_cache(self, path: Path) -> list[dict]:
        """Load materials data from JSON cache."""
        with open(path, "r") as f:
            return json.load(f)
