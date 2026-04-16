"""
Text Description Builder

Generates natural language descriptions of materials from their properties.
These descriptions serve as the text modality for contrastive training.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class TextDescriptionBuilder:
    """Build text descriptions of materials from their computed properties."""

    # Band gap classification thresholds (eV)
    BAND_GAP_CATEGORIES = {
        "metal": (None, 0.0),
        "narrow-gap semiconductor": (0.0, 1.0),
        "semiconductor": (1.0, 3.0),
        "wide-gap semiconductor": (3.0, 5.0),
        "insulator": (5.0, None),
    }

    def build_description(self, material: dict) -> str:
        """
        Generate a natural language description for a material.

        Args:
            material: Dictionary containing material properties (from MP downloader).

        Returns:
            A natural language description string.
        """
        parts = []

        # Basic identity
        formula = material.get("formula", "Unknown")
        parts.append(f"{formula} is a")

        # Crystal system and space group
        crystal_system = material.get("crystal_system")
        space_group = material.get("space_group")
        if crystal_system:
            parts.append(f"{crystal_system}")
        parts.append("material")
        if space_group:
            parts.append(f"with space group {space_group}")

        # Composition info
        nelements = material.get("nelements")
        elements = material.get("elements", [])
        if nelements:
            if nelements == 1:
                parts.append(f"composed of a single element ({elements[0]})")
            elif nelements == 2:
                parts.append(f"(binary compound of {' and '.join(elements)})")
            elif nelements == 3:
                parts.append(f"(ternary compound of {', '.join(elements)})")
            else:
                parts.append(f"(composed of {nelements} elements: {', '.join(elements)})")

        description = " ".join(parts) + "."

        # Electronic properties
        band_gap = material.get("band_gap")
        is_metal = material.get("is_metal")
        if band_gap is not None:
            category = self._classify_band_gap(band_gap)
            if is_metal or band_gap == 0:
                description += f" It is metallic with no band gap."
            else:
                description += f" It is a {category} with a band gap of {band_gap:.2f} eV."

        # Magnetic properties
        is_magnetic = material.get("is_magnetic")
        total_mag = material.get("total_magnetization")
        if is_magnetic is not None:
            if is_magnetic and total_mag:
                description += f" It is magnetic with a total magnetization of {total_mag:.2f} μB."
            elif is_magnetic:
                description += " It exhibits magnetic ordering."
            else:
                description += " It is non-magnetic."

        # Thermodynamic stability
        formation_energy = material.get("formation_energy")
        e_above_hull = material.get("energy_above_hull")
        is_stable = material.get("is_stable")
        if formation_energy is not None:
            description += f" The formation energy is {formation_energy:.3f} eV/atom."
        if is_stable is not None:
            if is_stable:
                description += " It is thermodynamically stable (on the convex hull)."
            elif e_above_hull is not None:
                description += f" It is {e_above_hull:.3f} eV/atom above the convex hull."

        # Physical properties
        density = material.get("density")
        nsites = material.get("nsites")
        if density is not None:
            description += f" It has a density of {density:.2f} g/cm³."
        if nsites is not None:
            description += f" The unit cell contains {nsites} atoms."

        return description

    def _classify_band_gap(self, band_gap: float) -> str:
        """Classify a band gap value into a human-readable category."""
        for category, (low, high) in self.BAND_GAP_CATEGORIES.items():
            low_check = (low is None) or (band_gap > low)
            high_check = (high is None) or (band_gap <= high)
            if low_check and high_check:
                return category
        return "material"

    def batch_build(self, materials: list[dict]) -> list[str]:
        """Generate descriptions for a batch of materials."""
        return [self.build_description(m) for m in materials]
