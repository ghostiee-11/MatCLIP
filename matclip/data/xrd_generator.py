"""
XRD Pattern Generator

Generates simulated X-ray diffraction patterns from crystal structures using pymatgen.
This is a key data source: every crystal structure becomes a paired (structure, XRD) sample.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class XRDGenerator:
    """Generate simulated XRD patterns from crystal structures."""

    def __init__(
        self,
        wavelength: str = "CuKa",
        two_theta_range: tuple[float, float] = (5.0, 90.0),
        num_points: int = 512,
    ):
        """
        Args:
            wavelength: X-ray wavelength. One of "CuKa", "CuKa2", "CuKa1", "MoKa", etc.
            two_theta_range: (min, max) 2-theta range in degrees.
            num_points: Number of points to discretize the XRD pattern into.
        """
        from pymatgen.analysis.diffraction.xrd import XRDCalculator

        self.calculator = XRDCalculator(wavelength=wavelength)
        self.two_theta_range = two_theta_range
        self.num_points = num_points
        self.two_theta_grid = np.linspace(
            two_theta_range[0], two_theta_range[1], num_points
        )

    def generate(self, structure_dict: dict) -> Optional[np.ndarray]:
        """
        Generate a discretized XRD pattern from a crystal structure.

        Args:
            structure_dict: pymatgen Structure as a dictionary (from structure.as_dict()).

        Returns:
            1D numpy array of shape (num_points,) with normalized intensities,
            or None if generation fails.
        """
        from pymatgen.core import Structure

        try:
            structure = Structure.from_dict(structure_dict)
            pattern = self.calculator.get_pattern(
                structure,
                two_theta_range=self.two_theta_range,
            )

            # Discretize: place peaks on the grid with Gaussian broadening
            xrd_signal = self._discretize_pattern(
                pattern.x,  # 2-theta positions
                pattern.y,  # Intensities (0-100 scale)
            )

            # Normalize to [0, 1]
            max_val = xrd_signal.max()
            if max_val > 0:
                xrd_signal = xrd_signal / max_val

            return xrd_signal.astype(np.float32)

        except Exception as e:
            logger.warning(f"XRD generation failed: {e}")
            return None

    def _discretize_pattern(
        self,
        peak_positions: np.ndarray,
        peak_intensities: np.ndarray,
        sigma: float = 0.3,
    ) -> np.ndarray:
        """
        Convert discrete XRD peaks into a continuous signal using Gaussian broadening.

        Args:
            peak_positions: Array of 2-theta peak positions.
            peak_intensities: Array of peak intensities.
            sigma: Gaussian broadening parameter (degrees).

        Returns:
            Discretized XRD pattern as 1D array.
        """
        signal = np.zeros(self.num_points)

        for pos, intensity in zip(peak_positions, peak_intensities):
            # Gaussian peak centered at `pos`
            gaussian = np.exp(-0.5 * ((self.two_theta_grid - pos) / sigma) ** 2)
            signal += intensity * gaussian

        return signal

    def batch_generate(self, structure_dicts: list[dict]) -> list[Optional[np.ndarray]]:
        """Generate XRD patterns for a batch of structures."""
        from tqdm import tqdm

        results = []
        for sd in tqdm(structure_dicts, desc="Generating XRD patterns"):
            results.append(self.generate(sd))
        return results
