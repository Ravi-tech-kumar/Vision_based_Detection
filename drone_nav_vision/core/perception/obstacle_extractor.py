"""Extracts obstacle proximity distances across Left, Center, and Right camera sectors."""

from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class SectorReading:
    sector_name: str      # "LEFT", "CENTER", "RIGHT"
    angle_offset_rad: float
    min_distance_m: float
    is_blocked: bool


class ObstacleExtractor:
    """Analyzes the depth map while cropping out the floor plane to avoid false positives."""

    def __init__(self, fov_deg: float = 75.0, danger_distance_m: float = 2.2, floor_crop_ratio: float = 0.22):
        self.fov_rad = np.deg2rad(fov_deg)
        self.danger_distance_m = danger_distance_m
        self.floor_crop_ratio = floor_crop_ratio

    def intensity_to_meters(self, intensity_val: float) -> float:
        """Maps inverse depth intensity (0..255) to approximate metric distance (0.4m..6.0m)."""
        norm = np.clip(intensity_val / 255.0, 0.0, 1.0)
        return float(6.0 - norm * (6.0 - 0.4))

    def analyze_sectors(self, depth_uint8: np.ndarray) -> List[SectorReading]:
        h, w = depth_uint8.shape
        # Crop out top ceiling (10%) and bottom floor plane (floor_crop_ratio)
        top = int(h * 0.10)
        bottom = int(h * (1.0 - self.floor_crop_ratio))
        roi = depth_uint8[top:bottom, :]

        third = w // 3
        zones = [
            ("LEFT", self.fov_rad / 3.0, roi[:, :third]),
            ("CENTER", 0.0, roi[:, third : 2 * third]),
            ("RIGHT", -self.fov_rad / 3.0, roi[:, 2 * third :]),
        ]

        readings: List[SectorReading] = []
        for name, angle_rad, patch in zones:
            # 92nd percentile captures prominent close objects without single-pixel noise
            peak_intensity = float(np.percentile(patch, 92)) if patch.size > 0 else 0.0
            dist_m = self.intensity_to_meters(peak_intensity)
            readings.append(
                SectorReading(
                    sector_name=name,
                    angle_offset_rad=angle_rad,
                    min_distance_m=round(dist_m, 2),
                    is_blocked=dist_m < self.danger_distance_m,
                )
            )
        return readings
