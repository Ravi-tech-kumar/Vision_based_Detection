"""Handles 4-corner arena geofencing and drone-to-world coordinate projection."""

import json
from typing import List, Tuple
import numpy as np


class Calibrator:
    """Translates camera sector detections into 2D metric world coordinates (X, Y)."""

    def __init__(self, width_m: float = 20.0, height_m: float = 20.0, fov_deg: float = 75.0):
        self.width_m = width_m
        self.height_m = height_m
        self.fov_deg = fov_deg
        self.corners: List[Tuple[float, float]] = [
            (0.0, 0.0),
            (width_m, 0.0),
            (width_m, height_m),
            (0.0, height_m),
        ]

    @classmethod
    def from_json(cls, filepath: str) -> "Calibrator":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        corners = [tuple(pt) for pt in data["arena_corners_m"]]
        max_x = max(pt[0] for pt in corners)
        max_y = max(pt[1] for pt in corners)
        inst = cls(width_m=max_x, height_m=max_y, fov_deg=data.get("camera_fov_deg", 75.0))
        inst.corners = corners
        return inst

    def project_obstacle_to_world(
        self,
        drone_x: float,
        drone_y: float,
        drone_yaw_rad: float,
        distance_m: float,
        sector_angle_rad: float,
    ) -> Tuple[float, float]:
        """Computes world (X, Y) coordinates of an obstacle detected ahead of the drone."""
        world_angle = drone_yaw_rad + sector_angle_rad
        obs_x = drone_x + distance_m * float(np.cos(world_angle))
        obs_y = drone_y + distance_m * float(np.sin(world_angle))
        obs_x = float(np.clip(obs_x, 0.0, self.width_m - 1e-3))
        obs_y = float(np.clip(obs_y, 0.0, self.height_m - 1e-3))
        return obs_x, obs_y
