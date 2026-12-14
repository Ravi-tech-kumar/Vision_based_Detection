"""3D Drone Simulation Arena with PyBullet integration and built-in kinematic/raycast fallback."""

from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np


@dataclass
class Obstacle3D:
    obs_id: int
    x: float
    y: float
    radius: float
    height: float
    color_bgr: Tuple[int, int, int]
    is_dynamic: bool = False


class PyBulletWorld:
    """
    Simulates a 20m x 20m 3D drone arena with static and dynamically spawned obstacles,
    rendering an onboard first-person RGB view and ground-truth metric depth buffer.
    """

    def __init__(self, width_m: float = 20.0, height_m: float = 20.0, use_pybullet_gui: bool = False):
        self.width_m = width_m
        self.height_m = height_m
        self.obstacles: List[Obstacle3D] = []
        self._next_id = 1
        self.pb_client = None

        if use_pybullet_gui:
            try:
                import pybullet as p
                import pybullet_data
                self.pb_client = p.connect(p.GUI)
                p.setAdditionalSearchPath(pybullet_data.getDataPath())
                p.setGravity(0, 0, -9.81)
                p.loadURDF("plane.urdf")
            except Exception:
                self.pb_client = None

        self.reset_default_obstacles()

    def reset_default_obstacles(self) -> None:
        self.obstacles.clear()
        self._next_id = 1
        presets = [
            (5.0, 5.5, 0.75, 2.5, (50, 60, 210)),
            (8.5, 11.0, 0.85, 2.8, (45, 175, 230)),
            (13.0, 7.5, 0.90, 2.4, (200, 120, 50)),
            (11.5, 15.0, 0.75, 2.6, (50, 60, 210)),
            (15.5, 13.0, 0.80, 2.5, (60, 190, 110)),
            (4.5, 14.0, 0.70, 2.2, (45, 175, 230)),
        ]
        for x, y, r, h, col in presets:
            self.spawn_obstacle(x, y, radius=r, height=h, color_bgr=col, is_dynamic=False)

    def spawn_obstacle(
        self,
        x: float,
        y: float,
        radius: float = 0.65,
        height: float = 2.4,
        color_bgr: Tuple[int, int, int] = (35, 55, 235),
        is_dynamic: bool = True,
    ) -> Obstacle3D:
        obs = Obstacle3D(
            obs_id=self._next_id,
            x=float(np.clip(x, 1.0, self.width_m - 1.0)),
            y=float(np.clip(y, 1.0, self.height_m - 1.0)),
            radius=radius,
            height=height,
            color_bgr=color_bgr,
            is_dynamic=is_dynamic,
        )
        self._next_id += 1
        self.obstacles.append(obs)
        return obs

    def render_onboard_camera(
        self,
        drone_x: float,
        drone_y: float,
        drone_z: float,
        drone_yaw_rad: float,
        width: int = 320,
        height: int = 240,
        fov_deg: float = 75.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Renders a fast 3D perspective RGB view and corresponding metric depth buffer (in meters)
        from the drone's onboard camera pose.
        """
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        horizon = int(height * 0.48)
        rgb[:horizon, :] = (165, 125, 95)     # Sky
        rgb[horizon:, :] = (82, 86, 92)       # Arena floor

        # Ground perspective grid lines
        for row in range(horizon + 8, height, 18):
            cv2.line(rgb, (0, row), (width, row), (102, 106, 114), 1)

        depth_m = np.full((height, width), 6.0, dtype=np.float32)
        fov_rad = np.deg2rad(fov_deg)
        focal_px = (width / 2.0) / np.tan(fov_rad / 2.0)

        # Sort obstacles back-to-front (painter's algorithm)
        visible = []
        for obs in self.obstacles:
            dx = obs.x - drone_x
            dy = obs.y - drone_y
            dist = float(np.hypot(dx, dy))
            if dist < 0.25 or dist > 9.0:
                continue
            angle_to_obs = float(np.arctan2(dy, dx))
            rel_angle = (angle_to_obs - drone_yaw_rad + np.pi) % (2 * np.pi) - np.pi
            if abs(rel_angle) <= (fov_rad * 0.65):
                forward_dist = max(0.3, dist * float(np.cos(rel_angle)))
                visible.append((forward_dist, rel_angle, obs))

        visible.sort(key=lambda item: item[0], reverse=True)

        for forward_dist, rel_angle, obs in visible:
            screen_x = int(width / 2.0 - np.tan(rel_angle) * focal_px)
            half_w_px = max(6, int((obs.radius / forward_dist) * focal_px))
            top_h_px = int(((obs.height - drone_z) / forward_dist) * focal_px)
            bot_h_px = int((drone_z / forward_dist) * focal_px)

            x1 = max(0, screen_x - half_w_px)
            x2 = min(width - 1, screen_x + half_w_px)
            y1 = max(0, horizon - top_h_px)
            y2 = min(height - 1, horizon + bot_h_px)

            if x2 > x1 and y2 > y1:
                shade = max(0.35, min(1.0, 1.15 - forward_dist / 8.5))
                shaded_col = tuple(int(c * shade) for c in obs.color_bgr)
                cv2.rectangle(rgb, (x1, y1), (x2, y2), shaded_col, -1)
                border_col = (0, 235, 255) if obs.is_dynamic else (30, 30, 35)
                cv2.rectangle(rgb, (x1, y1), (x2, y2), border_col, 2 if obs.is_dynamic else 1)
                depth_m[y1:y2, x1:x2] = np.minimum(depth_m[y1:y2, x1:x2], forward_dist)

        # HUD overlay
        cv2.putText(
            rgb,
            f"ALT:{drone_z:.1f}m | POS:({drone_x:.1f},{drone_y:.1f}) | HDG:{int(np.rad2deg(drone_yaw_rad))%360}d",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 250, 255),
            1,
        )
        return rgb, depth_m
