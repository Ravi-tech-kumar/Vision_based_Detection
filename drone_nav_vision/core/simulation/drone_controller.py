"""Quadcopter PID Waypoint Follower & Manual Override Flight Controller."""

from typing import List, Tuple
import numpy as np


class DroneController:
    """Controls drone kinematics (x, y, z, yaw) smoothly toward A* waypoints or manual WASD input."""

    def __init__(self, start_xy: Tuple[float, float] = (1.5, 1.5), cruise_z: float = 1.5, max_speed: float = 2.2):
        self.x, self.y = start_xy
        self.z = cruise_z
        self.yaw = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.max_speed = max_speed
        self.manual_mode = False
        self.status = "IDLE"
        self.traced_path: List[Tuple[float, float]] = [(self.x, self.y)]

    def reset_position(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.traced_path = [(self.x, self.y)]
        self.status = "READY"

    def step_autonomous(
        self,
        waypoints: List[Tuple[float, float]],
        dt: float,
        reach_radius: float = 0.35,
    ) -> List[Tuple[float, float]]:
        if not waypoints:
            self.vx = 0.0
            self.vy = 0.0
            self.status = "HOVER HOLD"
            return waypoints

        tx, ty = waypoints[0]
        dx = tx - self.x
        dy = ty - self.y
        dist = float(np.hypot(dx, dy))

        if dist <= reach_radius:
            waypoints.pop(0)
            if not waypoints:
                self.vx = 0.0
                self.vy = 0.0
                self.status = "GOAL REACHED"
                return waypoints
            tx, ty = waypoints[0]
            dx = tx - self.x
            dy = ty - self.y
            dist = float(np.hypot(dx, dy))

        desired_yaw = float(np.arctan2(dy, dx))
        yaw_err = (desired_yaw - self.yaw + np.pi) % (2 * np.pi) - np.pi
        self.yaw += np.clip(yaw_err, -4.5 * dt, 4.5 * dt)

        speed = min(self.max_speed, max(0.65, dist * 1.8))
        self.vx = (dx / max(dist, 1e-5)) * speed
        self.vy = (dy / max(dist, 1e-5)) * speed

        self.x += self.vx * dt
        self.y += self.vy * dt
        self.status = "AUTONOMOUS FLYING"
        self._record_trace()
        return waypoints

    def step_manual(self, forward: float, strafe: float, turn_yaw: float, dt: float, bounds: Tuple[float, float]) -> None:
        self.yaw += turn_yaw * 2.2 * dt
        world_vx = (forward * np.cos(self.yaw) - strafe * np.sin(self.yaw)) * self.max_speed
        world_vy = (forward * np.sin(self.yaw) + strafe * np.cos(self.yaw)) * self.max_speed
        self.vx = float(world_vx)
        self.vy = float(world_vy)
        self.x = float(np.clip(self.x + self.vx * dt, 0.2, bounds[0] - 0.2))
        self.y = float(np.clip(self.y + self.vy * dt, 0.2, bounds[1] - 0.2))
        self.status = "MANUAL OVERRIDE"
        if abs(forward) > 0.01 or abs(strafe) > 0.01:
            self._record_trace()

    def _record_trace(self) -> None:
        last_x, last_y = self.traced_path[-1]
        if np.hypot(self.x - last_x, self.y - last_y) >= 0.12:
            self.traced_path.append((self.x, self.y))
