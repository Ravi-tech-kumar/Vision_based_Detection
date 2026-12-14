"""2D Metric Occupancy Grid with automatic propeller safety radius inflation."""

from typing import Tuple
import numpy as np


class OccupancyGrid:
    """
    Maintains a 2D NumPy grid where:
      0 = Free / Navigable space
      1 = Obstacle / Inflated safety buffer
    """

    def __init__(self, width_m: float = 20.0, height_m: float = 20.0, resolution_m: float = 0.2, inflation_m: float = 0.45):
        self.width_m = width_m
        self.height_m = height_m
        self.resolution_m = resolution_m
        self.inflation_m = inflation_m

        self.cols = int(round(width_m / resolution_m))
        self.rows = int(round(height_m / resolution_m))
        self.grid = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.raw_obstacles = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.inflation_cells = max(1, int(np.ceil(inflation_m / resolution_m)))

    def world_to_grid(self, x_m: float, y_m: float) -> Tuple[int, int]:
        col = int(np.clip(x_m / self.resolution_m, 0, self.cols - 1))
        row = int(np.clip(y_m / self.resolution_m, 0, self.rows - 1))
        return row, col

    def grid_to_world(self, row: int, col: int) -> Tuple[float, float]:
        x_m = (col + 0.5) * self.resolution_m
        y_m = (row + 0.5) * self.resolution_m
        return x_m, y_m

    def mark_obstacle_world(self, x_m: float, y_m: float, radius_m: float = 0.35) -> None:
        """Marks an obstacle and applies the drone safety inflation buffer around it."""
        center_r, center_c = self.world_to_grid(x_m, y_m)
        obj_cells = max(1, int(np.ceil(radius_m / self.resolution_m)))
        total_r = obj_cells + self.inflation_cells

        for dr in range(-total_r, total_r + 1):
            for dc in range(-total_r, total_r + 1):
                r = center_r + dr
                c = center_c + dc
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    dist_cells = np.hypot(dr, dc)
                    if dist_cells <= obj_cells:
                        self.raw_obstacles[r, c] = 1
                    if dist_cells <= total_r:
                        self.grid[r, c] = 1

    def is_world_blocked(self, x_m: float, y_m: float) -> bool:
        r, c = self.world_to_grid(x_m, y_m)
        return bool(self.grid[r, c] == 1)

    def clear(self) -> None:
        self.grid.fill(0)
        self.raw_obstacles.fill(0)
