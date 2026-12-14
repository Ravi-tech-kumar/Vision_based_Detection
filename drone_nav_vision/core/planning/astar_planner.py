"""Fast 8-connected A* Pathfinding Engine on the 2D Occupancy Grid."""

import heapq
from typing import Dict, List, Optional, Tuple
import numpy as np
from core.mapping.occupancy_grid import OccupancyGrid


class AStarPlanner:
    """Computes shortest obstacle-free waypoints in <10ms on a 100x100 grid."""

    NEIGHBORS = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414),
    ]

    def plan_world(
        self,
        occ_grid: OccupancyGrid,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
    ) -> List[Tuple[float, float]]:
        start_rc = occ_grid.world_to_grid(*start_xy)
        goal_rc = occ_grid.world_to_grid(*goal_xy)

        if occ_grid.grid[goal_rc] == 1:
            goal_rc = self._find_nearest_free(occ_grid, goal_rc)
            if goal_rc is None:
                return []

        if occ_grid.grid[start_rc] == 1:
            start_rc = self._find_nearest_free(occ_grid, start_rc)
            if start_rc is None:
                return []

        path_rc = self._astar_grid(occ_grid.grid, start_rc, goal_rc)
        if not path_rc:
            return []

        # Downsample dense grid cells into clean waypoints every 3 cells
        waypoints = [occ_grid.grid_to_world(r, c) for r, c in path_rc[::3]]
        end_world = occ_grid.grid_to_world(*goal_rc)
        if not waypoints or waypoints[-1] != end_world:
            waypoints.append(end_world)
        return waypoints

    def _find_nearest_free(self, occ_grid: OccupancyGrid, rc: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        r0, c0 = rc
        for radius in range(1, 15):
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    r, c = r0 + dr, c0 + dc
                    if 0 <= r < occ_grid.rows and 0 <= c < occ_grid.cols and occ_grid.grid[r, c] == 0:
                        return (r, c)
        return None

    def _astar_grid(
        self,
        grid: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        rows, cols = grid.shape
        open_heap: List[Tuple[float, Tuple[int, int]]] = [(0.0, start)]
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {start: 0.0}

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            cr, cc = current
            for dr, dc, step_cost in self.NEIGHBORS:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                    tentative_g = g_score[current] + step_cost
                    neighbor = (nr, nc)
                    if tentative_g < g_score.get(neighbor, float("inf")):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        h = float(np.hypot(goal[0] - nr, goal[1] - nc))
                        heapq.heappush(open_heap, (tentative_g + h, neighbor))
        return []
