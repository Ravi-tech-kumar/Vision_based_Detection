"""Real-Time Path Watchdog: detects mid-flight obstacles on upcoming waypoints and triggers A* replanning."""

from typing import List, Tuple
from core.mapping.occupancy_grid import OccupancyGrid
from core.planning.astar_planner import AStarPlanner


class DynamicRerouter:
    """Monitors active waypoints and recomputes the route immediately if an obstacle blocks the path."""

    def __init__(self, planner: AStarPlanner, lookahead_waypoints: int = 4):
        self.planner = planner
        self.lookahead_waypoints = lookahead_waypoints
        self.replan_count = 0
        self.status = "READY"

    def check_and_replan(
        self,
        occ_grid: OccupancyGrid,
        drone_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        current_waypoints: List[Tuple[float, float]],
    ) -> Tuple[List[Tuple[float, float]], bool]:
        """
        Checks if any upcoming waypoint (or segment) intersects a newly mapped obstacle.
        Returns: (updated_waypoints, did_replan)
        """
        if not current_waypoints:
            new_path = self.planner.plan_world(occ_grid, drone_xy, goal_xy)
            self.status = "A* ACTIVE" if new_path else "BLOCKED - HOVER HOLD"
            return new_path, bool(new_path)

        upcoming = current_waypoints[: self.lookahead_waypoints]
        path_compromised = False

        for wx, wy in upcoming:
            if occ_grid.is_world_blocked(wx, wy):
                path_compromised = True
                break

        # Also check midpoint between drone and immediate next waypoint
        if not path_compromised and upcoming:
            nx, ny = upcoming[0]
            mid_x = 0.5 * (drone_xy[0] + nx)
            mid_y = 0.5 * (drone_xy[1] + ny)
            if occ_grid.is_world_blocked(mid_x, mid_y):
                path_compromised = True

        if path_compromised:
            new_path = self.planner.plan_world(occ_grid, drone_xy, goal_xy)
            self.replan_count += 1
            self.status = f"RE-ROUTED (#{self.replan_count})" if new_path else "BLOCKED - HOVER HOLD"
            return new_path, True

        self.status = "A* ACTIVE"
        return current_waypoints, False
