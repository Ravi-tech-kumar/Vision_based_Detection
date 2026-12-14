"""Unit Tests verifying A* pathfinding and mid-flight dynamic re-routing."""

import unittest
from core.mapping.occupancy_grid import OccupancyGrid
from core.planning.astar_planner import AStarPlanner
from core.planning.dynamic_rerouter import DynamicRerouter


class TestDynamicRerouting(unittest.TestCase):
    def test_mid_flight_detour(self):
        occ = OccupancyGrid(width_m=20.0, height_m=20.0, resolution_m=0.2, inflation_m=0.4)
        planner = AStarPlanner()
        rerouter = DynamicRerouter(planner=planner, lookahead_waypoints=5)

        start = (2.0, 2.0)
        goal = (16.0, 16.0)
        initial_path = planner.plan_world(occ, start, goal)
        self.assertTrue(len(initial_path) > 0, "Initial A* path should be found")

        # Insert a sudden obstacle directly onto the 3rd upcoming waypoint
        blocker_x, blocker_y = initial_path[2]
        occ.mark_obstacle_world(blocker_x, blocker_y, radius_m=0.6)

        new_path, did_replan = rerouter.check_and_replan(occ, start, goal, initial_path)
        self.assertTrue(did_replan, "Dynamic rerouter must trigger when upcoming waypoint is blocked")
        self.assertEqual(rerouter.replan_count, 1)
        for wx, wy in new_path:
            self.assertFalse(occ.is_world_blocked(wx, wy), "Re-routed waypoint must be collision-free")


if __name__ == "__main__":
    unittest.main()
