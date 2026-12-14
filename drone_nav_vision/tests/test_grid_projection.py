"""Unit Tests verifying camera sector-to-world metric coordinate projection."""

import unittest
import numpy as np
from core.mapping.calibrator import Calibrator


class TestGridProjection(unittest.TestCase):
    def test_forward_projection(self):
        cal = Calibrator(width_m=20.0, height_m=20.0, fov_deg=75.0)
        # Drone at (5.0, 5.0) facing East (yaw = 0 rad), obstacle 2.0m dead ahead (angle = 0)
        ox, oy = cal.project_obstacle_to_world(5.0, 5.0, 0.0, 2.0, 0.0)
        self.assertAlmostEqual(ox, 7.0, places=4)
        self.assertAlmostEqual(oy, 5.0, places=4)

        # Drone facing North (yaw = pi/2), obstacle 3.0m dead ahead
        ox_n, oy_n = cal.project_obstacle_to_world(5.0, 5.0, np.pi / 2, 3.0, 0.0)
        self.assertAlmostEqual(ox_n, 5.0, places=4)
        self.assertAlmostEqual(oy_n, 8.0, places=4)


if __name__ == "__main__":
    unittest.main()
