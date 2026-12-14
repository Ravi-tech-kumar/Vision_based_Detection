"""
DroneNav-Vision: Main Entry Point
Integrates Virtual 3D Simulation, Real-World Webcam/Phone Camera Toggle,
Monocular Depth Heatmaps, 2D Occupancy Grid Mapping, and Dynamic A* Re-routing.
"""

import time
import numpy as np
import pygame
import yaml

from core.mapping.calibrator import Calibrator
from core.mapping.occupancy_grid import OccupancyGrid
from core.perception.depth_estimator import DepthEstimator
from core.perception.obstacle_extractor import ObstacleExtractor
from core.planning.astar_planner import AStarPlanner
from core.planning.dynamic_rerouter import DynamicRerouter
from core.sensors.camera_manager import CameraManager
from core.simulation.drone_controller import DroneController
from core.simulation.pybullet_world import PyBulletWorld
from ui.dashboard import DashboardUI


def load_config(path: str = "config/settings.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    cfg = load_config()
    arena_cfg = cfg["arena"]
    cam_cfg = cfg["camera"]
    perc_cfg = cfg["perception"]
    plan_cfg = cfg["planning"]

    calibrator = Calibrator(
        width_m=arena_cfg["width_m"],
        height_m=arena_cfg["height_m"],
        fov_deg=cam_cfg["horizontal_fov_deg"],
    )
    occ_grid = OccupancyGrid(
        width_m=arena_cfg["width_m"],
        height_m=arena_cfg["height_m"],
        resolution_m=arena_cfg["grid_resolution_m"],
        inflation_m=arena_cfg["safety_inflation_m"],
    )
    world = PyBulletWorld(
        width_m=arena_cfg["width_m"],
        height_m=arena_cfg["height_m"],
        use_pybullet_gui=cfg["simulation"]["use_pybullet_gui"],
    )
    cam_mgr = CameraManager(
        width=cam_cfg["frame_width"],
        height=cam_cfg["frame_height"],
        webcam_index=cam_cfg["webcam_index"],
        phone_url=cam_cfg["phone_stream_url"],
    )
    depth_est = DepthEstimator(
        use_transformers=perc_cfg["use_depth_anything_v2"],
        model_id=perc_cfg["model_id"],
    )
    extractor = ObstacleExtractor(
        fov_deg=cam_cfg["horizontal_fov_deg"],
        danger_distance_m=perc_cfg["danger_distance_m"],
        floor_crop_ratio=perc_cfg["floor_crop_ratio"],
    )
    planner = AStarPlanner()
    rerouter = DynamicRerouter(planner=planner, lookahead_waypoints=plan_cfg["lookahead_waypoints"])

    start_xy = (1.5, 1.5)
    goal_xy = (18.0, 17.5)
    drone = DroneController(
        start_xy=start_xy,
        cruise_z=arena_cfg["cruise_altitude_m"],
        max_speed=plan_cfg["max_speed_mps"],
    )
    waypoints = planner.plan_world(occ_grid, start_xy, goal_xy)
    click_sets_goal = True
    emergency_stop = False

    ui = DashboardUI(occ_grid)
    clock = pygame.time.Clock()
    running = True

    def spawn_dynamic_obstacle_ahead() -> None:
        obs_x = drone.x + 2.4 * float(np.cos(drone.yaw))
        obs_y = drone.y + 2.4 * float(np.sin(drone.yaw))
        world.spawn_obstacle(obs_x, obs_y, radius=0.65, is_dynamic=True)

    while running:
        dt = min(0.05, clock.tick(30) / 1000.0)
        fps = clock.get_fps() or 30.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    emergency_stop = not emergency_stop
                elif event.key == pygame.K_SPACE:
                    spawn_dynamic_obstacle_ahead()
                elif event.key == pygame.K_v:
                    cam_mgr.set_mode("VIRTUAL")
                elif event.key == pygame.K_c:
                    cam_mgr.set_mode("REAL")
                elif event.key == pygame.K_m:
                    drone.manual_mode = not drone.manual_mode
                elif event.key == pygame.K_r:
                    occ_grid.clear()
                    world.reset_default_obstacles()
                    drone.reset_position(*start_xy)
                    waypoints = planner.plan_world(occ_grid, start_xy, goal_xy)
                    emergency_stop = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if ui.buttons["MODE_VIRTUAL"].collidepoint(mx, my):
                    cam_mgr.set_mode("VIRTUAL")
                elif ui.buttons["MODE_REAL"].collidepoint(mx, my):
                    cam_mgr.set_mode("REAL")
                elif ui.buttons["SPAWN_OBS"].collidepoint(mx, my):
                    spawn_dynamic_obstacle_ahead()
                elif ui.buttons["MANUAL"].collidepoint(mx, my):
                    drone.manual_mode = not drone.manual_mode
                elif ui.buttons["RESET"].collidepoint(mx, my):
                    occ_grid.clear()
                    world.reset_default_obstacles()
                    drone.reset_position(*start_xy)
                    waypoints = planner.plan_world(occ_grid, start_xy, goal_xy)
                    emergency_stop = False
                elif ui.buttons["STOP"].collidepoint(mx, my):
                    emergency_stop = not emergency_stop
                else:
                    clicked_world = ui.map_widget.screen_to_world(mx, my)
                    if clicked_world is not None:
                        if click_sets_goal:
                            goal_xy = clicked_world
                        else:
                            start_xy = clicked_world
                            drone.reset_position(*start_xy)
                        click_sets_goal = not click_sets_goal
                        waypoints = planner.plan_world(occ_grid, (drone.x, drone.y), goal_xy)

        # 1. Capture Virtual or Real-World Frame
        virt_rgb, virt_depth_m = world.render_onboard_camera(
            drone.x, drone.y, drone.z, drone.yaw, cam_cfg["frame_width"], cam_cfg["frame_height"], cam_cfg["horizontal_fov_deg"]
        )
        active_rgb = cam_mgr.get_frame(virt_rgb)
        depth_uint8, heatmap_bgr = depth_est.estimate(
            active_rgb,
            synthetic_depth_m=virt_depth_m if cam_mgr.mode == "VIRTUAL" else None,
        )

        # 2. Extract Left/Center/Right Sector Distances & Update 2D Occupancy Grid
        sector_readings = extractor.analyze_sectors(depth_uint8)
        for reading in sector_readings:
            if reading.is_blocked:
                ox, oy = calibrator.project_obstacle_to_world(
                    drone.x, drone.y, drone.yaw, reading.min_distance_m, reading.angle_offset_rad
                )
                occ_grid.mark_obstacle_world(ox, oy, radius_m=0.35)

        # 3. Dynamic Mid-Flight Re-routing Watchdog & Flight Control
        if emergency_stop:
            drone.status = "EMERGENCY HOVER"
        elif drone.manual_mode:
            keys = pygame.key.get_pressed()
            fwd = float(keys[pygame.K_w]) - float(keys[pygame.K_s])
            strafe = float(keys[pygame.K_a]) - float(keys[pygame.K_d])
            turn = float(keys[pygame.K_q]) - float(keys[pygame.K_e])
            drone.step_manual(fwd, strafe, turn, dt, (arena_cfg["width_m"], arena_cfg["height_m"]))
        else:
            waypoints, _ = rerouter.check_and_replan(occ_grid, (drone.x, drone.y), goal_xy, waypoints)
            waypoints = drone.step_autonomous(waypoints, dt, plan_cfg["waypoint_reach_radius_m"])

        # 4. Render Split-Screen Mission Control UI
        ui.render(
            camera_mode=cam_mgr.mode,
            drone_status=drone.status,
            planner_status=rerouter.status,
            fps=fps,
            rgb_frame=active_rgb,
            heatmap_frame=heatmap_bgr,
            sector_readings=sector_readings,
            start_xy=start_xy,
            goal_xy=goal_xy,
            planned_waypoints=waypoints,
            traced_path=drone.traced_path,
            drone_pose=(drone.x, drone.y, drone.yaw),
        )

    cam_mgr.shutdown()
    pygame.quit()


if __name__ == "__main__":
    main()
