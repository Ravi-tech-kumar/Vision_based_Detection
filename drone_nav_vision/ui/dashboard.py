"""Split-Screen Pygame Mission Control Dashboard for DroneNav-Vision."""

from typing import Dict, List, Tuple
import cv2
import numpy as np
import pygame
from core.mapping.occupancy_grid import OccupancyGrid
from core.perception.obstacle_extractor import SectorReading
from ui.hud_overlays import draw_sector_bars
from ui.map_widget import MapWidget


class DashboardUI:
    """Renders top controls, live onboard/webcam RGB feed, real-time depth heatmap, and 2D navigation map."""

    def __init__(self, occ_grid: OccupancyGrid, width: int = 1240, height: int = 740):
        pygame.init()
        pygame.display.set_caption("DroneNav-Vision | Vision-Based Obstacle Avoidance & Autonomous Navigation")
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        self.title_font = pygame.font.SysFont("Segoe UI", 18, bold=True)
        self.font = pygame.font.SysFont("Segoe UI", 14, bold=True)
        self.small_font = pygame.font.SysFont("Segoe UI", 12)

        self.map_widget = MapWidget(pygame.Rect(500, 95, 720, 625), occ_grid)
        self.buttons: Dict[str, pygame.Rect] = {
            "MODE_VIRTUAL": pygame.Rect(340, 14, 150, 32),
            "MODE_REAL": pygame.Rect(500, 14, 165, 32),
            "SPAWN_OBS": pygame.Rect(740, 14, 155, 32),
            "MANUAL": pygame.Rect(905, 14, 115, 32),
            "RESET": pygame.Rect(1030, 14, 90, 32),
            "STOP": pygame.Rect(1130, 14, 90, 32),
        }

    @staticmethod
    def _cv_to_surface(bgr_img: np.ndarray, target_size: Tuple[int, int]) -> pygame.Surface:
        resized = cv2.resize(bgr_img, target_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))

    def render(
        self,
        camera_mode: str,
        drone_status: str,
        planner_status: str,
        fps: float,
        rgb_frame: np.ndarray,
        heatmap_frame: np.ndarray,
        sector_readings: List[SectorReading],
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        planned_waypoints: List[Tuple[float, float]],
        traced_path: List[Tuple[float, float]],
        drone_pose: Tuple[float, float, float],
    ) -> None:
        self.screen.fill((15, 20, 28))

        # Top Header Bar
        pygame.draw.rect(self.screen, (22, 29, 40), (0, 0, self.width, 58))
        brand = self.title_font.render("DroneNav-Vision | Control Center", True, (240, 246, 255))
        self.screen.blit(brand, (18, 18))

        for name, rect in self.buttons.items():
            active = (name == "MODE_VIRTUAL" and camera_mode == "VIRTUAL") or (
                name == "MODE_REAL" and camera_mode == "REAL"
            )
            bg = (36, 125, 225) if active else (42, 52, 68)
            if name == "STOP":
                bg = (185, 45, 55)
            elif name == "SPAWN_OBS":
                bg = (195, 115, 30)
            pygame.draw.rect(self.screen, bg, rect, border_radius=5)
            label_map = {
                "MODE_VIRTUAL": "VIRTUAL WORLD",
                "MODE_REAL": "REAL CAMERA",
                "SPAWN_OBS": "+ SPAWN OBSTACLE",
                "MANUAL": "MANUAL (M)",
                "RESET": "RESET (R)",
                "STOP": "E-STOP",
            }
            lbl = self.small_font.render(label_map[name], True, (250, 252, 255))
            self.screen.blit(lbl, (rect.x + (rect.width - lbl.get_width()) // 2, rect.y + 8))

        # Status Telemetry Strip
        status_txt = (
            f"MODE: {camera_mode}   |   DRONE: {drone_status}   |   "
            f"PLANNER: {planner_status}   |   FPS: {fps:.1f}   |   "
            f"CLICK MAP TO SET START / DESTINATION"
        )
        self.screen.blit(self.small_font.render(status_txt, True, (135, 215, 185)), (20, 68))

        # Left Panel 1: Live Camera Feed
        cam_panel = pygame.Rect(20, 95, 460, 290)
        pygame.draw.rect(self.screen, (24, 31, 42), cam_panel, border_radius=8)
        self.screen.blit(self.font.render(f"LIVE CAMERA FEED ({camera_mode})", True, (230, 238, 248)), (32, 104))
        self.screen.blit(self._cv_to_surface(rgb_frame, (436, 245)), (32, 130))

        # Left Panel 2: Real-Time Depth Heatmap & Sector Proximity Bars
        heat_panel = pygame.Rect(20, 398, 460, 322)
        pygame.draw.rect(self.screen, (24, 31, 42), heat_panel, border_radius=8)
        self.screen.blit(self.font.render("REAL-TIME DEPTH HEATMAP (INFERNO)", True, (230, 238, 248)), (32, 407))
        self.screen.blit(self._cv_to_surface(heatmap_frame, (436, 235)), (32, 433))
        draw_sector_bars(self.screen, pygame.Rect(32, 678, 436, 30), sector_readings, self.small_font)

        # Right Panel: Interactive 2D Navigation Map
        self.map_widget.draw(
            self.screen,
            self.font,
            self.small_font,
            start_xy,
            goal_xy,
            planned_waypoints,
            traced_path,
            drone_pose,
        )
        pygame.display.flip()
