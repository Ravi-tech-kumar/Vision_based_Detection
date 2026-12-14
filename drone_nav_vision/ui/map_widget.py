"""Interactive Google Maps-Style 2D Top-Down Navigation Map & Occupancy Grid Widget."""

from typing import List, Optional, Tuple
import numpy as np
import pygame
from core.mapping.occupancy_grid import OccupancyGrid


class MapWidget:
    """Renders the 20m x 20m occupancy grid, inflated red obstacle zones, Start/End pins, A* path, and live drone trace."""

    def __init__(self, rect: pygame.Rect, occ_grid: OccupancyGrid):
        self.rect = rect
        self.occ_grid = occ_grid
        self.padding = 36
        self.map_area = pygame.Rect(
            rect.x + self.padding,
            rect.y + 42,
            rect.width - self.padding * 2,
            rect.height - 68,
        )

    def world_to_screen(self, x_m: float, y_m: float) -> Tuple[int, int]:
        nx = x_m / self.occ_grid.width_m
        ny = y_m / self.occ_grid.height_m
        sx = int(self.map_area.x + nx * self.map_area.width)
        # Flip Y so (0,0) is bottom-left like standard Cartesian maps
        sy = int(self.map_area.bottom - ny * self.map_area.height)
        return sx, sy

    def screen_to_world(self, sx: int, sy: int) -> Optional[Tuple[float, float]]:
        if not self.map_area.collidepoint(sx, sy):
            return None
        nx = (sx - self.map_area.x) / self.map_area.width
        ny = (self.map_area.bottom - sy) / self.map_area.height
        wx = float(np.clip(nx * self.occ_grid.width_m, 0.2, self.occ_grid.width_m - 0.2))
        wy = float(np.clip(ny * self.occ_grid.height_m, 0.2, self.occ_grid.height_m - 0.2))
        return round(wx, 2), round(wy, 2)

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        small_font: pygame.font.Font,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        planned_waypoints: List[Tuple[float, float]],
        traced_path: List[Tuple[float, float]],
        drone_pose: Tuple[float, float, float],
    ) -> None:
        pygame.draw.rect(surface, (24, 31, 42), self.rect, border_radius=8)
        pygame.draw.rect(surface, (52, 66, 88), self.rect, 1, border_radius=8)

        title = font.render("2D TOP-DOWN NAVIGATION MAP & OCCUPANCY GRID", True, (230, 238, 248))
        surface.blit(title, (self.rect.x + 14, self.rect.y + 12))

        pygame.draw.rect(surface, (17, 22, 30), self.map_area)

        # Draw grid lines every 2 meters
        for m in range(0, int(self.occ_grid.width_m) + 1, 2):
            sx, _ = self.world_to_screen(m, 0)
            pygame.draw.line(surface, (34, 43, 58), (sx, self.map_area.top), (sx, self.map_area.bottom), 1)
            lbl = small_font.render(f"{m}m", True, (130, 145, 165))
            surface.blit(lbl, (sx - 10, self.map_area.bottom + 4))

        for m in range(0, int(self.occ_grid.height_m) + 1, 2):
            _, sy = self.world_to_screen(0, m)
            pygame.draw.line(surface, (34, 43, 58), (self.map_area.left, sy), (self.map_area.right, sy), 1)
            lbl = small_font.render(f"{m}m", True, (130, 145, 165))
            surface.blit(lbl, (self.map_area.left - 28, sy - 6))

        # Draw Occupancy Grid cells (Inflated safety buffer + Core obstacle)
        cell_w = max(2, int(np.ceil(self.map_area.width / self.occ_grid.cols)))
        cell_h = max(2, int(np.ceil(self.map_area.height / self.occ_grid.rows)))
        occ_rows, occ_cols = np.where(self.occ_grid.grid == 1)
        for r, c in zip(occ_rows, occ_cols):
            wx, wy = self.occ_grid.grid_to_world(int(r), int(c))
            sx, sy = self.world_to_screen(wx, wy)
            color = (225, 65, 65) if self.occ_grid.raw_obstacles[r, c] == 1 else (125, 42, 48)
            pygame.draw.rect(surface, color, (sx - cell_w // 2, sy - cell_h // 2, cell_w, cell_h))

        # Draw Planned A* Route (Dashed blue-white line)
        if len(planned_waypoints) >= 1:
            pts = [self.world_to_screen(drone_pose[0], drone_pose[1])] + [
                self.world_to_screen(wx, wy) for wx, wy in planned_waypoints
            ]
            for i in range(len(pts) - 1):
                pygame.draw.line(surface, (80, 175, 255), pts[i], pts[i + 1], 2)
                pygame.draw.circle(surface, (140, 210, 255), pts[i + 1], 3)

        # Draw Traced Actual Flight Path (Solid glowing cyan)
        if len(traced_path) >= 2:
            t_pts = [self.world_to_screen(px, py) for px, py in traced_path]
            pygame.draw.lines(surface, (45, 240, 210), False, t_pts, 3)

        # Draw Start Pin (Green) and Destination Pin (Red)
        st_sx, st_sy = self.world_to_screen(*start_xy)
        pygame.draw.circle(surface, (45, 215, 115), (st_sx, st_sy), 7)
        surface.blit(small_font.render(f"START ({start_xy[0]:.1f},{start_xy[1]:.1f})", True, (110, 245, 160)), (st_sx + 8, st_sy - 8))

        gl_sx, gl_sy = self.world_to_screen(*goal_xy)
        pygame.draw.circle(surface, (245, 75, 85), (gl_sx, gl_sy), 8)
        surface.blit(small_font.render(f"GOAL ({goal_xy[0]:.1f},{goal_xy[1]:.1f})", True, (255, 135, 140)), (gl_sx + 8, gl_sy - 8))

        # Draw Drone Icon & Heading Vector
        dx, dy, yaw = drone_pose
        dr_sx, dr_sy = self.world_to_screen(dx, dy)
        nose_x = int(dr_sx + 16 * np.cos(yaw))
        nose_y = int(dr_sy - 16 * np.sin(yaw))
        pygame.draw.circle(surface, (255, 255, 255), (dr_sx, dr_sy), 7)
        pygame.draw.circle(surface, (30, 145, 255), (dr_sx, dr_sy), 4)
        pygame.draw.line(surface, (255, 220, 70), (dr_sx, dr_sy), (nose_x, nose_y), 3)
