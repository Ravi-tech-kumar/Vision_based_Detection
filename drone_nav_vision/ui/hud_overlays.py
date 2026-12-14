"""Telemetry HUD widgets and Left/Center/Right obstacle proximity status bars."""

from typing import List
import pygame
from core.perception.obstacle_extractor import SectorReading


def draw_sector_bars(surface: pygame.Surface, rect: pygame.Rect, readings: List[SectorReading], font: pygame.font.Font) -> None:
    """Draws color-coded Left, Center, and Right obstacle proximity badges below the heatmap."""
    if not readings:
        return
    gap = 8
    box_w = (rect.width - gap * 2) // 3
    for idx, r in enumerate(readings):
        bx = rect.x + idx * (box_w + gap)
        box = pygame.Rect(bx, rect.y, box_w, rect.height)
        bg = (145, 38, 48) if r.is_blocked else (28, 105, 72)
        border = (255, 95, 105) if r.is_blocked else (70, 215, 145)
        pygame.draw.rect(surface, bg, box, border_radius=5)
        pygame.draw.rect(surface, border, box, 1, border_radius=5)

        state_txt = f"{r.min_distance_m:.1f}m" if r.is_blocked else "CLEAR"
        label = font.render(f"{r.sector_name}: {state_txt}", True, (245, 248, 252))
        surface.blit(label, (box.x + (box.width - label.get_width()) // 2, box.y + (box.height - label.get_height()) // 2))
