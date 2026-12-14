"""Multiplexer switching seamlessly between Virtual Drone Camera and Real-World Camera."""

from typing import Optional
import cv2
import numpy as np
from core.sensors.phone_stream_client import ThreadedCameraClient


class CameraManager:
    """Provides a unified BGR/RGB frame stream regardless of active camera mode."""

    def __init__(self, width: int = 320, height: int = 240, webcam_index: int = 0, phone_url: str = ""):
        self.width = width
        self.height = height
        self.mode = "VIRTUAL"  # "VIRTUAL" or "REAL"
        source = phone_url if phone_url.strip() else webcam_index
        self.real_client = ThreadedCameraClient(source=source, width=width, height=height)
        self.real_available = False

    def set_mode(self, mode: str) -> str:
        mode = mode.upper()
        if mode == "REAL":
            if not self.real_client.running:
                self.real_available = self.real_client.start()
            self.mode = "REAL"
        else:
            self.mode = "VIRTUAL"
        return self.mode

    def get_frame(self, virtual_frame: Optional[np.ndarray] = None) -> np.ndarray:
        if self.mode == "REAL":
            frame = self.real_client.read()
            if frame is not None:
                return frame
            return self._generate_fallback_real_frame()

        if virtual_frame is not None:
            return cv2.resize(virtual_frame, (self.width, self.height))
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def _generate_fallback_real_frame(self) -> np.ndarray:
        """Generates a synthetic indoor test scene if no physical webcam/phone is attached."""
        canvas = np.full((self.height, self.width, 3), (48, 52, 60), dtype=np.uint8)
        cv2.rectangle(canvas, (0, int(self.height * 0.65)), (self.width, self.height), (72, 76, 84), -1)
        # Simulated cardboard box obstacle in center-right
        cv2.rectangle(canvas, (150, 95), (215, 175), (60, 120, 185), -1)
        cv2.rectangle(canvas, (150, 95), (215, 175), (40, 200, 255), 2)
        cv2.putText(canvas, "NO WEBCAM - DEMO ROOM FEED", (18, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 230, 255), 1)
        return canvas

    def shutdown(self) -> None:
        self.real_client.stop()
