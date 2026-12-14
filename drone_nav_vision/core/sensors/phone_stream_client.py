"""Threaded OpenCV video reader for USB Webcams and Smartphone IP streams."""

import threading
import time
from typing import Optional, Union
import cv2
import numpy as np


class ThreadedCameraClient:
    """Continuously grabs the latest frame in a background thread to eliminate buffer lag."""

    def __init__(self, source: Union[int, str] = 0, width: int = 320, height: int = 240):
        self.source = source
        self.width = width
        self.height = height
        self.cap: Optional[cv2.VideoCapture] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.running = False
        self.connected = False
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        if self.running:
            return self.connected
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap or not self.cap.isOpened():
            self.connected = False
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.connected = True
        self.running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def _capture_loop(self) -> None:
        while self.running and self.cap is not None:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                resized = cv2.resize(frame, (self.width, self.height))
                with self._lock:
                    self.latest_frame = resized
            else:
                time.sleep(0.02)

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def stop(self) -> None:
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self.cap is not None:
            self.cap.release()
        self.connected = False
