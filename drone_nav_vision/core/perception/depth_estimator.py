"""Monocular Depth Estimator & INFERNO Heatmap Generator."""

from typing import Tuple
import cv2
import numpy as np


class DepthEstimator:
    """
    Converts a single RGB/BGR frame into a normalized inverse depth map (0..255)
    and a color-mapped heatmap. Uses Depth Anything V2 when enabled, or a fast
    real-time visual contrast/edge proxy for zero-latency CPU execution.
    """

    def __init__(self, use_transformers: bool = False, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"):
        self.use_transformers = use_transformers
        self.model_id = model_id
        self.pipe = None
        if self.use_transformers:
            self._load_depth_anything()

    def _load_depth_anything(self) -> None:
        try:
            from transformers import pipeline
            self.pipe = pipeline(task="depth-estimation", model=self.model_id)
        except Exception as exc:
            print(f"[DepthEstimator] Falling back to lightweight CPU depth proxy ({exc})")
            self.pipe = None

    def estimate(self, bgr_frame: np.ndarray, synthetic_depth_m: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            depth_uint8: 2D array (H, W) where 255 = very close, 0 = far away.
            heatmap_bgr: 3D BGR image colored with COLORMAP_INFERNO.
        """
        if synthetic_depth_m is not None:
            # Convert metric depth (0.4m .. 6.0m) into inverse 0..255 intensity
            clipped = np.clip(synthetic_depth_m, 0.4, 6.0)
            norm = ((6.0 - clipped) / (6.0 - 0.4) * 255.0).astype(np.uint8)
            heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
            return norm, heatmap

        if self.pipe is not None:
            from PIL import Image
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            result = self.pipe(Image.fromarray(rgb))
            depth_raw = np.array(result["depth"], dtype=np.float32)
            depth_uint8 = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            heatmap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
            return depth_uint8, heatmap

        # Fast CPU Proxy: combines vertical perspective cue + strong object contours/saturation
        h, w = bgr_frame.shape[:2]
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        edges = cv2.Canny(gray.astype(np.uint8), 60, 150).astype(np.float32)
        edges_blurred = cv2.GaussianBlur(edges, (21, 21), 0)

        # Vertical gradient (lower in frame tends to be closer)
        y_grad = np.linspace(20, 150, h, dtype=np.float32)[:, None]
        y_grad = np.repeat(y_grad, w, axis=1)

        combined = np.clip(0.55 * y_grad + 1.2 * edges_blurred, 0, 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(combined, cv2.COLORMAP_INFERNO)
        return combined, heatmap
