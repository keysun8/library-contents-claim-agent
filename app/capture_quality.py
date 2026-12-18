from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass
class FrameQuality:
    sharpness: float
    glare_ratio: float
    is_blurry: bool
    has_glare: bool
    feedback: str | None


def assess_frame_quality(
    frame_bgr: np.ndarray,
    blur_threshold: float = 28.0,
    glare_threshold: float = 0.14,
) -> FrameQuality:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_ratio = float(np.mean(gray > 245))

    is_blurry = sharpness < blur_threshold
    has_glare = glare_ratio > glare_threshold

    feedback = None
    if is_blurry:
        feedback = "Frame looks blurry or dim — slow down slightly and hold steady on this shelf."
    elif has_glare:
        feedback = "Strong glare detected — tilt the camera slightly so spine text is clear."

    return FrameQuality(
        sharpness=sharpness,
        glare_ratio=glare_ratio,
        is_blurry=is_blurry,
        has_glare=has_glare,
        feedback=feedback,
    )


class KeyframeCollector:
    """Saves sharp, genuinely distinct keyframes (12-20 per full room sweep)."""

    def __init__(
        self,
        out_dir: Path,
        min_scene_change: float = 0.28,
        min_interval_s: float = 3.5,
        max_keyframes: int = 18,
    ):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.min_scene_change = min_scene_change
        self.min_interval_s = min_interval_s
        self.max_keyframes = max_keyframes
        self.prev_hist: np.ndarray | None = None
        self.last_save_ts: float = -999.0
        self.saved_frames: list[dict] = []

    def consider(self, frame_bgr: np.ndarray, timestamp_s: float) -> tuple[FrameQuality, str | None]:
        quality = assess_frame_quality(frame_bgr)

        if len(self.saved_frames) >= self.max_keyframes:
            return quality, None

        if (timestamp_s - self.last_save_ts) < self.min_interval_s:
            return quality, None

        # Blur before computing histogram so low-light camera grain doesn't look like motion
        small = cv2.resize(frame_bgr, (320, 180))
        blurred = cv2.GaussianBlur(small, (11, 11), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        is_distinct = True
        if self.prev_hist is not None:
            corr = cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL)
            is_distinct = (1.0 - corr) >= self.min_scene_change

        first_frame = len(self.saved_frames) == 0
        if (first_frame or is_distinct) and quality.sharpness >= 15.0:
            idx = len(self.saved_frames) + 1
            filename = f"frame_{idx:04d}_t{timestamp_s:.1f}s.jpg"
            path = self.out_dir / filename
            cv2.imwrite(str(path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.prev_hist = hist
            self.last_save_ts = timestamp_s
            frame_ref = str(path)
            self.saved_frames.append({
                "frame_ref": frame_ref,
                "timestamp_s": round(timestamp_s, 1),
                "sharpness": round(quality.sharpness, 1),
            })
            return quality, frame_ref

        return quality, None