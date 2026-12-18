from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from app.schemas import RoomMeasurement

SQM_TO_SQFT = 10.7639104


@dataclass
class DepthResult:
    depth_m: np.ndarray     # (H, W) meters
    focal_px: float         # horizontal focal length in pixels
    scale_factor: float     # calibration scalar (1.0 if uncalibrated)
    scale_method: str


class MetricDepthEstimator:
    """
    Metric depth + focal estimator with automatic ArUco physical anchor
    calibration for auditable room and spine measurements.
    Uses Apple Depth Pro 2 if installed, otherwise falls back to
    Depth-Anything-V2-Metric-Indoor-Base (4 GB VRAM safe).
    """

    def __init__(self, aruco_size_cm: float = 10.0):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.aruco_size_m = aruco_size_cm / 100.0
        self.scale_factor = 1.0
        self.backend = ""
        self.scale_method = ""
        self._load_depth_model()

    def _load_depth_model(self) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        try:
            import depth_pro
            self.backend = "depth_pro"
            self.scale_method = "apple_depth_pro_2_metric_focal"
            self.model, self.transform = depth_pro.create_model_and_transforms(
                device=self.device,
                precision=torch.float16 if self.device.type == "cuda" else torch.float32,
            )
            self.model.eval()
        except ImportError:
            self.backend = "hf_metric"
            self.scale_method = "depth_anything_v2_metric_indoor_base"
            model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
            self.processor = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    @torch.inference_mode()
    def predict(self, frame_path: Path) -> DepthResult:
        bgr = cv2.imread(str(frame_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image frame: {frame_path}")
        h, w = bgr.shape[:2]

        if self.backend == "depth_pro":
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img_t = self.transform(Image.fromarray(rgb)).to(self.device)
            pred = self.model.infer(img_t)
            depth_m = pred["depth"].cpu().numpy().astype(np.float32)
            focal_px = float(pred["focallength_px"].item())
        else:
            pil_img = Image.open(frame_path).convert("RGB")
            inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
            out = self.model(**inputs)
            depth_t = torch.nn.functional.interpolate(
                out.predicted_depth.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            depth_m = depth_t.cpu().numpy().astype(np.float32)
            # Standard smartphone ~65 deg horizontal FOV fallback
            focal_px = float(w / (2.0 * np.tan(np.deg2rad(65.0 / 2.0))))

        depth_m = np.clip(np.nan_to_num(depth_m, nan=1.0), 0.1, 20.0)

        # Attempt automatic ArUco physical scale calibration if marker is visible
        self._try_aruco_calibration(bgr, depth_m, focal_px)

        return DepthResult(
            depth_m=depth_m * self.scale_factor,
            focal_px=focal_px,
            scale_factor=self.scale_factor,
            scale_method=self.scale_method,
        )

    def _try_aruco_calibration(self, bgr: np.ndarray, depth_m: np.ndarray, focal_px: float) -> None:
        if not hasattr(cv2, "aruco"):
            return

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(bgr)
        if ids is None or len(corners) == 0:
            return

        pts = corners[0][0]  # (4, 2)
        side_px = float(np.mean([
            np.linalg.norm(pts[0] - pts[1]),
            np.linalg.norm(pts[1] - pts[2]),
            np.linalg.norm(pts[2] - pts[3]),
            np.linalg.norm(pts[3] - pts[0]),
        ]))
        cx, cy = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
        h, w = depth_m.shape[:2]
        patch = depth_m[max(0, cy - 5):min(h, cy + 5), max(0, cx - 5):min(w, cx + 5)]
        if patch.size == 0:
            return

        z_pred = float(np.median(patch))
        if z_pred > 0.1 and side_px > 10:
            pred_size_m = (side_px * z_pred) / focal_px
            ratio = self.aruco_size_m / pred_size_m
            if 0.5 < ratio < 2.0:
                self.scale_factor = float(ratio)
                base = "depth_pro_2" if self.backend == "depth_pro" else "depth_anything_v2"
                self.scale_method = f"{base}_calibrated_aruco_{int(self.aruco_size_m * 100)}cm"

    @staticmethod
    def measure_spine_cm(
        px_height: float, px_thickness: float, mask: np.ndarray, depth_res: DepthResult
    ) -> tuple[float, float]:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return 0.0, 0.0
        z_m = float(np.median(depth_res.depth_m[ys, xs]))
        cm_per_px = (z_m / depth_res.focal_px) * 100.0
        return round(px_height * cm_per_px, 1), round(px_thickness * cm_per_px, 1)

    @staticmethod
    def measure_box_dims_cm(
        bbox_xyxy: tuple[int, int, int, int], mask: np.ndarray, depth_res: DepthResult
    ) -> tuple[float, float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return 0.0, 0.0, 0.0
        z_vals = depth_res.depth_m[ys, xs]
        z_med = float(np.median(z_vals))
        z_depth_span = float(np.percentile(z_vals, 90) - np.percentile(z_vals, 10))
        cm_per_px = (z_med / depth_res.focal_px) * 100.0
        w_cm = round((x2 - x1) * cm_per_px, 1)
        h_cm = round((y2 - y1) * cm_per_px, 1)
        d_cm = round(max(z_depth_span * 100.0, 5.0), 1)
        return w_cm, h_cm, d_cm


def estimate_room_surface_area(
    depth_results: list[DepthResult],
    shelf_masks_per_frame: list[list[np.ndarray]],
) -> RoomMeasurement:
    """
    Aggregates metric depth across wall/floor keyframes to estimate room L, W, H,
    floor area, wall area, and shelved wall area.
    """
    if not depth_results:
        return RoomMeasurement(scale_method="none", confidence=0.0)

    wall_distances = []
    ceiling_heights = []
    shelved_area_m2 = 0.0

    for d_res, shelf_masks in zip(depth_results, shelf_masks_per_frame):
        depth = d_res.depth_m
        h, w = depth.shape
        # Mid-band horizontal depth distribution approximates distances to opposite walls
        mid_band = depth[int(h * 0.35):int(h * 0.65), :]
        wall_distances.append(float(np.percentile(mid_band, 85)))

        # Estimate visible vertical span from top/bottom rows at median wall depth
        z_wall = float(np.median(mid_band))
        v_span_m = (h * z_wall) / d_res.focal_px
        ceiling_heights.append(v_span_m)

        # Project segmented bookshelf pixel areas into m^2
        for smask in shelf_masks:
            ys, xs = np.where(smask > 0)
            if len(xs) > 50:
                z_s = float(np.median(depth[ys, xs]))
                pixel_area_m2 = (z_s / d_res.focal_px) ** 2
                shelved_area_m2 += len(xs) * pixel_area_m2

    # Robust room span estimates from sweep percentiles
    dists_sorted = sorted(wall_distances)
    length_m = round(float(np.percentile(dists_sorted, 90)) * 1.15, 2)
    width_m = round(float(np.percentile(dists_sorted, 50)) * 1.10, 2)
    height_m = round(float(np.clip(np.percentile(ceiling_heights, 85), 2.2, 4.2)), 2)

    floor_m2 = round(length_m * width_m, 2)
    wall_m2 = round(2.0 * (length_m + width_m) * height_m, 2)
    # Clamp shelved wall area so overlapping keyframes never exceed physical wall area
    shelved_m2 = round(min(shelved_area_m2 * 0.55, wall_m2 * 0.85), 2)

    method = depth_results[-1].scale_method
    conf = 0.86 if "calibrated" in method else 0.72

    return RoomMeasurement(
        length_m=length_m,
        width_m=width_m,
        height_m=height_m,
        floor_area_m2=floor_m2,
        wall_area_m2=wall_m2,
        shelved_wall_area_m2=shelved_m2,
        floor_area_ft2=round(floor_m2 * SQM_TO_SQFT, 2),
        wall_area_ft2=round(wall_m2 * SQM_TO_SQFT, 2),
        shelved_wall_area_ft2=round(shelved_m2 * SQM_TO_SQFT, 2),
        shape_notes="Estimated as rectangular bounding envelope from metric depth keyframes",
        scale_method=method,
        confidence=conf,
    )