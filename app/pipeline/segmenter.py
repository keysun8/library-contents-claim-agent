from __future__ import annotations

import asyncio
import io
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

EXCLUDED_ITEM_TERMS = (
    "bed",
    "mattress",
    "pillow",
    "cushion",
    "blanket",
    "bedsheet",
    "bed sheet",
    "quilt",
    "comforter",
    "duvet",
    "headboard",
    "door",
    "doorway",
    "window",
    "wall",
    "ceiling",
    "floor",
)


def is_excluded_non_book(category: str, description: str) -> bool:
    """Blocks beds, pillows, blankets, and architectural fixtures while keeping bedside lamps/tables."""
    blob = f" {category} {description} ".lower()
    for term in EXCLUDED_ITEM_TERMS:
        if f" {term}" in blob or f"{term} " in blob:
            if term == "bed" and ("bedside" in blob or "table" in blob or "lamp" in blob):
                continue
            return True
    return False


class _DetectedSpineSchema(BaseModel):
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] normalized 0-1000 for ONE individual book")
    legible: bool = Field(description="True ONLY if title text on this book spine or cover is genuinely readable")
    raw_text: str = Field(description="Exact visible text on the book; empty string if unreadable")
    title: str = Field(description="Book title read from spine/cover; empty string if unreadable")
    author: str = Field(description="Author read from spine/cover; empty string if not visible")
    publisher: str = Field(description="Publisher or imprint if visible; empty string otherwise")
    edition_clue: str = Field(description="Hardcover/paperback/edition cue if visible; empty string otherwise")
    looks_rare_or_antiquarian: bool = Field(description="True for leather-bound, gilt, antique, or signed markings")
    confidence: float = Field(description="0.0 to 1.0 reading confidence")


class _DetectedNonBookSchema(BaseModel):
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] normalized 0-1000")
    category: str = Field(
        description="Specific item type e.g. bookshelf, study table, office chair, desk lamp, gaming mouse, keyboard, laptop, monitor, framed art, rug, fan"
    )
    description: str = Field(description="Short concrete description (color, type, size)")
    material: str = Field(description="Visible material e.g. wood, metal, fabric, plastic, glass")
    brand_model: str = Field(description="Brand/model ONLY if clearly legible; empty string otherwise")
    is_artwork_or_portrait: bool = Field(description="True if painting, portrait, framed art, or sculpture")
    confidence: float = Field(description="0.0 to 1.0 detection confidence")


class _FrameDetectionsSchema(BaseModel):
    spines: list[_DetectedSpineSchema]
    non_books: list[_DetectedNonBookSchema]


@dataclass
class DetectedSpine:
    frame_ref: str
    bbox_xyxy: tuple[int, int, int, int]
    rot_box_pts: np.ndarray
    px_height: float
    px_thickness: float
    angle_deg: float
    center_xy: tuple[float, float]
    score: float
    mask: np.ndarray
    legible: bool = False
    raw_text: str = ""
    title: str = ""
    author: str = ""
    publisher: str = ""
    edition_clue: str = ""
    looks_rare_or_antiquarian: bool = False


@dataclass
class DetectedNonBook:
    frame_ref: str
    category: str
    bbox_xyxy: tuple[int, int, int, int]
    score: float
    mask: np.ndarray
    description: str = ""
    material: str = ""
    brand_model: str = ""
    is_artwork_or_portrait: bool = False


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _norm_to_px(box_2d: list[int], w: int, h: int) -> tuple[int, int, int, int] | None:
    if len(box_2d) != 4:
        return None
    ymin, xmin, ymax, xmax = box_2d
    x1 = max(0, min(w - 1, int(round((xmin / 1000.0) * w))))
    y1 = max(0, min(h - 1, int(round((ymin / 1000.0) * h))))
    x2 = max(0, min(w, int(round((xmax / 1000.0) * w))))
    y2 = max(0, min(h, int(round((ymax / 1000.0) * h))))
    if (x2 - x1) < 6 or (y2 - y1) < 6:
        return None
    return (x1, y1, x2, y2)


class LibrarySegmenter:
    """
    Fast parallel book & non-book detector using Gemini native 2D box_2d localization.
    Uses an 18s fail-fast timeout so hidden SDK 503 retries cannot stall the pipeline.
    """

    FALLBACK_MODELS = (
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    )

    def __init__(self, model: str = "gemini-3.1-flash-lite", per_call_timeout_s: float = 18.0):
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.models = [model] + [m for m in self.FALLBACK_MODELS if m != model]
        self.per_call_timeout_s = per_call_timeout_s
        self._disabled_models: set[str] = set()
        self._cooldown_until: dict[str, float] = {}
        self._rr_index = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    @staticmethod
    def _encode_frame(frame_path: Path, max_side: int = 1280) -> tuple[bytes, int, int]:
        img = Image.open(frame_path).convert("RGB")
        orig_w, orig_h = img.size
        if max(orig_w, orig_h) > max_side:
            scale = max_side / float(max(orig_w, orig_h))
            send_img = img.resize((int(orig_w * scale), int(orig_h * scale)), Image.Resampling.LANCZOS)
        else:
            send_img = img
        buf = io.BytesIO()
        send_img.save(buf, format="JPEG", quality=85)
        return buf.getvalue(), orig_w, orig_h

    async def _call_gemini(self, contents: list, config: types.GenerateContentConfig):
        last_err: Exception | None = None

        for _round in range(2):
            now = time.monotonic()
            candidates = [
                m
                for m in self.models
                if m not in self._disabled_models and self._cooldown_until.get(m, 0.0) <= now
            ]
            if not candidates:
                active = [m for m in self.models if m not in self._disabled_models]
                if not active:
                    break
                soonest = min(self._cooldown_until.get(m, now) for m in active)
                wait_s = max(1.5, min(soonest - now, 12.0))
                print(f"[Detect] All models cooling down; waiting {wait_s:.1f}s...")
                await asyncio.sleep(wait_s)
                candidates = active

            start = self._rr_index % len(candidates)
            self._rr_index += 1
            ordered = candidates[start:] + candidates[:start]

            for model_name in ordered:
                try:
                    resp = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.client.models.generate_content,
                            model=model_name,
                            contents=contents,
                            config=config,
                        ),
                        timeout=self.per_call_timeout_s,
                    )
                    if resp.usage_metadata:
                        self.total_input_tokens += resp.usage_metadata.prompt_token_count or 0
                        self.total_output_tokens += resp.usage_metadata.candidates_token_count or 0
                    return resp
                except asyncio.TimeoutError as exc:
                    last_err = exc
                    self._cooldown_until[model_name] = time.monotonic() + 45.0
                    print(f"[Detect] {model_name} exceeded {int(self.per_call_timeout_s)}s; switching immediately.")
                    continue
                except Exception as exc:
                    last_err = exc
                    msg = str(exc)
                    if "404" in msg or "NOT_FOUND" in msg or "not supported" in msg.lower():
                        print(f"[Detect] {model_name} unavailable; disabling.")
                        self._disabled_models.add(model_name)
                        continue
                    if any(k in msg for k in ("429", "503", "500", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                        is_429 = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                        cooldown = 25.0 if is_429 else 45.0
                        self._cooldown_until[model_name] = time.monotonic() + cooldown
                        print(f"[Detect] {model_name} hit {'429' if is_429 else '503'}; cooling down {int(cooldown)}s.")
                        continue
                    raise

        raise last_err if last_err else RuntimeError("No active Gemini models available for detection")

    async def detect_frame(self, frame_path: Path) -> tuple[list[DetectedSpine], list[DetectedNonBook]]:
        jpeg_bytes, w, h = self._encode_frame(frame_path)
        prompt = (
            "You are inspecting a home library/study photo for an insurance contents claim.\n"
            "1. SPINES & BOOKS: Detect EVERY INDIVIDUAL book visible — standing upright on shelves, "
            "stacked horizontally, lying on a table/desk, or held close to the camera (spine OR front cover). "
            "Draw a tight box_2d [ymin, xmin, ymax, xmax] (0-1000) around EACH single book—NEVER group multiple books into one box. "
            "Read the visible title and author text carefully (even if vertical or sideways). "
            "If text is too blurry or blank to read, STILL output its box_2d so it is counted, with legible=false and empty title/author. "
            "NEVER invent or guess a title.\n"
            "2. NON_BOOKS: Detect countable library/study contents ONLY: bookshelf, study table, desk, chair, "
            "desk lamp, floor lamp, ceiling light, gaming mouse, keyboard, laptop, monitor, earbuds, speaker, framed art, "
            "portrait, rug, curtain, clock, fan, plant, coffee machine. "
            "Use a SPECIFIC category name (e.g. 'gaming mouse', 'laptop', 'study table', 'desk lamp', 'bookshelf', 'office chair') "
            "instead of generic 'electronics' or 'furniture'. "
            "STRICTLY EXCLUDE beds, mattresses, pillows, cushions, blankets, bedsheets, quilts, doors, windows, walls, and floors."
        )

        resp = await self._call_gemini(
            contents=[prompt, types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_FrameDetectionsSchema,
                temperature=0.0,
            ),
        )
        parsed = _FrameDetectionsSchema.model_validate_json(resp.text)

        spines: list[DetectedSpine] = []
        img_area = w * h
        for s in sorted(parsed.spines, key=lambda x: x.confidence, reverse=True):
            bbox = _norm_to_px(s.box_2d, w, h)
            if not bbox:
                continue
            x1, y1, x2, y2 = bbox
            bw, bh = float(x2 - x1), float(y2 - y1)
            if (bw * bh) > 0.65 * img_area:
                continue
            if any(_box_iou(bbox, kept.bbox_xyxy) > 0.50 for kept in spines):
                continue

            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y1:y2, x1:x2] = 1
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            spines.append(
                DetectedSpine(
                    frame_ref=str(frame_path),
                    bbox_xyxy=bbox,
                    rot_box_pts=pts,
                    px_height=max(bw, bh),
                    px_thickness=min(bw, bh),
                    angle_deg=0.0 if bh >= bw else 90.0,
                    center_xy=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    score=float(np.clip(s.confidence, 0.0, 1.0)),
                    mask=mask,
                    legible=s.legible,
                    raw_text=s.raw_text.strip(),
                    title=s.title.strip(),
                    author=s.author.strip(),
                    publisher=s.publisher.strip(),
                    edition_clue=s.edition_clue.strip(),
                    looks_rare_or_antiquarian=s.looks_rare_or_antiquarian,
                )
            )

        spines.sort(key=lambda sp: (int(sp.center_xy[1] // 140), sp.center_xy[0]))

        non_books: list[DetectedNonBook] = []
        for nb in parsed.non_books:
            bbox = _norm_to_px(nb.box_2d, w, h)
            if not bbox:
                continue
            cat = nb.category.strip().lower()
            if cat in ("book", "books", "book spine"):
                continue
            if is_excluded_non_book(cat, nb.description):
                continue
            x1, y1, x2, y2 = bbox
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y1:y2, x1:x2] = 1
            non_books.append(
                DetectedNonBook(
                    frame_ref=str(frame_path),
                    category=cat,
                    bbox_xyxy=bbox,
                    score=float(np.clip(nb.confidence, 0.0, 1.0)),
                    mask=mask,
                    description=nb.description.strip(),
                    material=nb.material.strip(),
                    brand_model=nb.brand_model.strip(),
                    is_artwork_or_portrait=nb.is_artwork_or_portrait,
                )
            )

        return spines, non_books


def deduplicate_spines_across_frames(
    frames_and_spines: list[tuple[Path, list[DetectedSpine]]],
    match_radius_px: float = 42.0,
) -> list[DetectedSpine]:
    if not frames_and_spines:
        return []

    orb = cv2.ORB_create(1200)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    unique_spines: list[DetectedSpine] = []
    prior_frames: list[tuple[list, np.ndarray | None, np.ndarray]] = []

    for frame_path, spines in frames_and_spines:
        if not spines:
            continue
        curr_gray = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
        if curr_gray is None:
            continue
        curr_kp, curr_des = orb.detectAndCompute(curr_gray, None)

        homographies: list[tuple[np.ndarray, np.ndarray]] = []
        if curr_des is not None and len(curr_kp) > 15:
            for prev_kp, prev_des, prev_centers in prior_frames:
                if prev_des is None or len(prev_kp) <= 15 or len(prev_centers) == 0:
                    continue
                matches = sorted(bf.match(curr_des, prev_des), key=lambda m: m.distance)[:120]
                if len(matches) >= 14:
                    src_pts = np.float32([curr_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                    dst_pts = np.float32([prev_kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                    H, mask_inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                    if H is not None and mask_inliers is not None and int(mask_inliers.sum()) >= 12:
                        homographies.append((H, prev_centers))

        kept_centers = []
        for spine in spines:
            is_dup = False
            for H, prev_centers in homographies:
                pt = np.array([[[spine.center_xy[0], spine.center_xy[1]]]], dtype=np.float32)
                proj = cv2.perspectiveTransform(pt, H)[0, 0]
                dists = np.linalg.norm(prev_centers - proj, axis=1)
                if float(np.min(dists)) < match_radius_px:
                    is_dup = True
                    break
            if not is_dup:
                unique_spines.append(spine)
                kept_centers.append(spine.center_xy)

        if kept_centers:
            prior_frames.append((curr_kp, curr_des, np.array(kept_centers, dtype=np.float32)))

    return unique_spines


def save_debug_overlay(
    frame_path: Path,
    spines: list[DetectedSpine],
    non_books: list[DetectedNonBook],
    debug_dir: Path,
) -> Path:
    debug_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(frame_path))
    if img is None:
        return debug_dir / frame_path.name

    for i, sp in enumerate(spines, start=1):
        x1, y1, x2, y2 = sp.bbox_xyxy
        color = (0, 210, 0) if (sp.legible and sp.title) else (0, 200, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        lbl = f"B{i}: {sp.title[:16]}" if sp.title else f"B{i}"
        cv2.putText(img, lbl, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    for nb in non_books:
        x1, y1, x2, y2 = nb.bbox_xyxy
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 180, 0), 2)
        cv2.putText(img, nb.category, (x1 + 4, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2, cv2.LINE_AA)

    out_path = debug_dir / f"debug_{frame_path.name}"
    cv2.imwrite(str(out_path), img)
    return out_path