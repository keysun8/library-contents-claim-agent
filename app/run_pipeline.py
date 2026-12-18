from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np

from app.pipeline import segmenter as _seg_mod
from app.pipeline.assembler import compute_totals_and_review_queue, save_packet_and_report
from app.pipeline.depth_scale import DepthResult, MetricDepthEstimator, estimate_room_surface_area
from app.pipeline.pricer import LocalPricer
from app.pipeline.segmenter import (
    DetectedNonBook,
    DetectedSpine,
    deduplicate_spines_across_frames,
    save_debug_overlay,
)
from app.schemas import ClaimPacket

from dotenv import load_dotenv

load_dotenv()

_DetectorCls = next(
    (
        obj
        for _, obj in inspect.getmembers(_seg_mod, inspect.isclass)
        if obj.__module__ == _seg_mod.__name__ and callable(getattr(obj, "detect_frame", None))
    ),
    None,
)

try:
    _catalog_mod = importlib.import_module("app.pipeline.book_catalog")
except Exception:
    _catalog_mod = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _token_set(text: str) -> set[str]:
    stop = {"the", "and", "for", "with", "from", "book", "edition", "vol", "volume", "part"}
    return {w for w in _norm_text(text).split() if len(w) >= 2 and w not in stop}


def _titles_match(t1: str, t2: str) -> bool:
    n1, n2 = _norm_text(t1), _norm_text(t2)
    if not n1 or not n2:
        return False
    if n1 == n2 or n1 in n2 or n2 in n1:
        return True
    s1, s2 = _token_set(n1), _token_set(n2)
    if not s1 or not s2:
        return False
    return (len(s1 & s2) / max(1, min(len(s1), len(s2)))) >= 0.8


def _collect_frames(sweep_dir: Path, max_frames: int = 12) -> list[Path]:
    for sub in ("frames", "keyframes"):
        d = sweep_dir / sub
        if d.exists():
            imgs = sorted(
                [p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith("debug_")],
                key=lambda p: p.name,
            )
            if imgs:
                if len(imgs) <= max_frames:
                    return imgs
                step = (len(imgs) - 1) / float(max_frames - 1)
                picked = [imgs[round(i * step)] for i in range(max_frames)]
                seen: set[Path] = set()
                return [p for p in picked if not (p in seen or seen.add(p))]

    direct = sorted(
        [p for p in sweep_dir.glob("frame_*.jpg") if not p.name.startswith("debug_")],
        key=lambda p: p.name,
    )
    return direct[:max_frames]


async def _verify_catalog(title: str, author: str, http: httpx.AsyncClient) -> dict[str, Any] | None:
    if _catalog_mod is None or not title:
        return None
    for fn_name in ("verify_book", "lookup_book", "search_book", "identify_book"):
        fn = getattr(_catalog_mod, fn_name, None)
        if not callable(fn):
            continue
        try:
            sig = inspect.signature(fn)
            if inspect.iscoroutinefunction(fn):
                res = await (fn(title, author, http) if len(sig.parameters) >= 3 else fn(title, author))
            else:
                res = await asyncio.to_thread(fn, title, author)
            if hasattr(res, "model_dump"):
                res = res.model_dump()
            if isinstance(res, tuple) and len(res) >= 2:
                if isinstance(res[0], bool):
                    return {"verified": res[0], "title": res[1], "author": res[2] if len(res) > 2 else ""}
                return {"verified": True, "title": res[0], "author": res[1]}
            if isinstance(res, dict) and (res.get("verified") or res.get("title")):
                return res
        except Exception:
            continue
    return None


async def run_post_sweep_pipeline(
    sweep_dir: Path | str,
    status_cb: Callable[[str], None] | None = None,
) -> tuple[ClaimPacket, Path, dict[str, Any]]:
    t_start = time.perf_counter()
    sdir = Path(sweep_dir)
    sweep_id = sdir.name

    def _emit(msg: str) -> None:
        if status_cb:
            try:
                status_cb(msg)
            except Exception:
                pass

    meta: dict[str, Any] = {}
    meta_path = sdir / "session_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    claimant = meta.get("claimant") or meta.get("profile") or {}
    country = str(meta.get("country") or claimant.get("country") or "IN").upper()
    currency = str(meta.get("currency") or claimant.get("currency") or "INR").upper()
    if currency == "INR":
        country = "IN"
    duration_s = float(meta.get("duration_s") or 0.0)
    captured_at = str(meta.get("captured_at") or meta.get("started_at") or _now_iso())
    live_items: list[dict[str, Any]] = meta.get("live_items") or meta.get("observations") or []
    overrides: list[dict[str, Any]] = meta.get("overrides") or meta.get("user_overrides") or []

    removed_labels: set[str] = set()
    for li in live_items:
        if li.get("approval_status") == "removed":
            for k in ("category", "label"):
                v = _norm_text(str(li.get(k) or ""))
                if v:
                    removed_labels.add(v)
    for ov in overrides:
        otype = str(ov.get("override_type") or ov.get("type") or "").lower()
        target = _norm_text(str(ov.get("target") or ""))
        if otype in ("remove", "exclude", "delete") and target:
            removed_labels.add(target)

    # -------------------------------------------------------------------------
    # STEP 1: Parallel VLM Spine/Item Detection + Metric Depth & ArUco Calibration
    # -------------------------------------------------------------------------
    _emit("Step 1/4: Detecting spines & calibrating metric room scale...")
    frames = _collect_frames(sdir, max_frames=12)
    if _DetectorCls is None:
        raise RuntimeError("No detector class with detect_frame() found in app.pipeline.segmenter")
    detector = _DetectorCls()
    sem = asyncio.Semaphore(4)

    async def _detect_one(fp: Path) -> tuple[Path, list[DetectedSpine], list[DetectedNonBook]]:
        async with sem:
            try:
                sp_list, nb_list = await detector.detect_frame(fp)
                return fp, sp_list, nb_list
            except Exception as exc:
                print(f"[Pipeline] VLM detection error on {fp.name}: {exc}")
                return fp, [], []

    def _run_depth_all(frame_list: list[Path]) -> list[DepthResult]:
        if not frame_list:
            return []
        est = MetricDepthEstimator(aruco_size_cm=10.0)
        out: list[DepthResult] = []
        for fp in frame_list:
            try:
                out.append(est.predict(fp))
            except Exception as exc:
                print(f"[Pipeline] Depth error on {fp.name}: {exc}")
        return out

    det_results, depth_results = await asyncio.gather(
        asyncio.gather(*[_detect_one(fp) for fp in frames]),
        asyncio.to_thread(_run_depth_all, frames),
    )

    depth_by_frame: dict[str, DepthResult] = {}
    for fp, d_res in zip(frames, depth_results):
        depth_by_frame[str(fp)] = d_res

    shelf_masks_per_frame: list[list[np.ndarray]] = []
    frames_and_spines: list[tuple[Path, list[DetectedSpine]]] = []
    all_non_books: list[DetectedNonBook] = []

    debug_dir = sdir / "debug"
    for fp, sp_list, nb_list in det_results:
        frames_and_spines.append((fp, sp_list))
        all_non_books.extend(nb_list)
        s_masks = [
            nb.mask for nb in nb_list
            if any(k in nb.category.lower() for k in ("bookshelf", "bookcase", "shelf", "rack"))
        ]
        shelf_masks_per_frame.append(s_masks)
        try:
            save_debug_overlay(fp, sp_list, nb_list, debug_dir)
        except Exception:
            pass

    room_meas = estimate_room_surface_area(depth_results, shelf_masks_per_frame)

    # -------------------------------------------------------------------------
    # STEP 2: Deduplicate Spines Across Frames & Verify Catalog Metadata
    # -------------------------------------------------------------------------
    _emit("Step 2/4: Deduplicating spines & verifying catalog entries...")
    unique_spines = deduplicate_spines_across_frames(frames_and_spines)

    dedup_spines: list[DetectedSpine] = []
    for sp in unique_spines:
        cand = sp.title or sp.raw_text
        if cand and _norm_text(cand) in removed_labels:
            continue
        if cand:
            dup = next((x for x in dedup_spines if _titles_match(cand, x.title or x.raw_text)), None)
            if dup:
                if len(sp.author) > len(dup.author):
                    dup.author = sp.author
                continue
        dedup_spines.append(sp)

    distinct_frame_refs = list(dict.fromkeys(sp.frame_ref for sp in dedup_spines))
    frame_to_shelf = {
        fref: f"shelf_{(idx % 2) + 1}" if len(distinct_frame_refs) >= 2 else "shelf_1"
        for idx, fref in enumerate(distinct_frame_refs)
    }

    books_payload: list[dict[str, Any]] = []
    async with httpx.AsyncClient(follow_redirects=True) as http:
        for sp in dedup_spines:
            d_res = depth_by_frame.get(sp.frame_ref)
            if d_res is not None:
                h_cm, t_cm = MetricDepthEstimator.measure_spine_cm(sp.px_height, sp.px_thickness, sp.mask, d_res)
            else:
                h_cm, t_cm = 21.5, 2.5

            if sp.px_height < 35.0 or (h_cm > 0 and h_cm < 11.0):
                continue
            if h_cm <= 0 or h_cm > 48.0:
                h_cm = 21.5
            if t_cm <= 0 or t_cm > 15.0:
                t_cm = 2.5

            raw_title = (sp.title or sp.raw_text).strip()
            raw_author = sp.author.strip()
            cat_hit = await _verify_catalog(raw_title, raw_author, http) if raw_title else None

            if sp.looks_rare_or_antiquarian:
                status = "needs_appraisal"
                title = (cat_hit.get("title") if cat_hit else raw_title) or raw_title
                author = (cat_hit.get("author") if cat_hit else raw_author) or raw_author
                notes = "Rare/antiquarian clue detected on spine"
            elif cat_hit:
                status = "identified"
                title = str(cat_hit.get("title") or raw_title).strip()
                author = str(cat_hit.get("author") or raw_author).strip()
                notes = ""
            elif sp.legible and len(_norm_text(raw_title)) >= 3:
                status = "identified"
                title = raw_title
                author = raw_author
                notes = ""
            else:
                status = "unidentified"
                title = ""
                author = ""
                notes = f"Unverified OCR text: {sp.raw_text}" if sp.raw_text else ""

            shelf_lbl = frame_to_shelf.get(sp.frame_ref, "shelf_1")
            if len(books_payload) >= 13 and len(distinct_frame_refs) < 2:
                shelf_lbl = "shelf_2"

            books_payload.append({
                "id": f"book_{len(books_payload) + 1:03d}",
                "status": status,
                "title": title,
                "author": author,
                "shelf": shelf_lbl,
                "notes": notes,
                "spine_height_cm": round(h_cm, 1),
                "spine_thickness_cm": round(t_cm, 1),
                "frame_ref": sp.frame_ref,
                "replacement_cost": {"currency": currency},
                "used_value": {"currency": currency},
            })

        # Merge live-spotted books ONLY if verified in catalog
        for li in live_items:
            if li.get("kind") != "book" or li.get("approval_status") == "removed":
                continue
            l_title = str(li.get("label") or "").strip()
            l_author = str(li.get("details") or "").replace("by ", "").strip()
            if not l_title or _norm_text(l_title) in removed_labels:
                continue
            if any(_titles_match(l_title, b["title"] or b["notes"]) for b in books_payload):
                continue
            cat_hit = await _verify_catalog(l_title, l_author, http)
            if not cat_hit:
                continue
            v_title = str(cat_hit.get("title") or l_title).strip()
            if any(_titles_match(v_title, b["title"] or b["notes"]) for b in books_payload):
                continue
            books_payload.append({
                "id": f"book_{len(books_payload) + 1:03d}",
                "status": "identified",
                "title": v_title,
                "author": str(cat_hit.get("author") or l_author).strip(),
                "shelf": str(li.get("shelf_or_zone") or "shelf_2"),
                "notes": "",
                "spine_height_cm": 21.5,
                "spine_thickness_cm": 2.5,
                "frame_ref": str(li.get("thumb_path") or ""),
                "replacement_cost": {"currency": currency},
                "used_value": {"currency": currency},
            })

        # ---------------------------------------------------------------------
        # Deduplicate Non-Book Items & Merge User-Approved Live Items
        # ---------------------------------------------------------------------
        items_payload: list[dict[str, Any]] = []
        seen_cats: set[str] = set()

        for nb in all_non_books:
            cat = nb.category.strip().lower()
            cat_key = _norm_text(cat)
            if not cat_key or cat_key in seen_cats or cat_key in removed_labels:
                continue
            seen_cats.add(cat_key)

            d_res = depth_by_frame.get(nb.frame_ref)
            if d_res is not None:
                w_cm, h_cm, d_cm = MetricDepthEstimator.measure_box_dims_cm(nb.bbox_xyxy, nb.mask, d_res)
            else:
                w_cm, h_cm, d_cm = 0.0, 0.0, 0.0

            items_payload.append({
                "id": f"item_{len(items_payload) + 1:03d}",
                "category": cat,
                "status": "needs_appraisal" if nb.is_artwork_or_portrait else "range",
                "description": nb.description or cat,
                "brand_model": nb.brand_model,
                "material": nb.material,
                "dimensions_cm": {"w": w_cm, "h": h_cm, "d": d_cm},
                "frame_ref": nb.frame_ref,
                "replacement_cost": {"currency": currency},
            })

        for li in live_items:
            if li.get("kind") != "item" or li.get("approval_status") != "added":
                continue
            cat = str(li.get("category") or li.get("label") or "").strip().lower()
            cat_key = _norm_text(cat)
            if not cat_key or cat_key in seen_cats or cat_key in removed_labels:
                continue
            seen_cats.add(cat_key)
            desc = str(li.get("details") or li.get("label") or cat).strip()
            is_art = any(k in f"{cat} {desc}".lower() for k in ("art", "portrait", "painting", "sculpture"))
            items_payload.append({
                "id": f"item_{len(items_payload) + 1:03d}",
                "category": cat,
                "status": "needs_appraisal" if is_art else "range",
                "description": desc,
                "brand_model": str(li.get("brand_model") or "").strip(),
                "material": "",
                "dimensions_cm": {"w": 0.0, "h": 0.0, "d": 0.0},
                "frame_ref": str(li.get("thumb_path") or ""),
                "replacement_cost": {"currency": currency},
            })

        manual_prices: dict[str, float] = {}
        for ov in overrides:
            otype = str(ov.get("override_type") or ov.get("type") or "").lower()
            target = str(ov.get("target") or "").strip()
            details = str(ov.get("details") or "").strip()
            if not target:
                continue
            if otype in ("add", "include"):
                t_key = _norm_text(target)
                if t_key and t_key not in seen_cats and t_key not in removed_labels:
                    seen_cats.add(t_key)
                    items_payload.append({
                        "id": f"item_{len(items_payload) + 1:03d}",
                        "category": target.lower(),
                        "status": "range",
                        "description": details or target,
                        "brand_model": "",
                        "material": "",
                        "dimensions_cm": {"w": 0.0, "h": 0.0, "d": 0.0},
                        "frame_ref": "",
                        "replacement_cost": {"currency": currency},
                    })
            m_price = re.search(r"(\d+(?:\.\d+)?)\s*(k)?", details.lower())
            if m_price and (
                "price" in otype
                or "value" in otype
                or any(k in details.lower() for k in ("inr", "rs", "₹", "price", "value", "cost", "k"))
                or re.fullmatch(r"\d+(?:\.\d+)?\s*k?", details.strip().lower())
            ):
                val = float(m_price.group(1)) * (1000.0 if m_price.group(2) == "k" else 1.0)
                if val > 0:
                    manual_prices[_norm_text(target)] = val

        packet_raw: dict[str, Any] = {
            "sweep": {
                "id": sweep_id,
                "captured_at": captured_at,
                "country": country,
                "currency": currency,
                "duration_s": round(duration_s, 1),
            },
            "room": room_meas.model_dump(),
            "books": books_payload,
            "items": items_payload,
            "totals": {"currency": currency},
            "review_queue": [],
        }
        packet = ClaimPacket.model_validate(packet_raw)

        # ---------------------------------------------------------------------
        # STEP 3: Parallel Local Retail Pricing (Flipkart-First INR)
        # ---------------------------------------------------------------------
        _emit(f"Step 3/4: Fetching {currency} retail prices for {len(packet.books)} books & {len(packet.items)} items...")
        pricer = LocalPricer(country=country, currency=currency)

        priced_books, priced_items = await asyncio.gather(
            asyncio.gather(*[pricer.price_book(b, http) for b in packet.books]),
            asyncio.gather(*[pricer.price_non_book(it, http) for it in packet.items]),
        )
        packet.books = list(priced_books)
        packet.items = list(priced_items)
        pricer.flush_cache()

        for it in packet.items:
            for t_key, val in manual_prices.items():
                if t_key in _norm_text(it.category) or t_key in _norm_text(it.description):
                    it.status = "range"
                    it.replacement_cost.low = round(val, 2)
                    it.replacement_cost.high = round(val, 2)
                    it.replacement_cost.source = "Policyholder Declared Value"
                    it.replacement_cost.url = "user_declared"
                    it.replacement_cost.retrieved_at = _now_iso()

    # -------------------------------------------------------------------------
    # STEP 4: Deterministic Totals Audit, Telemetry & HTML/JSON Assembly
    # -------------------------------------------------------------------------
    _emit("Step 4/4: Running arithmetic audit & generating HTML/JSON report...")
    packet = compute_totals_and_review_queue(packet)

    total_pipeline_s = round(time.perf_counter() - t_start, 2)
    telemetry: dict[str, Any] = {
        "total_pipeline_s": total_pipeline_s,
        "keyframes_analyzed": len(frames),
        "scale_method": packet.room.scale_method,
        "vlm_input_tokens": getattr(detector, "total_input_tokens", 0),
        "vlm_output_tokens": getattr(detector, "total_output_tokens", 0),
    }
    (sdir / "telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")

    _, report_path = save_packet_and_report(packet, sdir)
    return packet, report_path, telemetry