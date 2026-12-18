from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

from app.capture_quality import KeyframeCollector
from app.pipeline.segmenter import is_excluded_non_book
from app.run_pipeline import run_post_sweep_pipeline

load_dotenv()

app = FastAPI(title="Library Contents Claim Agent")
app.mount("/static", StaticFiles(directory="static"), name="static")
Path("runs").mkdir(exist_ok=True)
app.mount("/runs", StaticFiles(directory="runs"), name="runs")

LIVE_MODEL = "gemini-3.8-live"
SWEEP_JOBS: dict[str, dict] = {}

CURRENCY_TO_COUNTRY = {"INR": "IN", "USD": "US", "GBP": "GB", "CAD": "CA", "AUD": "AU"}

SYSTEM_INSTRUCTION = """
You are a sharp, helpful home-contents insurance claim intake agent taking live field notes.
ALWAYS respond ONLY in English, even if noisy microphone transcriptions contain non-English words.
Keep every response short (1-2 sentences) so the user can interrupt or talk anytime.

1. OPENING INTAKE: Greet the policyholder briefly, ask for their name, country, and currency, and explain the one-sweep video walk.
   - As soon as they tell you their name, country, or currency, IMMEDIATELY call set_claimant_profile.
   - CRITICAL LOCALE RULE: If they choose INR / Rupees, ALWAYS set country="IN" and currency="INR". If they choose USD / US dollars, set country="US" and currency="USD".
2. BOOKS ON SHELVES OR DESKS:
   - Guide them to hold the camera steady for 2-3 seconds per shelf section so book titles are sharp.
   - Call log_live_observation(kind="book", ...) immediately as you spot each book (include title and author in label).
3. ROOM ITEMS — ASK BEFORE ADDING (CRITICAL):
   - STRICTLY IGNORE AND NEVER LOG beds, mattresses, pillows, cushions, blankets, bedsheets, quilts, or doors.
   - Whenever you spot a countable non-book item (bookshelf, study table, desk, chair, lamp, gaming mouse, keyboard, laptop, monitor, earbuds, speaker, framed art, rug, fan, clock, coffee machine):
     1) Call log_live_observation(kind="item", category=<specific item like "gaming mouse", "laptop", "desk lamp", "study table", "chair", "bookshelf">, approval_status="pending", ...).
     2) Briefly ASK the user: "I spotted a [item] — should I add it to your claim or remove it?"
     3) When the user answers yes/add or no/remove, IMMEDIATELY call decide_room_item(label=<item>, decision="add" or "remove").
   - Also ask short helpful questions video cannot answer: e.g., "Is that framed artwork an original or a print?", "What brand is that laptop or chair?", "Any signed or first editions on this shelf?".
4. HARD RULES:
   - NEVER ask the user to pull books off shelves, scan barcodes, or photograph items one by one.
   - NEVER guess prices from memory; explain that verified local retail prices (Flipkart / Amazon India for INR; Amazon / Target / Barnes & Noble for USD) will appear in the final packet.
   - When the user says they are done, tell them: "Great, tap Finish and Build Packet on your screen and I'll verify local prices and load your claim report right here."
"""

LIVE_TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="set_claimant_profile",
                description="Update claimant name, country (ISO-2: IN, US, GB), currency (ISO-3: INR, USD, GBP), policy number, or room name.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "name": types.Schema(type=types.Type.STRING),
                        "country": types.Schema(type=types.Type.STRING),
                        "currency": types.Schema(type=types.Type.STRING),
                        "policy_number": types.Schema(type=types.Type.STRING),
                        "room_name": types.Schema(type=types.Type.STRING),
                    },
                ),
            ),
            types.FunctionDeclaration(
                name="log_live_observation",
                description="Log a spotted book (auto-added) or propose a non-book room item (approval_status='pending' until user says Add or Remove). Never log beds, mattresses, pillows, blankets, or doors.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "kind": types.Schema(type=types.Type.STRING, enum=["book", "item"]),
                        "category": types.Schema(type=types.Type.STRING),
                        "label": types.Schema(type=types.Type.STRING),
                        "shelf_or_zone": types.Schema(type=types.Type.STRING),
                        "details": types.Schema(type=types.Type.STRING),
                        "approval_status": types.Schema(type=types.Type.STRING, enum=["pending", "added", "removed"]),
                    },
                    required=["kind", "label"],
                ),
            ),
            types.FunctionDeclaration(
                name="decide_room_item",
                description="Confirm whether a proposed room item should be added to or removed from the claim after asking the policyholder.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "label": types.Schema(type=types.Type.STRING),
                        "category": types.Schema(type=types.Type.STRING),
                        "decision": types.Schema(type=types.Type.STRING, enum=["add", "remove"]),
                    },
                    required=["label", "decision"],
                ),
            ),
            types.FunctionDeclaration(
                name="add_intake_note",
                description="Add a red-ink follow-up question or alert onto the field-notes sheet.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "text": types.Schema(type=types.Type.STRING),
                        "note_type": types.Schema(type=types.Type.STRING, enum=["question", "alert", "info"]),
                    },
                    required=["text"],
                ),
            ),
            types.FunctionDeclaration(
                name="record_user_override",
                description="Record a policyholder instruction (first edition, signed, skip shelf, artwork is print vs original).",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "override_type": types.Schema(
                            type=types.Type.STRING,
                            enum=[
                                "skip_zone",
                                "rare_or_signed",
                                "artwork_is_print",
                                "artwork_is_original",
                                "scale_hint",
                            ],
                        ),
                        "target": types.Schema(type=types.Type.STRING),
                        "details": types.Schema(type=types.Type.STRING),
                    },
                    required=["override_type", "target"],
                ),
            ),
        ]
    )
]


def _make_polaroid_thumb(jpeg_bytes: bytes | None, max_w: int = 320) -> str:
    if not jpeg_bytes:
        return ""
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return ""
    h, w = img.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
        img = cv2.resize(img, (max_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return base64.b64encode(enc.tobytes()).decode() if ok else ""


def _build_summary_from_packet_dict(pkt: dict) -> dict:
    totals = pkt.get("totals", {})
    room = pkt.get("room", {})
    sweep = pkt.get("sweep", {})
    books = pkt.get("books", [])
    items = pkt.get("items", [])

    top_books = [
        f"{b['title']} ({b['replacement_cost']['amount']} {sweep.get('currency', '')} via {b['replacement_cost']['source']})"
        for b in books
        if b.get("status") == "identified" and (b.get("replacement_cost") or {}).get("amount") is not None
    ][:4]

    top_items = [
        f"{it['category']} ({round(it['replacement_cost']['low'])}-{round(it['replacement_cost']['high'])} {sweep.get('currency', '')} via {it['replacement_cost']['source']})"
        for it in items
        if (it.get("replacement_cost") or {}).get("low") is not None
    ][:4]

    return {
        "currency": sweep.get("currency", "INR"),
        "country": sweep.get("country", "IN"),
        "book_count": totals.get("book_count", 0),
        "books_identified": totals.get("books_identified", 0),
        "books_unidentified": totals.get("books_unidentified", 0),
        "books_replacement_cost": totals.get("books_replacement_cost", 0.0),
        "books_used_value": totals.get("books_used_value", 0.0),
        "items_count": len(items),
        "items_low": totals.get("items_replacement_cost_low", 0.0),
        "items_high": totals.get("items_replacement_cost_high", 0.0),
        "floor_area_m2": room.get("floor_area_m2", 0.0),
        "wall_area_m2": room.get("wall_area_m2", 0.0),
        "review_count": len(pkt.get("review_queue", [])),
        "top_books": top_books,
        "top_items": top_items,
    }


def _load_disk_job(sweep_id: str) -> dict | None:
    sweep_dir = Path("runs") / sweep_id
    report_path = sweep_dir / "claim_report.html"
    if not report_path.exists():
        return None
    pkt_path = sweep_dir / "claim_packet.json"
    tel_path = sweep_dir / "telemetry.json"
    summary, telemetry = {}, {}
    if pkt_path.exists():
        try:
            summary = _build_summary_from_packet_dict(json.loads(pkt_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    if tel_path.exists():
        try:
            telemetry = json.loads(tel_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "sweep_id": sweep_id,
        "status": "ready",
        "stage": "Completed",
        "report_url": f"/report/{sweep_id}",
        "packet_url": f"/api/packet/{sweep_id}",
        "summary": summary,
        "telemetry": telemetry,
    }


async def _run_sweep_job(sweep_id: str, sweep_dir: Path) -> None:
    SWEEP_JOBS[sweep_id] = {
        "sweep_id": sweep_id,
        "status": "processing",
        "stage": "Starting fast parallel pipeline...",
    }

    def _on_stage(msg: str) -> None:
        if sweep_id in SWEEP_JOBS:
            SWEEP_JOBS[sweep_id]["stage"] = msg

    try:
        packet, report_path, telemetry = await run_post_sweep_pipeline(sweep_dir, status_cb=_on_stage)
        SWEEP_JOBS[sweep_id] = {
            "sweep_id": sweep_id,
            "status": "ready",
            "stage": "Completed",
            "report_path": str(report_path),
            "report_url": f"/report/{sweep_id}",
            "packet_url": f"/api/packet/{sweep_id}",
            "summary": _build_summary_from_packet_dict(packet.model_dump()),
            "telemetry": telemetry,
        }
    except Exception as exc:
        print(f"[Pipeline Job] {sweep_id} failed: {exc}")
        SWEEP_JOBS[sweep_id] = {
            "sweep_id": sweep_id,
            "status": "error",
            "stage": "Failed",
            "error": str(exc),
        }


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/report/{sweep_id}")
async def get_report(sweep_id: str):
    report_path = Path("runs") / sweep_id / "claim_report.html"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Claim report not found")
    return FileResponse(report_path, media_type="text/html")


@app.get("/api/packet/{sweep_id}")
async def get_packet_json(sweep_id: str):
    pkt_path = Path("runs") / sweep_id / "claim_packet.json"
    if not pkt_path.exists():
        raise HTTPException(status_code=404, detail="Claim packet JSON not found")
    return FileResponse(pkt_path, media_type="application/json", filename=f"{sweep_id}_claim_packet.json")


@app.get("/api/status/{sweep_id}")
async def get_sweep_status(sweep_id: str):
    if sweep_id in SWEEP_JOBS:
        return SWEEP_JOBS[sweep_id]
    disk_job = _load_disk_job(sweep_id)
    if disk_job:
        return disk_job
    return {"sweep_id": sweep_id, "status": "unknown", "stage": "Not found"}


@app.get("/api/latest")
async def get_latest_report():
    runs_dir = Path("runs")
    if not runs_dir.exists():
        raise HTTPException(status_code=404, detail="No sweeps found yet")
    reports = sorted(runs_dir.glob("*/claim_report.html"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not reports:
        raise HTTPException(status_code=404, detail="No completed reports found yet")
    return _load_disk_job(reports[0].parent.name)


@app.websocket("/ws/sweep")
async def sweep_ws(ws: WebSocket):
    await ws.accept()
    ws_lock = asyncio.Lock()
    ws_open = True

    async def safe_send(payload: dict) -> bool:
        nonlocal ws_open
        if not ws_open:
            return False
        try:
            async with ws_lock:
                await ws.send_json(payload)
            return True
        except Exception:
            ws_open = False
            return False

    sweep_id = f"sweep_{uuid.uuid4().hex[:8]}"
    sweep_dir = Path("runs") / sweep_id
    frames_dir = sweep_dir / "frames"
    collector = KeyframeCollector(frames_dir)

    state = {
        "sweep_id": sweep_id,
        "country": "IN",
        "currency": "INR",
        "claimant": {"name": "", "policy_number": "", "room_name": "Home Library & Study"},
        "intake_notes": [],
        "start_time": time.monotonic(),
        "overrides": [],
        "live_feed": [],
        "removed_items": [],
        "approved_items": [],
        "last_alert_ts": 0.0,
        "audio_chunks": 0,
        "peak_amp": 0,
        "latest_jpeg_bytes": None,
        "item_seq": 0,
    }

    def apply_item_decision(item_id: str | None, label: str, category: str, decision: str) -> dict | None:
        target = None
        for entry in reversed(state["live_feed"]):
            if item_id and entry["id"] == item_id:
                target = entry
                break
            if label and label.lower() in entry["label"].lower():
                target = entry
                break
            if category and category.lower() in entry["category"].lower():
                target = entry
                break

        status_val = "added" if decision == "add" else "removed"
        if target:
            target["approval_status"] = status_val
            lbl_low = target["label"].lower()
            cat_low = target["category"].lower()
        else:
            lbl_low = (label or "").lower()
            cat_low = (category or "").lower()

        if decision == "remove":
            for term in (lbl_low, cat_low):
                if term and term not in state["removed_items"]:
                    state["removed_items"].append(term)
        else:
            for term in (lbl_low, cat_low):
                if term and term in state["removed_items"]:
                    state["removed_items"].remove(term)
                if term and term not in state["approved_items"]:
                    state["approved_items"].append(term)
        return target

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"api_version": "v1beta"},
    )
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=types.Content(parts=[types.Part(text=SYSTEM_INSTRUCTION)]),
        tools=LIVE_TOOLS,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    await safe_send({"type": "session_ready", "sweep_id": sweep_id})
    end_sweep_requested = False

    # Phase 1: Live voice + camera sweep
    async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:

        async def receive_from_gemini():
            try:
                while True:
                    got_any = False
                    async for response in session.receive():
                        got_any = True
                        sc = response.server_content
                        if sc and getattr(sc, "interrupted", False):
                            await safe_send({"type": "interrupted"})
                            continue
                        if sc and sc.model_turn:
                            for part in sc.model_turn.parts:
                                if part.inline_data and part.inline_data.data:
                                    await safe_send({
                                        "type": "audio_out",
                                        "pcm_b64": base64.b64encode(part.inline_data.data).decode(),
                                    })
                        if sc and getattr(sc, "turn_complete", False):
                            await safe_send({"type": "turn_complete"})
                        if sc and sc.output_transcription and sc.output_transcription.text:
                            await safe_send({
                                "type": "transcript",
                                "speaker": "agent",
                                "text": sc.output_transcription.text,
                            })
                        if sc and sc.input_transcription and sc.input_transcription.text:
                            print(f"[User voice] {sc.input_transcription.text}")
                            await safe_send({
                                "type": "transcript",
                                "speaker": "user",
                                "text": sc.input_transcription.text,
                            })

                        if response.tool_call:
                            tool_responses = []
                            for fc in response.tool_call.function_calls:
                                args = dict(fc.args or {})
                                print(f"[Tool call] {fc.name}({args})")

                                if fc.name == "set_claimant_profile":
                                    if args.get("currency"):
                                        curr = args["currency"].strip().upper()[:3]
                                        state["currency"] = curr
                                        if curr in CURRENCY_TO_COUNTRY and not args.get("country"):
                                            state["country"] = CURRENCY_TO_COUNTRY[curr]
                                    if args.get("country"):
                                        c_in = args["country"].strip().upper()
                                        if c_in.startswith("IND"):
                                            c_in = "IN"
                                        elif c_in.startswith("US") or c_in.startswith("UNITED STATES"):
                                            c_in = "US"
                                        elif c_in.startswith("UK") or c_in.startswith("GB"):
                                            c_in = "GB"
                                        state["country"] = c_in[:2]
                                    if state["currency"] == "INR":
                                        state["country"] = "IN"
                                    for key in ("name", "policy_number", "room_name"):
                                        if args.get(key):
                                            state["claimant"][key] = str(args[key]).strip()
                                    profile_payload = {
                                        "type": "profile_updated",
                                        "country": state["country"],
                                        "currency": state["currency"],
                                        **state["claimant"],
                                    }
                                    await safe_send(profile_payload)
                                    res = {"ok": True, **profile_payload}

                                elif fc.name == "log_live_observation":
                                    kind = args.get("kind", "item")
                                    cat = args.get("category") or ("book" if kind == "book" else "item")
                                    label = args.get("label", "")
                                    details = args.get("details", "")

                                    if kind == "item" and is_excluded_non_book(cat, f"{label} {details}"):
                                        res = {"ignored": True, "reason": "Beds, pillows, blankets, and doors are excluded."}
                                    else:
                                        state["item_seq"] += 1
                                        item_id = f"obs_{state['item_seq']:03d}"
                                        approval = "added" if kind == "book" else args.get("approval_status", "pending")
                                        elapsed = round(time.monotonic() - state["start_time"], 1)
                                        obs_frame_ref = ""
                                        if state["latest_jpeg_bytes"]:
                                            frames_dir.mkdir(parents=True, exist_ok=True)
                                            obs_path = frames_dir / f"live_{item_id}.jpg"
                                            obs_path.write_bytes(state["latest_jpeg_bytes"])
                                            obs_frame_ref = obs_path.as_posix()
                                        thumb_b64 = _make_polaroid_thumb(state["latest_jpeg_bytes"])
                                        entry = {
                                            "id": item_id,
                                            "kind": kind,
                                            "category": cat,
                                            "label": label,
                                            "shelf_or_zone": args.get("shelf_or_zone", "Room"),
                                            "details": details,
                                            "approval_status": approval,
                                            "frame_ref": obs_frame_ref,
                                            "t": elapsed,
                                            "thumb_b64": thumb_b64,
                                        }
                                        state["live_feed"].append({k: v for k, v in entry.items() if k != "thumb_b64"})
                                        await safe_send({"type": "live_item", "entry": entry})
                                        res = {"logged": True, "id": item_id, "approval_status": approval}

                                elif fc.name == "decide_room_item":
                                    decision = args.get("decision", "add")
                                    lbl = args.get("label", "")
                                    cat = args.get("category", "")
                                    updated = apply_item_decision(None, lbl, cat, decision)
                                    await safe_send({
                                        "type": "item_decision_updated",
                                        "id": updated["id"] if updated else None,
                                        "label": updated["label"] if updated else lbl,
                                        "approval_status": "added" if decision == "add" else "removed",
                                    })
                                    res = {"ok": True, "decision": decision, "label": lbl}

                                elif fc.name == "add_intake_note":
                                    note = {
                                        "text": args.get("text", ""),
                                        "note_type": args.get("note_type", "question"),
                                        "t": round(time.monotonic() - state["start_time"], 1),
                                    }
                                    state["intake_notes"].append(note)
                                    await safe_send({"type": "intake_note", "note": note})
                                    res = {"noted": True}

                                elif fc.name == "record_user_override":
                                    override = {**args, "t": round(time.monotonic() - state["start_time"], 1)}
                                    state["overrides"].append(override)
                                    await safe_send({"type": "override_logged", "override": override})
                                    res = {"recorded": True}
                                else:
                                    res = {"error": f"Unknown tool {fc.name}"}

                                tool_responses.append(
                                    types.FunctionResponse(name=fc.name, id=fc.id, response=res)
                                )

                            await session.send_tool_response(function_responses=tool_responses)

                    if not got_any:
                        break
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                print(f"[LiveAgent] Gemini capture loop ended: {exc}")

        gemini_task = asyncio.create_task(receive_from_gemini())

        await session.send_client_content(
            turns=types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            "The policyholder just started the sweep. Greet them in 1-2 short sentences, ask for their "
                            "name, country, and currency, and note that we'll capture books plus any room items they "
                            "choose to add (excluding beds, pillows, and doors)."
                        )
                    )
                ],
            ),
            turn_complete=True,
        )

        try:
            while True:
                msg = await ws.receive_json()
                mtype = msg.get("type")

                if mtype == "audio_in":
                    pcm_bytes = base64.b64decode(msg["pcm_b64"])
                    if pcm_bytes:
                        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
                        if samples.size > 0:
                            state["peak_amp"] = max(state["peak_amp"], int(np.max(np.abs(samples))))
                        state["audio_chunks"] += 1
                        if state["audio_chunks"] % 35 == 0:
                            print(f"[LiveAgent] Audio chunks={state['audio_chunks']} | peak_amp={state['peak_amp']}")
                            state["peak_amp"] = 0
                        await session.send_realtime_input(
                            audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
                        )

                elif mtype == "video_frame":
                    jpg_bytes = base64.b64decode(msg["jpeg_b64"])
                    state["latest_jpeg_bytes"] = jpg_bytes
                    elapsed = time.monotonic() - state["start_time"]

                    await session.send_realtime_input(
                        video=types.Blob(data=jpg_bytes, mime_type="image/jpeg")
                    )

                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame_bgr is not None:
                        quality, saved_ref = collector.consider(frame_bgr, elapsed)
                        if saved_ref:
                            await safe_send({"type": "keyframe_saved", "count": len(collector.saved_frames)})
                        if (
                            quality.feedback
                            and elapsed > 10.0
                            and (time.monotonic() - state["last_alert_ts"] > 12.0)
                        ):
                            state["last_alert_ts"] = time.monotonic()
                            await session.send_client_content(
                                turns=types.Content(
                                    role="user",
                                    parts=[types.Part(text=f"[CAPTURE_ALERT] {quality.feedback}")],
                                ),
                                turn_complete=True,
                            )

                elif mtype == "item_decision":
                    item_id = msg.get("id")
                    decision = msg.get("decision", "add")
                    lbl = msg.get("label", "")
                    cat = msg.get("category", "")
                    updated = apply_item_decision(item_id, lbl, cat, decision)
                    await safe_send({
                        "type": "item_decision_updated",
                        "id": updated["id"] if updated else item_id,
                        "label": updated["label"] if updated else lbl,
                        "approval_status": "added" if decision == "add" else "removed",
                    })
                    print(f"[User button] {decision.upper()} -> {lbl} ({cat})")

                elif mtype == "end_sweep":
                    duration_s = round(time.monotonic() - state["start_time"], 1)
                    sweep_dir.mkdir(parents=True, exist_ok=True)
                    (sweep_dir / "session_meta.json").write_text(
                        json.dumps(
                            {
                                "sweep_id": sweep_id,
                                "country": state["country"],
                                "currency": state["currency"],
                                "claimant": state["claimant"],
                                "intake_notes": state["intake_notes"],
                                "live_feed": state["live_feed"],
                                "removed_items": state["removed_items"],
                                "approved_items": state["approved_items"],
                                "duration_s": duration_s,
                                "overrides": state["overrides"],
                                "keyframes": collector.saved_frames,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    end_sweep_requested = True
                    break

        except WebSocketDisconnect:
            ws_open = False
        finally:
            gemini_task.cancel()

    # Phase 2: Fast parallel post-sweep pipeline (runs cleanly after capture session closes)
    if not end_sweep_requested:
        return

    job_task = asyncio.create_task(_run_sweep_job(sweep_id, sweep_dir))
    await safe_send({
        "type": "processing_started",
        "sweep_id": sweep_id,
        "keyframes": len(collector.saved_frames),
    })

    # Push live stage updates and keep Cloudflare tunnel WebSocket alive every 4s
    while not job_task.done():
        try:
            await asyncio.wait_for(asyncio.shield(job_task), timeout=4.0)
        except asyncio.TimeoutError:
            await safe_send({
                "type": "ping",
                "sweep_id": sweep_id,
                "stage": SWEEP_JOBS.get(sweep_id, {}).get("stage", "Processing..."),
            })

    job = SWEEP_JOBS.get(sweep_id, {})
    if job.get("status") == "ready":
        await safe_send({"type": "packet_ready", **job})

        if ws_open:
            try:
                s = job["summary"]
                top_b = "; ".join(s.get("top_books", [])) or "none priced yet"
                top_i = "; ".join(s.get("top_items", [])) or "none priced yet"
                readback_cfg = types.LiveConnectConfig(
                    response_modalities=["AUDIO"],
                    output_audio_transcription=types.AudioTranscriptionConfig(),
                )
                async with client.aio.live.connect(model=LIVE_MODEL, config=readback_cfg) as rb_session:
                    summary_prompt = (
                        f"Give a clear 4-sentence spoken pricing breakdown for {state['claimant'].get('name') or 'the policyholder'} "
                        f"using ONLY these verified local {s['country']} ({s['currency']}) numbers: "
                        f"{s['book_count']} books counted ({s['books_identified']} identified, {s['books_unidentified']} unidentified), "
                        f"verified new book replacement total {s['books_replacement_cost']:.2f} {s['currency']} "
                        f"(highlights: {top_b}). "
                        f"{s['items_count']} approved non-book items estimated at {s['items_low']:.0f} to {s['items_high']:.0f} {s['currency']} "
                        f"(highlights: {top_i}). "
                        f"Room floor area is {s['floor_area_m2']} square metres and wall area is {s['wall_area_m2']} square metres, "
                        f"with {s['review_count']} items routed to the adjuster review queue."
                    )
                    await rb_session.send_client_content(
                        turns=types.Content(role="user", parts=[types.Part(text=summary_prompt)]),
                        turn_complete=True,
                    )
                    async for resp in rb_session.receive():
                        sc = resp.server_content
                        if sc and sc.model_turn:
                            for part in sc.model_turn.parts:
                                if part.inline_data and part.inline_data.data:
                                    await safe_send({
                                        "type": "audio_out",
                                        "pcm_b64": base64.b64encode(part.inline_data.data).decode(),
                                    })
                        if sc and sc.output_transcription and sc.output_transcription.text:
                            await safe_send({
                                "type": "transcript",
                                "speaker": "agent",
                                "text": sc.output_transcription.text,
                            })
            except Exception as exc:
                print(f"[LiveAgent] Spoken summary skipped: {exc}")
    else:
        await safe_send({
            "type": "packet_error",
            "error": job.get("error", "Pipeline failed"),
        })