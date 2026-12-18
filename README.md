<div align="center">

# 📚 Library Contents Claim Agent

**Walk through a room once with your phone. Get an adjuster-ready insurance claim packet.**

A voice-guided, camera-based agent that counts books, identifies room contents, measures the space, and prices everything against live local retailers. The output is a structured JSON packet and a printable HTML report.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-Live%20%2B%20Vision-4285F4?logo=google&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Metric%20Depth-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-ArUco%20%2B%20ORB-5C3EE8?logo=opencv&logoColor=white)

</div>

---

## Why this exists

Home-contents claims are tedious. A policyholder has to list every book, every lamp and every chair, then find a replacement price for each. This project replaces that with a **single continuous video sweep (≤ 3 minutes)** while a live voice agent guides the capture and asks the questions a camera can't answer ("Is that artwork an original or a print?").

After the sweep, a post-processing pipeline turns the footage into a structured claim: line items, measured dimensions, sourced prices, deterministic totals, and a review queue for anything a human should look at.

## Features

| | |
|---|---|
| 🎙️ **Live voice + video agent** | Gemini Live session over a FastAPI WebSocket. It greets the claimant, captures name, country and currency, and logs items as they appear. |
| ✋ **Ask before adding** | Non-book items (lamp, laptop, desk…) are proposed as `pending`. The claimant approves or removes each one by voice or by button. |
| 🚫 **Built-in exclusions** | Beds, mattresses, pillows, blankets, doors, windows, walls and floors are never logged. |
| 📷 **Real-time capture quality** | Laplacian blur and glare detection give live feedback ("slow down", "tilt the camera"). A scene-change keyframe selector picks up to 18 sharp, distinct frames. |
| 📖 **Book detection and dedup** | Gemini box localization finds individual spines. ORB features plus a RANSAC homography project spines between frames so the same book isn't counted twice. |
| 📏 **Metric measurements** | Metric depth (Apple Depth Pro, or Depth-Anything-V2 Metric Indoor as fallback) gives spine size, item dimensions and room floor, wall and shelved-wall area. An optional **10 cm ArUco marker** calibrates absolute scale. |
| 💸 **Local retail pricing** | SerpApi Google Shopping, locale-aware (India-first with Flipkart priority, plus US and UK). Prices carry source, URL and retrieval timestamp. FX conversion with fallback rates. |
| 🖼️ **Artwork and rare-book guardrail** | Art, portraits and antiquarian-looking books are routed to `needs_appraisal` with no price. They are never auto-priced. |
| 🧮 **Deterministic totals** | All sums are plain Python arithmetic over line items, never LLM-generated. |
| 🧾 **Adjuster review queue** | Unreadable spines, unpriced items, appraisal-only items and uncalibrated room scale are all flagged with reasons. |
| 📊 **Self-scoring report** | The HTML report includes a pass-bar scorecard (capture time, book count, provenance, calibration, arithmetic audit, latency). |

## How it works

```mermaid
flowchart LR
    subgraph Capture["Phase 1 · Live capture (≤ 180 s)"]
        P[📱 Phone camera + mic] -->|WebSocket| LA[live_agent.py<br/>Gemini Live]
        LA --> CQ[capture_quality.py<br/>blur / glare / keyframes]
        LA --> TOOLS[Tool calls<br/>profile · observations ·<br/>approvals · overrides]
    end

    subgraph Pipeline["Phase 2 · Post-sweep pipeline (≤ 300 s)"]
        direction TB
        S1[1 · Detect spines & items<br/>segmenter.py] 
        S1b[1 · Metric depth + ArUco scale<br/>depth_scale.py]
        S2[2 · Cross-frame dedup]
        S3[3 · Local pricing<br/>pricer.py]
        S4[4 · Totals + review queue + report<br/>assembler.py]
        S1 --> S2
        S1b --> S2
        S2 --> S3 --> S4
    end

    CQ -->|keyframes + session_meta.json| S1
    S4 --> OUT[(claim_packet.json<br/>claim_report.html<br/>telemetry.json)]
    OUT -->|spoken readback| LA
```

1. **Capture.** The claimant opens the web app on a phone, starts the sweep and talks to the agent while panning across shelves and the room. Keyframes and a `session_meta.json` (profile, live observations, approvals, overrides) are saved under `runs/<sweep_id>/`.
2. **Detect and measure** (in parallel). Up to 12 keyframes are sent to Gemini for spine and item localization (4 concurrent calls, with model fallback and cooldowns). Depth is estimated in a worker thread.
3. **Deduplicate and merge.** Spines are matched across frames. User-approved live items are merged in and removed items are dropped. Manual price overrides ("laptop 45k") are applied as policyholder-declared values.
4. **Price.** Each identified book and approved item is priced with SerpApi, filtered for junk listings (cases, bundles, ebooks, import resellers…), and given a source, URL and timestamp.
5. **Assemble.** Totals are computed, the review queue is built, and the JSON packet and HTML report are written. The agent then reads a short pricing summary back over voice.

## Project structure

```
library-contents-claim-agent/
├── .env.example
├── requirements.txt
├── app/
│   ├── schemas.py             # Pydantic claim-packet contract (ClaimPacket, BookRecord, NonBookItem…)
│   ├── capture_quality.py     # Blur/glare detection + scene-change keyframe collector
│   ├── live_agent.py          # FastAPI app, WebSocket /ws/sweep, Gemini Live session + tools
│   ├── run_pipeline.py        # End-to-end post-sweep runner with latency/token telemetry
│   ├── config.py              # Settings (market maps, thresholds)
│   └── pipeline/
│       ├── segmenter.py       # Gemini box_2d spine/item detection + ORB/homography dedup
│       ├── depth_scale.py     # Metric depth, ArUco calibration, room area estimation
│       ├── book_identifier.py # Google Books / Open Library title verification
│       ├── pricer.py          # SerpApi pricing, FX conversion, listing filters
│       └── assembler.py       # Deterministic totals, review queue, HTML + JSON output
├── static/
│   └── index.html             # Phone-ready camera + mic + live field-notes UI
└── eval/
    └── evaluate.py            # Ground-truth scorer for a finished packet
```

## Getting started

### Prerequisites

- Python 3.11+
- A [Gemini API key](https://aistudio.google.com/) with Live API access
- A [SerpApi](https://serpapi.com/) key for pricing (without it, items stay unpriced or use the labelled fallback estimate)
- A CUDA GPU is recommended for depth estimation, but not required (it falls back to CPU)
- *(Optional)* a printed **10 cm × 10 cm ArUco marker** (`DICT_4X4_50`) placed in view for calibrated measurements

### Install

```bash
git clone https://github.com/keysun8/library-contents-claim-agent.git
cd library-contents-claim-agent

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# requirements.txt pins CUDA 12.6 builds of torch, so add the PyTorch index
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

> **Note:** a few packages used by the code are not listed in `requirements.txt` yet. If you hit an `ImportError`, install them directly: `pip install pydantic-settings rapidfuzz websockets`. On CPU-only machines, install the CPU build of `torch` and `torchvision` instead of the `+cu126` pins.

### Configure

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
SERPAPI_API_KEY=your_serpapi_api_key_here
```

### Run

```bash
uvicorn app.live_agent:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. To use a **phone camera**, the page must be served over HTTPS, because browsers only allow camera and mic access on secure origins. A tunnel works well, for example `cloudflared tunnel --url http://localhost:8000`.

## Using it

1. Tap **Start Sweep** and allow camera and mic access.
2. Tell the agent your **name, country and currency**. INR/India switches to Flipkart-first pricing.
3. Pan slowly, holding steady for 2–3 seconds per shelf section so spine text is sharp.
4. When the agent says *"I spotted a desk lamp, add it or remove it?"*, answer by voice or tap **Add ✓ / Remove ✕**.
5. Tap **Finish & Build Packet**. Stage progress streams live, and the report opens in the app when ready.
6. Use **Print / Save PDF** or **Download JSON**.

## Claim packet

Each sweep writes to `runs/<sweep_id>/`:

| File | Contents |
|---|---|
| `claim_packet.json` | Structured claim: `sweep`, `room`, `books[]`, `items[]`, `totals`, `review_queue[]` |
| `claim_report.html` | Printable report with KPIs, scorecard, inventories, evidence frames and review queue |
| `telemetry.json` | Pipeline latency, keyframes analysed, scale method, VLM token counts |
| `session_meta.json` | Raw capture-session data (profile, live feed, overrides) |
| `frames/`, `debug/` | Saved keyframes and detection overlays |

Abridged packet shape (see `app/schemas.py` for the full contract):

```jsonc
{
  "sweep":  { "id": "sweep_ab12cd34", "country": "IN", "currency": "INR", "duration_s": 142.3 },
  "room":   { "length_m": 3.9, "width_m": 3.2, "height_m": 2.8, "floor_area_m2": 12.48,
              "wall_area_m2": 39.8, "scale_method": "depth_pro_2_calibrated_aruco_10cm", "confidence": 0.86 },
  "books":  [{ "id": "book_001", "status": "identified", "title": "…", "author": "…",
               "spine_height_cm": 21.5, "spine_thickness_cm": 2.5,
               "replacement_cost": { "amount": 0.0, "source": "…", "url": "…", "retrieved_at": "…" },
               "used_value":       { "amount": 0.0, "source": "…", "url": "…", "condition_assumed": "Good" } }],
  "items":  [{ "id": "item_001", "category": "desk lamp", "status": "range",
               "replacement_cost": { "low": 0.0, "high": 0.0, "source": "…", "url": "…" } }],
  "totals": { "book_count": 0, "books_identified": 0, "books_replacement_cost": 0.0,
              "items_replacement_cost_low": 0.0, "items_replacement_cost_high": 0.0,
              "excluded_from_totals": 0 },
  "review_queue": [{ "ref_id": "book_007", "reason": "Spine text unreadable or unverified against catalog" }]
}
```

*(Numbers above are placeholders to show structure, not real output.)*

**Statuses**

- Books: `identified` · `unidentified` · `needs_appraisal`
- Items: `priced` · `range` · `needs_appraisal`

## API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Web app |
| `WS` | `/ws/sweep` | Live capture session (audio, video frames, tool events, pipeline progress) |
| `GET` | `/api/status/{sweep_id}` | Pipeline job status and summary |
| `GET` | `/api/latest` | Most recent completed report |
| `GET` | `/api/packet/{sweep_id}` | Download `claim_packet.json` |
| `GET` | `/report/{sweep_id}` | Rendered HTML report |

**Agent tools exposed to Gemini Live:** `set_claimant_profile`, `log_live_observation`, `decide_room_item`, `add_intake_note`, `record_user_override`.

## Evaluation

Score a finished packet against a ground-truth file:

```bash
python eval/evaluate.py runs/<sweep_id>/claim_packet.json eval/ground_truth.json
```

`ground_truth.json` is a file you create from a manual count and tape measurements:

```jsonc
{
  "true_book_count": 40,
  "legible_titles": ["…"],
  "floor_area_m2": 12.0,
  "wall_area_m2": 40.0,
  "non_book_categories": ["bookshelf", "study table", "desk lamp"]
}
```

| Metric | Pass bar |
|---|---|
| Book count error | ≤ 5 % |
| Legible title recall | ≥ 70 % |
| Confidently-wrong rate | ≤ 3 % |
| Non-book category recall | ≥ 80 % |
| Floor area error | ≤ 10 % |
| Wall area error | ≤ 15 % |

The HTML report also carries its own scorecard: sweep ≤ 180 s, ≥ 35 books across ≥ 2 shelves, ≥ 8 non-book items, price provenance on every priced line, ArUco calibration, artwork guardrail, arithmetic audit, and post-sweep latency ≤ 300 s.

## Configuration notes

- **Locales.** Pricing is configured for `IN`, `US` and `GB`. Other countries use a generic Google Shopping locale.
- **Caching.** SerpApi responses are cached for 24 h in `runs/_serpapi_cache.json`.
- **Fallback price.** If no matching new-book listing is found, the pricer uses a deterministic INR paperback estimate and labels it `Flipkart (Paperback Median Est.)` with a search link. It is an estimate, not a retrieved listing.
- **Resilience.** Gemini detection calls use an 18 s timeout and rotate through fallback models with cooldowns on 429/503 errors.
- **Privacy.** `runs/`, `.env` and video files are git-ignored. Sweeps contain photos of a home, so treat `runs/` as sensitive.

## Limitations

- Room dimensions assume a **rectangular envelope**. L-shaped or irregular rooms will be approximated.
- Without an ArUco marker, scale comes from monocular depth alone, and the review queue flags the room as uncalibrated.
- Spine reading depends on lighting, angle and focus. Unreadable spines are counted but flagged rather than guessed.
- Prices are retail replacement estimates from search results, not an appraisal. Art and rare books always need a human.

## Roadmap

- [ ] Wire `book_identifier.py` (Google Books / Open Library + fuzzy match) into the pipeline for ISBN-level verification
- [ ] Complete `requirements.txt` and add a CPU-only install path
- [ ] Per-shelf grouping from shelf segmentation instead of frame-based labelling
- [ ] More country price configs

## Author

Built by **Keysun** ([@keysun8](https://github.com/keysun8)).
