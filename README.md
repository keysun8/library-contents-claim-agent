# Library Contents Claim Agent

An end-to-end multimodal AI agent that converts a single continuous live room sweep (video + two-way audio) into an audited insurance contents claim packet. It detects individual book spines and non-book room items, estimates metric room and spine dimensions locally, fetches local retail pricing with URL/timestamp provenance, flags uncertain or unpriced items for adjuster review, and generates structured JSON and print-ready HTML/PDF reports.

---

## How It Works (Pipeline Architecture)

```text
Browser Live Sweep (Video + Two-Way Audio)
                │
                ▼
   app/live_agent.py (FastAPI + Live UI)
   - Captures keyframes into runs/<sweep_id>/frames/
   - Saves claimant metadata, live approvals & overrides into session_meta.json
                │
                ▼
   app/run_pipeline.py (Post-Sweep Orchestrator)
   ├── Step 1 (Parallel):
   │     ├── app/pipeline/segmenter.py   → Gemini VLM detection (spines + non-books)
   │     └── app/pipeline/depth_scale.py → Local metric depth + 10 cm ArUco calibration
   ├── Step 2:
   │     ├── Cross-frame ORB + RANSAC homography deduplication + title matching
   │     ├── app/pipeline/book_catalog.py → Optional catalog verification
   │     └── Merges user-approved live non-book items & manual overrides
   ├── Step 3:
   │     └── app/pipeline/pricer.py      → SerpApi Google Shopping (Flipkart-first INR)
   └── Step 4:
         └── app/pipeline/assembler.py   → Deterministic arithmetic audit, review queue,
                                           claim_packet.json, claim_report.html & scorecard
```

### Core Modules

| Path | Responsibility |
| --- | --- |
| `app/live_agent.py` | FastAPI server serving the browser sweep interface (`static/index.html`), background job runner (`run_post_sweep_pipeline`), and report/JSON endpoints. |
| `app/run_pipeline.py` | Async post-sweep orchestrator running detection and depth in parallel, deduplicating books, merging user-approved live items/overrides, pricing, and writing telemetry + outputs. |
| `app/schemas.py` | Pydantic schemas (`ClaimPacket`, `BookRecord`, `NonBookItem`, `RoomMeasurement`). |
| `app/pipeline/segmenter.py` | Encodes keyframes (up to 1280 px), queries Gemini VLM (`gemini-3.1-flash-lite` default with fallback/cooldown rotation) for tight per-book and non-book bounding boxes, deduplicates spines across frames via ORB + RANSAC homography, and saves debug overlays. |
| `app/pipeline/depth_scale.py` | Estimates metric depth using Apple Depth Pro 2 when installed, or falls back to `depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf` (4 GB VRAM safe, tested on NVIDIA GTX 1650). Automatically calibrates metric scale when a `10.0 cm` `DICT_4X4_50` ArUco marker is detected. |
| `app/pipeline/book_catalog.py` | Catalog verification hook used to confirm detected and live-spotted book titles before adding them as identified records. |
| `app/pipeline/pricer.py` | Fetches local retail pricing via SerpApi Google Shopping (`IN`/`INR` Flipkart-first by default), filters import resellers and used listings for new totals, caches responses on disk, and applies a deterministic INR 300–350 paperback fallback with Flipkart search URL when no live listing matches. |
| `app/pipeline/assembler.py` | Recomputes all line-item totals deterministically, builds the Adjuster Review Queue and Evaluation Scorecard, and writes `claim_packet.json` and `claim_report.html` with Windows/OneDrive lock-safe fallback (`_safe_write_text`). |
| `static/index.html` | Live browser UI for video/audio sweep capture, item approval/removal, and viewing the generated report. |
| `eval/ground_truth.json` | Optional ground-truth file for auto-scoring book count and floor area error on the scorecard. |

---

## Prerequisites

- **Python** 3.12+
- **GPU (recommended):** CUDA-capable GPU with ≥ 4 GB VRAM for fast local metric depth (tested on NVIDIA GeForce GTX 1650); falls back to CPU automatically if CUDA is unavailable.
- **API Keys:**
  - `GEMINI_API_KEY` (required) — from Google AI Studio
  - `SERPAPI_API_KEY` (required for live retail pricing) — from SerpApi
  - `HF_TOKEN` (optional) — Hugging Face token to avoid unauthenticated download rate limits

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/keysun8/library-contents-claim-agent.git
cd library-contents-claim-agent
```

### 2. Install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment variables (`.env`)

Copy `.env.example` to `.env` and fill in your real keys. **Never commit `.env` to GitHub** (it is excluded by `.gitignore`).

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
notepad .env
```

**Linux / macOS:**
```bash
cp .env.example .env
```

```dotenv
GEMINI_API_KEY=your_actual_gemini_key
SERPAPI_API_KEY=your_actual_serpapi_key
HF_TOKEN=
```

---

## How to Use

### Option A: Run the Live Sweep Web App

```bash
uvicorn app.live_agent:app --host 0.0.0.0 --port 8000
```

Open **`http://localhost:8000`** in your browser:
1. Enter claimant/locale metadata (e.g., `IN` / `INR`).
2. *(Optional for calibrated metric scale)* Tape a printed **10.0 cm × 10.0 cm ArUco marker (`DICT_4X4_50`)** flat on the front edge of the shelf.
3. Capture a single continuous room sweep (~2m 15s – 2m 45s to stay under the `180 s` pass bar) covering all book shelves, desk electronics, furniture, and walls/floor corners. Approve or remove detected items during the call.
4. Click **Finish & Build Packet** and wait ~60–120 s for the report and scorecard to appear.
5. Use **Print / Save PDF** or **Download JSON** directly from the report UI.

### Option B: Re-process an Already-Recorded Sweep (Standalone)

If a sweep folder already exists at `runs/<sweep_id>/` (with `frames/` and `session_meta.json`), rebuild its JSON packet and HTML report without recording again:

```powershell
python -c "import asyncio; from pathlib import Path; from dotenv import load_dotenv; load_dotenv(); from app.run_pipeline import run_post_sweep_pipeline; p, r, t = asyncio.run(run_post_sweep_pipeline(Path('runs/sweep_399b2023'), status_cb=print)); print('DONE:', r, t)"
```

### Option C: Re-render HTML Report Only (From Existing JSON)

```powershell
python -c "import webbrowser; from pathlib import Path; from app.schemas import ClaimPacket; from app.pipeline.assembler import save_packet_and_report; d=Path('runs/sweep_399b2023'); pkt=ClaimPacket.model_validate_json((d/'claim_packet.json').read_text(encoding='utf-8')); _, rpt=save_packet_and_report(pkt, d); print('DONE:', rpt); webbrowser.open(rpt.resolve().as_uri())"
```

### API Endpoints

| Method & Endpoint | Description |
| --- | --- |
| `GET /` | Serves the live sweep UI (`static/index.html`). |
| `GET /report/{sweep_id}` | Opens the rendered HTML claim packet and scorecard (`claim_report.html`). |
| `GET /api/packet/{sweep_id}` | Downloads the structured `claim_packet.json`. |
| `GET /api/status/{sweep_id}` | Returns live processing status, stage message, summary, and telemetry. |
| `GET /api/latest` | Fetches the most recently generated claim report. |

---

## Sample Run Summary (`sweep_399b2023`)

| Metric | Target / Pass Bar | Measured Output | Status |
| --- | --- | --- | --- |
| One-Sweep Capture Duration | `≤ 180 s` | `170.6 s` | PASS |
| Book Count & Shelving Scope | `≥ 35` books, `≥ 2` shelves | `54` books (`2` shelves; `27` ID'd, `27` flagged) | PASS |
| Non-Book Room Contents | `≥ 8` items | `9` items detected (`INR 6,012 – 18,313`) | PASS |
| Price Provenance | Source + URL + timestamp | `34/34` priced items verified (`IN` / `INR`) | PASS |
| Metric Scale Calibration | ArUco `10 cm` calibrated | `1.57 m²` floor / `11.48 m²` wall (`depth_anything_v2_metric_indoor_base`) | CHECK |
| Artwork / Rare Item Guardrail | `needs_appraisal` (null price) | No artwork in sweep (`30` flagged in queue) | PASS |
| Deterministic Arithmetic Audit | Matches line items to the cent | `INR 12,161.92` (`recalc 12,161.92`) | PASS |
| Post-Sweep Pipeline Latency | `≤ 300 s` | `70.07 s` (local GTX 1650 + VLM + SerpApi) | PASS |
