
# pitchme — Product Requirements Document (Technical MVP)

**Version:** 1.0  
**Date:** 2026-05-18  
**Author:** pitchme team (SUTD UROP)  
**Status:** Draft — Active Development

---

## Overview

I need to build a simple yet robust platform MVP for **AI-powered public-speaking coaching** targeting **students and professionals who want to improve their presentation delivery**. This will primarily solve **the lack of affordable, always-available feedback on body language and vocal delivery during public speaking** and our main competitive advantage is **fully automated analysis — no human coach or live session required; a user uploads a video and gets structured, timestamped coaching feedback within minutes using MediaPipe pose extraction combined with an LLM (gpt-4.1-nano) for semantic interpretation**.

The core functionality handles **video upload and storage → frame-level MediaPipe Pose landmark extraction at 3 fps → coordinate normalization → GPT-4.1-nano reasoning over the landmark timeline → structured JSON coaching report (posture, gestures, facial cues, head direction, eye movement) → display of timestamped feedback to the user**.

---

## User Experience & Flow

The user interface should present a clean, single-page upload experience: a drag-and-drop video zone, a real-time processing status indicator (queued → extracting → analysing → done), and a results panel that renders the coaching report as a scrollable timeline with playback-linked timestamps. Key interactions: clicking a feedback event jumps the in-page video player to that timestamp. The overall user journey is:

1. Land on the app → sign up / log in (Supabase Auth, email + Google OAuth).
2. Upload an MP4 video (up to 200 MB, max 10 min).
3. See job status poll (websocket or 3-second poll) until the report is ready (~1–3 min).
4. Read the timestamped coaching report. Each event shows `startTime`, `endTime`, and a `label` describing the body-language observation and its implication.
5. Save or export the report (JSON or PDF — post-MVP).

Accessibility: WCAG 2.1 AA minimum (keyboard nav, screen-reader labels on all interactive elements). Language: English only for MVP.

---

## User Tiers & Access

There will be **2 tiers**: **Free** and **Pro**.

- **Free users** get 3 video analyses per month, results visible for 7 days, max video length 3 minutes.
- **Pro users** (Stripe subscription, $X/month — pricing TBD) get unlimited analyses, results stored indefinitely, max video length 10 minutes, and priority queue processing.
- Trial: 14-day Pro trial on sign-up (no credit card required).
- Onboarding: after email verification, a one-screen explainer ("how it works") then direct to the upload page — no multi-step wizard.

Payments collected with **Stripe** (Stripe Checkout + Customer Portal for subscription management). For the current MVP phase, the payment gate is **not implemented** — all users get Pro-equivalent access during testing. Stripe integration is scaffolded but feature-flagged off.

---

## Technical Stack

### Backend
- **Framework:** FastAPI (Python 3.11) — async-native, handles file uploads and background jobs cleanly, type-safe via Pydantic.
- **Background jobs:** ARQ (async Redis queue) — one worker process handles MediaPipe extraction + OpenAI call. Simpler than Celery for a solo dev, async-first to match FastAPI.
- **Video processing:** MediaPipe `solutions.pose` (Pose model, complexity=1) + OpenCV for frame reading.
- **LLM:** OpenAI `gpt-4.1-nano` via `openai` Python SDK — 1M context window, ~$0.005 per analysis run.
- **Audio transcription:** Deepgram (deferred — not in MVP; `transcription` and `audioEvents` fields in the schema remain empty).

### Data Layer
- **Database:** Supabase (managed PostgreSQL) — handles auth, DB, and file storage in one service. Free tier for MVP.
- **File storage:** Supabase Storage — uploaded videos and extracted landmark JSON files. Videos deleted after analysis completes (to save storage costs). Analysis JSON retained per retention policy.
- **Cache / job broker:** Redis (Upstash free tier for < 10K commands/day, or Redis on Render).

### Frontend
- **Note:** Existing frontend exists in a separate repo (no current access). The backend exposes a REST + WebSocket API so any frontend can integrate. During testing, a minimal FastAPI-served HTML test UI is sufficient.

### Deployment
- **Backend + ARQ worker:** Render — two services (API server + background worker) deployed from the same repo. Render's free tier spins down after 15 min idle; upgrade to Starter ($7/month) for always-on during active testing.
- **Database / Storage / Auth:** Supabase free tier.
- **Redis broker:** Upstash free tier.

### Local development
- `docker-compose.yml` spins up: FastAPI app, ARQ worker, Redis, and a local Supabase emulator (or just connect to the real Supabase free project).

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        CLIENT                            │
│  Upload video ──▶ POST /api/jobs                        │
│  Poll status  ──▶ GET  /api/jobs/{job_id}               │
│  Get results  ──▶ GET  /api/jobs/{job_id}/report        │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────────┐
│                  FastAPI (API layer)                    │
│                                                        │
│  POST /api/jobs                                        │
│   1. Validate file (type, size, length)                │
│   2. Upload video to Supabase Storage                  │
│   3. Insert job row (status=queued) into DB            │
│   4. Enqueue job_id to ARQ/Redis                       │
│   5. Return job_id to client                           │
│                                                        │
│  GET /api/jobs/{job_id}  → return job status + %done  │
│  GET /api/jobs/{job_id}/report → return analysis JSON  │
└────────────────────────┬───────────────────────────────┘
                         │ Redis queue
                         ▼
┌────────────────────────────────────────────────────────┐
│                  ARQ Worker (background)                │
│                                                        │
│  1. Download video from Supabase Storage               │
│  2. MediaPipe Pose extraction (3 fps, normalize)       │
│     → produces landmark_timeline: list[FrameData]     │
│  3. Write landmarks.json to Supabase Storage           │
│  4. Call gpt-4.1-nano with landmark_timeline           │
│  5. Parse + validate response against output schema    │
│  6. Write analysis.json to DB (jobs.report column)     │
│  7. Update job status = completed                      │
│  8. Delete temporary video from storage                │
└────────────────────────────────────────────────────────┘
```

---

## Data Models

### `jobs` table (Postgres via Supabase)

| Column | Type | Notes |
|---|---|---|
| `id` | UUID PK | Job identifier |
| `user_id` | UUID FK → auth.users | Owner |
| `status` | ENUM | `queued`, `processing`, `completed`, `failed` |
| `video_filename` | TEXT | Original filename |
| `video_storage_path` | TEXT | Supabase Storage path (deleted post-analysis) |
| `landmarks_storage_path` | TEXT | Path to landmarks.json in storage |
| `report` | JSONB | The `vision_analysis_output` JSON (null until completed) |
| `error_message` | TEXT | Error detail on failure |
| `duration_seconds` | FLOAT | Video duration (set during extraction) |
| `processing_started_at` | TIMESTAMPTZ | |
| `processing_completed_at` | TIMESTAMPTZ | |
| `created_at` | TIMESTAMPTZ | |

### `vision_analysis_output` schema (JSONB shape — must not change)

```json
{
  "postureAndBodyChanges": [
    {"startTime": "MM:SS", "endTime": "MM:SS", "label": "string"}
  ],
  "facialExpression": [],
  "handGestures": [],
  "headDirectionAndMovements": [],
  "eyeMovements": [],
  "audioEvents": [],
  "otherEventsInVideo": [],
  "transcription": ""
}
```

**This schema is fixed.** The backend contract and any frontend that integrates with it depend on these exact keys being present. New keys may be added in later versions; existing keys must never be renamed or removed.

---

## API Specification

All routes prefixed `/api/v1`. All requests require `Authorization: Bearer <supabase_jwt>` except `/health`.

### `POST /api/v1/jobs`
Upload a video and create an analysis job.

- **Body:** `multipart/form-data` with field `video` (MP4, max 200 MB, max 600 s)
- **Response 202:**
  ```json
  {"job_id": "uuid", "status": "queued", "estimated_seconds": 120}
  ```
- **Errors:** 413 (too large), 415 (wrong format), 422 (too long), 429 (free-tier limit hit)

### `GET /api/v1/jobs/{job_id}`
Poll job status.

- **Response 200:**
  ```json
  {
    "job_id": "uuid",
    "status": "processing",
    "progress_pct": 45,
    "created_at": "ISO8601",
    "processing_started_at": "ISO8601 | null"
  }
  ```

### `GET /api/v1/jobs/{job_id}/report`
Fetch the completed analysis. Returns 404 while still processing.

- **Response 200:**
  ```json
  {
    "job_id": "uuid",
    "duration_seconds": 87.4,
    "report": { /* vision_analysis_output */ }
  }
  ```

### `GET /api/v1/jobs`
List all jobs for the authenticated user (paginated, default 20/page).

### `DELETE /api/v1/jobs/{job_id}`
Delete a job and its stored data.

### `GET /health`
Returns `{"status": "ok"}`. Used by Render health check.

---

## File / Code Structure

```
Third Trial/
├── PRD.md                          # this file
├── plan.md                         # MediaPipe + LLM experiment plan
├── mediapipe plan.py               # reference draft (untouched)
├── WIN_20260512_14_55_26_Pro.mp4   # test video
├── requirements.txt
├── .env.example
├── .gitignore
├── docker-compose.yml              # local dev (Redis + API + worker)
│
├── src/                            # core analysis modules (already planned in plan.md)
│   ├── __init__.py
│   ├── extract_landmarks.py        # video → normalized landmark timeline
│   ├── prompt.py                   # system prompt + schema
│   ├── llm_analyze.py              # OpenAI call → vision_analysis_output
│   └── main.py                     # CLI entry (for local testing)
│
├── api/                            # FastAPI application
│   ├── __init__.py
│   ├── main.py                     # FastAPI app, routers, lifespan
│   ├── config.py                   # Settings (pydantic-settings, reads .env)
│   ├── database.py                 # Supabase client setup
│   ├── storage.py                  # Supabase Storage helpers
│   ├── auth.py                     # JWT verification middleware
│   ├── routers/
│   │   ├── jobs.py                 # POST/GET /api/v1/jobs routes
│   │   └── health.py               # GET /health
│   └── models.py                   # Pydantic request/response models
│
├── worker/
│   ├── __init__.py
│   ├── tasks.py                    # ARQ task: process_video_job(job_id)
│   └── worker_settings.py          # ARQ WorkerSettings (redis_settings, functions)
│
├── tests/
│   ├── __init__.py
│   ├── test_extract_landmarks.py   # from plan.md
│   ├── test_llm_analyze.py         # mock OpenAI call, validate schema output
│   ├── test_jobs_api.py            # FastAPI TestClient tests for job routes
│   └── conftest.py                 # shared fixtures (test DB, fake video)
│
└── outputs/                        # gitignored — local test run outputs
```

---

## The Analysis Pipeline (full detail)

This is the core of pitchme. Every component here maps to a file above.

```
Video file (MP4)
     │
     ▼ cv2.VideoCapture
sample 1 frame every round(native_fps / 3.0) frames
     │
     ▼ MediaPipe Pose (model_complexity=1, reused instance)
raw landmarks: {name: (x, y, z, visibility)} in [0,1] image coords
     │
     ▼ normalize_frame()
body-relative coords: origin = shoulder midpoint, unit = shoulder width
     │
     ▼ serialize to list[FrameData]
[{"t": "MM:SS.s", "landmarks": {name: [x,y,z,vis], ...}}, ...]
     │
     ├──▶ save to landmarks.json (Supabase Storage)
     │
     ▼ build prompt (src/prompt.py)
system prompt (coordinate system, schema, rules)
+ user message (timeline JSON, compact separators)
     │
     ▼ OpenAI client.chat.completions.create()
model=gpt-4.1-nano, temperature=0.2, response_format=json_object
     │
     ▼ parse + validate
check all 8 required keys present → raise ValueError if missing
     │
     ▼ vision_analysis_output (JSONB)
stored in jobs.report column
```

**Landmark subset kept (17):**
`nose, left_eye, right_eye, left_ear, right_ear, mouth_left, mouth_right, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee`

**Why 17 and not all 33:** The lower-leg / foot landmarks (ankles, heels, toes) add ~30% to token count but rarely change in a seated or standing speaker context. Saved per analysis: ~$0.001.

---

## Environment Variables

All secrets loaded via `python-dotenv` / Render env vars. Never committed to git.

```env
# OpenAI
OPENAI_API_KEY=sk-...

# Supabase
SUPABASE_URL=https://<project>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=eyJ...    # backend only — never expose to client
SUPABASE_ANON_KEY=eyJ...            # for client-side auth if needed

# Redis (ARQ)
REDIS_URL=redis://localhost:6379    # or Upstash URL in prod

# App
ENVIRONMENT=development             # development | production
MAX_VIDEO_SIZE_MB=200
MAX_VIDEO_DURATION_S=600
TARGET_FPS=3.0
LLM_MODEL=gpt-4.1-nano
LLM_TEMPERATURE=0.2
```

---

## Testing Strategy

### Unit tests (no network, no file I/O)
- `test_normalize_centers_shoulders` — normalization math
- `test_normalize_scales_to_shoulder_width` — scale invariance
- `test_normalize_returns_none_when_degenerate` — zero shoulder width
- `test_llm_analyze_validates_schema` — mock OpenAI response, confirm key validation

### Integration tests (real file, mocked LLM)
- Extract landmarks from a 10-second synthetic video (generated with OpenCV's test pattern) — confirm frame count ≈ 30 at 3 fps, all landmark dicts non-null, values in reasonable range.
- Round-trip API test: POST a small test video → poll until completed → GET report — confirm `report` has all 8 keys.

### Smoke test (real LLM, real video)
- Run `python -m src.main WIN_20260512_14_55_26_Pro.mp4` → produces `outputs/analysis.json`.
- Manually scrub video and verify LLM events track reality (eyeball test, per `plan.md` decision table).

### Running tests
```powershell
.venv\Scripts\Activate.ps1
pytest tests/ -v --tb=short
```

Expected: all unit + integration tests pass without network access. Smoke test requires `OPENAI_API_KEY` in `.env`.

---

## Performance & Scale

**MVP targets (1–2 month testing phase):**
- < 50 concurrent users, < 10 video analyses per hour.
- Per-analysis latency target: < 3 minutes end-to-end (extraction ~30–90 s on Render Starter CPU, LLM call ~5–15 s).
- API response time (non-processing routes): < 500 ms at p95.
- Video upload: client-side progress bar; server streams to Supabase Storage directly (no buffering full file in RAM).
- Uptime: best-effort during testing phase (Render Starter, no SLA).

**Known bottleneck:** MediaPipe on CPU. A 5-minute video at 3 fps = 900 frames. MediaPipe Pose on a Render Starter instance (0.5 CPU) takes ~150–250 ms per frame → 135–225 seconds. Acceptable for MVP. If too slow: reduce target_fps to 2, or upgrade to Render Standard (1 dedicated CPU).

---

## Security (minimal but correct)

- All API routes require Supabase JWT. Row-level security in Postgres ensures users can only access their own jobs.
- Service role key is backend-only. Never returned to the client.
- Videos are stored in a private Supabase Storage bucket (not publicly accessible by URL).
- Videos are deleted from storage immediately after the landmark extraction step completes — they are not retained long-term.
- Input validation: file type (magic bytes, not just extension), size, and duration checked before storage upload.
- No user-controlled code execution. Landmark extraction is internal, not user-scriptable.

---

## Integrations

| Service | Purpose | When |
|---|---|---|
| OpenAI (gpt-4.1-nano) | LLM reasoning over landmarks | MVP |
| MediaPipe | Pose landmark extraction | MVP |
| Supabase | Auth + DB + Storage | MVP |
| Redis / Upstash | ARQ job queue | MVP |
| Render | Deployment (API + worker) | MVP |
| Deepgram | Audio transcription | Post-MVP |
| Stripe | Subscription payments | Post-MVP (scaffolded) |

---

## Post-MVP Roadmap

### 1. Audio analysis integration
- Wire Deepgram Nova-2 to transcribe the uploaded video's audio track.
- Populate `transcription` (full text) and `audioEvents` (filler words, long pauses, pacing anomalies) in the output schema.
- Combine visual and audio event timelines into a unified coaching report.
- Technical: run Deepgram API call in the ARQ worker in parallel with MediaPipe extraction (asyncio gather).

### 2. Advanced gesture recognition
- Add MediaPipe Hands (21 landmarks × 2 hands) and optionally Face Mesh (468 → 30 key points downsampled).
- Feed richer landmark data to LLM for more precise hand gesture and facial expression descriptions.
- Token impact: ~2× increase per frame; evaluate cost vs. quality gain.

### 3. Administration dashboard
- Manage users, view per-user job history, override tier limits.
- Monitor job queue depth, failure rate, average processing time.
- Manually trigger reprocessing of a failed job.
- Support tool: flag a specific analysis as "feedback received" for quality review loop.

---

## Monitoring & Operations

- **Error monitoring:** Sentry (free tier) — wrap FastAPI app and ARQ worker. Capture unhandled exceptions with job_id context.
- **Performance:** Render's built-in metrics (CPU, memory, response time) during MVP. Datadog or Grafana Cloud later.
- **User behavior:** PostHog (self-hosted or free cloud tier) — track `video_uploaded`, `analysis_completed`, `report_viewed` events.
- **Logs:** Structured JSON logs (Python `logging` with `python-json-logger`) sent to Render's log stream.
- **Maintenance:** No formal window during MVP testing phase. Deploy via Render's zero-downtime deploy (API) + worker graceful shutdown (ARQ handles in-flight jobs before stopping).

---

## Special Considerations

- **Path handling:** The project lives under an OneDrive path with spaces (`…/Third Trial/`). All file I/O in code must use `pathlib.Path` — never string concatenation. Tests use `tmp_path` fixture (pytest) to avoid OneDrive path issues.
- **Windows dev environment:** MediaPipe on Windows requires Python 3.11 (not 3.12). All `cv2.VideoCapture` calls should pass path as a `str(Path(...))`, not a `Path` object directly.
- **gpt-4.1-nano is text-only.** It cannot see the video. The entire intelligence of the vision pipeline depends on the quality of the normalized landmark representation and the system prompt. The prompt in `src/prompt.py` is the most iteration-sensitive component.
- **First-run experiment:** Before building the full API, run the CLI smoke test (`plan.md` Task 6) to confirm the LLM reasoning is useful. If the eyeball test fails, the prompt needs revision before the API layer is worth building.
- **No hardcoded heuristics.** The current approach is LLM-only reasoning over coordinates. Do not add threshold-based rules until the LLM-only baseline is evaluated. Premature heuristics would make the experiment results uninterpretable.

---

## Technical Constraints

- MediaPipe requires Python 3.9–3.12; using 3.11.
- gpt-4.1-nano max output: 32,768 tokens. The output schema is compact JSON — actual output is typically < 2,000 tokens. No risk of hitting the limit.
- Render free tier: spins down after 15 min idle. Use Starter ($7/month) for testing to avoid cold-start delays on video uploads.
- Supabase free tier: 500 MB DB, 1 GB storage, pauses after 7 days inactivity. Sufficient for the MVP testing phase; upgrade to Pro ($25/month) if needed.
- OneDrive sync can interfere with large binary files. Keep MP4 test files gitignored and store locally.

---

## Long-Term Vision

pitchme becomes a self-serve coaching platform where anyone preparing for a presentation, job interview, or pitch can upload a practice recording and receive the same level of feedback they would get from a professional coach — at a fraction of the cost and with zero scheduling friction. The MediaPipe + LLM pipeline is the cost-effective engine that makes this possible. The long-term differentiation is accumulated domain knowledge in the system prompt: as the team refines what body-language signals matter most for different speaking contexts (investor pitch vs. classroom lecture vs. job interview), that knowledge is baked into prompts and training data, creating a continuously improving coaching model.
