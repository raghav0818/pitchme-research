# pitchme — MediaPipe Pipeline: Detail & Grounding Redesign

**Date:** 2026-06-04
**Status:** Design — approved, pending implementation plan
**Scope:** `Third Trial/src/` analysis pipeline only (extraction → encoding → LLM narration → scoring). No API/worker/frontend changes.

---

## 1. Problem

Stakeholder feedback on the current working pipeline raised three issues:

1. **Output is too general** and may not reflect what actually happens in the recording (a grounding/validity problem).
2. **Time intervals are too coarse** — analysis segments are ≥10s, so events lack precise timing ("slice the interval down").
3. **More detail is needed**, the prompt needs rework, and the landmark *representation* (how data is encoded for the model and decoded back into observations) is a parallel workstream.

### Root cause

The current pipeline hands the LLM a raw dump of normalized per-frame coordinates and asks it to compare frames "in its head." LLMs cannot reliably do geometry/arithmetic over long numeric sequences, so the model falls back on safe, generic statements that are not anchored to measurable motion. The forced-coverage rule (one event per segment per category, "even if the change is small") compounds this by *requiring* vague filler when nothing notable happens.

The fix: do the motion analysis in **code**, detect events with **explicit heuristics**, and let the LLM only **narrate** detected events — never invent them.

---

## 2. Approach

Build two encoders behind one interface so they can be measured head-to-head:

- **Baseline (B):** finer fixed windows + raw coordinates. The honest "before" to measure against.
- **Detector-driven (A):** code computes derived motion features, heuristics detect candidate events with precise spans, and the LLM narrates each into the output schema with cited evidence. This is the intended improvement.

Both are scored by the same ground-truth harness, producing a quantitative A-vs-B comparison.

### Pipeline flow (Approach A)

```
video
  → extract_landmarks.py   (5 fps; raw + normalized frame timeline)
  → features.py            (per-frame derived signals: angles, speeds, zones)
  → detect.py              (threshold + hysteresis → candidate events with precise spans)
  → encoders.py            (candidate events → compact labeled text)
  → llm_analyze.py / LLM   (narrate each candidate → schema event + implication + evidence)
  → eval.py                (score against ground truth; A/B comparison)
```

---

## 3. Module architecture (`Third Trial/src/`)

| File | Status | Responsibility |
|---|---|---|
| `extract_landmarks.py` | edit | Video → frame timeline. fps configurable (default 5). Emits **both** normalized body-relative coords **and** a coarse un-normalized global signal (see §5). Output shape otherwise unchanged. |
| `features.py` | **new** | Pure functions: frame timeline → per-frame derived signals. No LLM, no I/O. Fully unit-testable. |
| `detect.py` | **new** | Consumes signals → candidate events via explicit thresholds + hysteresis. All thresholds in one documented table. |
| `encoders.py` | **new** | Swappable encoding layer behind one `Encoder` interface. `RawEncoder` (B) and `FeatureEncoder` (A). |
| `prompt.py` | edit | Narration prompt; drops forced coverage; adds evidence requirement; input-format text supplied by the active encoder. |
| `llm_analyze.py` | edit | Accepts an encoder; validates schema + grounding invariant (every output event maps to a candidate). |
| `main.py` | edit | New flags: `--encoder {raw,features}`, `--window`, `--fps`. |
| `eval.py` | **new** | Ground-truth scoring + A/B comparison + optional threshold tuning. |

### The `Encoder` interface (the representation seam)

```python
class Encoder(Protocol):
    name: str
    def input_format_doc(self) -> str: ...                     # injected into the system prompt
    def encode(self, frames, windows, candidates) -> str: ...  # the user-message body
```

Both encoders receive the same inputs and use what they need: `RawEncoder` (B) serializes `frames` over `windows` and ignores `candidates`; `FeatureEncoder` (A) serializes `candidates` and ignores raw `frames`.

`encode` is the **encoding** (landmarks → text the model reads); the LLM + `evidence` field is the **decoding** (text → grounded observations). A future alternative representation (see §9) drops in as a third encoder with zero changes elsewhere and is scored by the same harness.

---

## 4. Windowing, sampling, and the coverage rule

1. **Sampling rate:** 3 fps → **5 fps** (configurable via `--fps`). ~25 frames per 5s window — enough for real velocity estimates.
2. **Baseline windows:** the old adaptive `_compute_segments` (min 10s, ~6 segments) becomes a **fixed 5s grid** (configurable via `--window`), used by `RawEncoder` (B) and for feature aggregation.
3. **Forced coverage removed.** The old rule required one event per segment per category. It is the main cause of generic filler and is dropped. Approach A emits events **only where a detector fires**; categories may legitimately be empty for stretches.
4. **Precise intervals.** Detector-driven events carry the **actual motion span** (precise start/end), not grid-snapped boundaries — this is the concrete "slice the interval down."

---

## 5. `features.py` — derived signals

Per-frame signals computed from the 13 upper-body landmarks:

- **Wrist zones** (y relative to shoulder line): `above_head` / `above_shoulder` / `chest` / `waist_down`
- **Wrist speed** (smoothed frame-to-frame displacement); **wrist–wrist distance**
- **Elbow angles** L/R (shoulder–elbow–wrist)
- **Head yaw** (nose.x vs ear-midpoint), **pitch** (nose.y vs eye line), **roll** (eye-line slope)
- **Shoulder roll** (L/R shoulder y-difference); **torso twist** (L/R shoulder z-difference)
- **Mouth width** (mouth_left ↔ mouth_right) — weak facial proxy

### Coarse global signal (new)

Because every frame is re-centered on the shoulder midpoint and scaled to shoulder width, normalized coords **cannot** express whole-body sway, pacing, or leaning toward the camera. To recover this, `extract_landmarks.py` also emits a coarse **un-normalized** signal per frame:

- shoulder-midpoint position in image coords (detects side-to-side sway, vertical bob)
- shoulder width in image coords (proxy for approaching/retreating from camera)

These feed posture detectors for sway/approach. They are coarse by design (camera-relative, not metric).

---

## 6. `detect.py` — heuristic event detection

A single shared detector applied per signal:

```python
detect_events(times, values, threshold, min_duration, baseline) ->
    [{start, end, peak_value, peak_time, direction}]
```

- **baseline** = rolling median → detects deviation from the speaker's own neutral, adapting per person.
- **hysteresis + min_duration** → jitter and sub-threshold blips produce zero events.
- spans = real motion duration (precise, sub-second).

**Detector catalog (mapped to schema categories):**

| Category | Detectors |
|---|---|
| `handGestures` | wrist-zone transitions, gesture-speed bursts, hands apart/together, elbow flex/extend |
| `headDirectionAndMovements` | yaw turn, pitch up/down, nod oscillation, roll/tilt |
| `postureAndBodyChanges` | shoulder roll (lean), torso twist, head-forward/slump, body sway/approach (global signal) |
| `facialExpression` | mouth-width change only (kept sparse and honest) |
| `eyeMovements` | empty — no iris data available |

### Threshold table

All thresholds (`RAISE_Y`, `SPEED_THR`, `YAW_THR`, `min_duration`, hysteresis margins, …) live in one documented `THRESHOLDS` block so they are (a) reviewable as a single table and (b) tunable against ground truth (§8). They are fit to data, not hand-guessed.

---

## 7. Prompt rework + output schema

The prompt's job becomes **narration, not detection**. It receives candidate events and, for each, writes the coaching text.

**System prompt structure:**
1. Role: public-speaking coach given *detected* events with measured numbers.
2. Input format: supplied by the active encoder.
3. Grounding rules:
   - Output **exactly one event per candidate** — same category, same span. Do not invent, merge, split, or drop events.
   - `label` = plain-language observation **+ coaching implication** (the requested "more detail").
   - `evidence` = cite the candidate's actual numbers.
   - No claims about objects, audio, or environment.

**Schema changes — all additive (the fixed 8 top-level keys are untouched; new keys allowed per the PRD contract):**

Event object today:
```json
{"startTime": "MM:SS", "endTime": "MM:SS", "label": "string"}
```
Proposed:
```json
{
  "startTime": "MM:SS", "endTime": "MM:SS",
  "startSec": 7.4, "endSec": 9.1,
  "label": "string",
  "evidence": "string"
}
```

`MM:SS` is retained so the existing frontend contract keeps working; `startSec`/`endSec` carry the sub-second precision short gestures need. `evidence` is a separate field so the frontend can show/hide it without parsing the label. `audioEvents`, `transcription`, and `eyeMovements` remain empty.

---

## 8. Grounding harness

### Ground-truth annotation

`tests/fixtures/ground_truth_<video>.json` — manually authored by watching the test video:
```json
{
  "video": "WIN_20260512_14_55_26_Pro.mp4",
  "events": [
    {"category": "handGestures", "startSec": 6.5, "endSec": 9.0, "description": "raises right hand to emphasize point"}
  ]
}
```

### `eval.py` — scoring

Compares an `analysis.json` against the annotation by **category + temporal overlap**:
- **Recall** — fraction of real events caught (detector sensitivity).
- **Precision** — fraction of emitted events that are real (false-alarm rate).
- **Temporal IoU** — tightness of matched spans (did intervals actually sharpen?).
- Reported per category and overall.

Because Approach A is detector-driven, these grade the heuristics in `detect.py` independently of the LLM's wording — detection quality and narration quality are measured separately.

### A/B comparison

`python -m src.eval --compare` runs the same video through `RawEncoder` (B) and `FeatureEncoder` + detectors (A) and prints a side-by-side table (recall / precision / mean-IoU / event-count). This table is the quantitative deliverable for the research supervisor.

### Threshold tuning (optional)

`eval.py --tune` sweeps the threshold table against ground truth and reports F1-maximizing values. Built only if time allows; manual tuning suffices for one video.

### Caveat (documented)

One annotated video proves the pipeline works *on that video*, not that it generalizes. The harness accepts additional annotated clips later — that is the path to a real metric and a point to raise with the supervisor.

---

## 9. Open dependencies (flagged, non-blocking)

- **Alternative representation workstream.** A separate effort is exploring how landmarks should be encoded/decoded. It plugs in as a third `Encoder` implementation and is scored by the same harness — no other changes required. This redesign deliberately isolates that seam.
- **Research supervisor direction.** May add detectors, retune thresholds, or pull in deferred richer landmarks (MediaPipe Hands, Face Mesh). The detector catalog and threshold table are structured to absorb these additively.

---

## 10. Testing

**Unit (pure math, no network):**
- `features.py`: synthetic motion with known geometry → assert computed signals (wrist rise → zone transition + speed peak; known elbow geometry → angle; synthetic head turn → yaw sign/magnitude).
- `detect.py`: one clear crossing → exactly one event with correct span/peak; sub-threshold jitter → zero events; too-short blip → filtered by `min_duration`.
- `encoders.py`: both encoders emit the documented text shape from a fixed timeline.

**Integration (mocked LLM):**
- Full run with mocked OpenAI response → all 8 keys present, `evidence`/`startSec` present, and **every output event maps to a detected candidate** (grounding invariant).

**Eval:**
- Hand-made `analysis.json` + `ground_truth.json` with known overlaps → assert expected recall/precision/IoU.

**Smoke (real LLM, real video):**
- `python -m src.main <video> --encoder features --debug` → eyeball against the video, as today.

---

## 11. Constraints carried from the PRD

- The 8 top-level schema keys must never be renamed or removed; only additive keys are introduced here.
- Python 3.11; MediaPipe on Windows; `pathlib.Path` for all file I/O; `str(Path(...))` for `cv2.VideoCapture`.
- `gpt-4.1-nano` is text-only — all intelligence depends on the encoding quality and the prompt.
- The "no hardcoded heuristics" guidance in the PRD is **superseded** by stakeholder direction: explicit detection heuristics are now central. The threshold table keeps them interpretable, and the A/B harness keeps the experiment honest.
