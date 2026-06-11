# pitchme — Hybrid Pipeline: Trimmed Detector Base + Keyframe-VLM Sidecar

**Date:** 2026-06-11
**Status:** Design — approved by user, pending implementation plan
**Supersedes (partially):** `2026-06-04-mediapipe-pipeline-grounding-design.md` — this design trims that
pipeline's research machinery (RawEncoder baseline, A/B comparison) and adds a vision sidecar. Everything
else from the base design carries forward unchanged and is referenced, not restated, here.
**Scope:** `Third Trial/src/` analysis pipeline only. No API/worker/frontend changes.

---

## 1. Problem

The base design replaces "raw coordinates → LLM guesses" with "code detects movement events → LLM narrates
them," which covers `handGestures`, `headDirectionAndMovements`, and `postureAndBodyChanges` at near-zero
API cost. But 13 pose landmarks cannot see **facial expression** or **gaze/eye contact** — two categories
the product wants feedback on. A full-video VLM pass is what this project exists to eliminate (too
expensive). Stakeholder direction: build the hybrid — detectors for movement, plus a **keyframe-based VLM
sidecar** that pays vision prices on only ~8 still frames per video.

## 2. Decisions made during brainstorming

| Decision | Choice |
|---|---|
| Relation to base plan | **Trimmed base + hybrid in one plan.** Drop RawEncoder, `fixed_windows`, raw prompt mode, `--encoder` flag, `format_comparison`/`--compare`. Keep everything else from the base plan. |
| Validation | **Scoring harness + per-run cost tracking.** Single-pipeline recall/precision/IoU vs hand-annotated ground truth; token-level cost accounting printed with every run. |
| Keyframe policy | **8 frames per video (configurable):** detected-event peaks first, uniform fill second, 5 s minimum gap. |
| VLM model | **`gpt-4.1-nano` default** for both the narration call and the vision call (env/flag overridable; upgrade path to `gpt-4.1-mini` is a config change). |
| VLM scope | **Face + gaze only** — `facialExpression` and `eyeMovements`. Constrained vocabularies. Nothing else. |
| Architecture | **A: parallel sidecar.** Two narrow API calls (text narration, vision keyframes) merged and grounded in code. |

## 3. Architecture

```
video.mp4
  ├─▶ extract_landmarks.py   (5 fps; normalized landmarks + coarse global signal)   [base, unchanged]
  │     ▼
  │   features.py            (per-frame signals)                                    [base, unchanged]
  │     ▼
  │   detect.py              (thresholds + hysteresis → candidate movement events)  [base, unchanged]
  │     ▼
  │   ┌─────────────────────────────────┬─────────────────────────────────────┐
  │   │ NARRATION CALL (text)           │ KEYFRAME SIDECAR (vision)           │
  │   │ encoders.FeatureEncoder         │ keyframes.select_keyframes()        │
  │   │ prompt.build_system_prompt()    │ vlm_analyze.grab + one vision call  │◀── reads video again
  │   │ llm_analyze.analyze_movement()  │ vlm_analyze.analyze_keyframes()     │
  │   │ → handGestures, head*, posture* │ → facialExpression, eyeMovements    │
  │   └────────────────┬────────────────┴──────────────┬──────────────────────┘
  │                    ▼                               ▼
  │              pipeline.run_pipeline()  — orchestration, merge, grounding firewall, cost tally
  │                    ▼
  │   outputs/analysis.json  +  outputs/costs.json  +  console summary
  └─▶ eval.py — recall/precision/IoU vs ground truth + cost summary
```

Failure principle: **the movement report is never hostage to the sidecar.** The vision call failing
degrades to empty face/gaze categories, not a failed job.

## 4. Module responsibilities

| File | Status | Responsibility |
|---|---|---|
| `src/extract_landmarks.py` | modify (base Task 1) | `compute_global()`; emit `"global"` per frame; default 5 fps. |
| `src/features.py` | create (base Tasks 2–3) | Geometry helpers + `compute_signals()`. |
| `src/detect.py` | create (base Tasks 4–6) | `THRESHOLDS`, `detect_events()`, `detect_transitions()`, `detect_candidates()`. |
| `src/encoders.py` | create (trimmed base Task 7) | `FeatureEncoder` only. No `RawEncoder`, no `fixed_windows`. |
| `src/prompt.py` | modify (trimmed base Task 9) | Narration prompt, features mode only: `build_system_prompt(duration_s, input_format_doc)`. Keep `SCHEMA_KEYS`, `_to_mmss`. |
| `src/llm_analyze.py` | modify (trimmed base Task 10) | `analyze_movement(frames, candidates, model, client, debug_dir)` → movement-category events; grounding filter + MM:SS fill for those categories. |
| `src/keyframes.py` | **new** | Pure logic: `select_keyframes(candidates, duration_s, budget=8, min_gap=5.0) -> list[float]`. |
| `src/vlm_analyze.py` | **new** | `grab_frames(video_path, times)` (OpenCV seek → ≤512 px JPEG → base64) and `analyze_keyframes(video_path, times, duration_s, model, client, debug_dir)` → `{"facialExpression": [...], "eyeMovements": [...]}`. |
| `src/costs.py` | **new** | Dated `PRICES` table; `call_cost(model, usage) -> dict`; `summarize(costs) -> str`. |
| `src/pipeline.py` | **new** | `run_pipeline(video_path, fps=5.0, keyframe_budget=8, vlm=True, ...) -> (report, costs)`. Single entry point for CLI and eval. Merge + final schema enforcement. |
| `src/main.py` | modify | `build_parser()` with `--fps`, `--keyframes`, `--no-vlm`, `--vlm-model`, `--outdir`, `--skip-llm`, `--debug`; thin wrapper over `pipeline`. |
| `src/eval.py` | create (trimmed base Tasks 12–13) | `score()` (greedy category+IoU match), CLI that runs the pipeline and prints score table + cost summary. No A/B. |
| `tests/…` | create | Mirrors every module above; mocked clients; synthetic video fixture for frame grabbing. |
| `tests/fixtures/ground_truth_template.json` | create | Annotation skeleton incl. facial/gaze example rows. |

## 5. Keyframe selection (`keyframes.py`)

Deterministic, pure, unit-testable:

1. **Score candidates:** `score = abs(peak_value) / THRESHOLDS[signal]["threshold"]` — "times over
   threshold," comparable across signals. Zone-transition candidates (`peak_value is None`) score `1.0`.
2. **Greedy pick** candidate `peak_time`s in descending score order; skip any within `min_gap` (5 s) of an
   already-picked time. Stop at `budget` (8).
3. **Uniform fill:** if under budget, walk the grid `duration * (i + 0.5) / budget` for `i in
   range(budget)` and add grid points that respect `min_gap` until the budget is met.
4. **Edge cases:** no candidates → pure uniform grid; `duration <= min_gap` → single midpoint frame;
   `budget=0` → empty list (sidecar skipped); result sorted ascending; timestamps rounded to 0.1 s.

## 6. The vision call (`vlm_analyze.py`)

**Frame grab:** `cv2.VideoCapture` → `cap.set(CAP_PROP_POS_MSEC, t*1000)` → `read()` → downscale so the
long side ≤ 512 px → JPEG (quality 80) → base64. A failed read skips that keyframe (logged).

**One chat-completions call.** User content interleaves, per keyframe, a text part `"Frame at t=<t>s"` and
an image part (`detail: "low"`). System prompt (narrow on purpose):

- Role: public-speaking coach examining still frames of a speaker.
- For each frame report ONLY:
  - `expression`: one of `neutral | smile | frown | tense | surprised | other`
  - `gaze`: one of `camera | left | right | up | down`
  - `note`: one short sentence — observation + coaching implication, about the face/gaze only.
- Return JSON: `{"frames": [{"t": <exact timestamp given>, "expression": "...", "gaze": "...", "note": "..."}]}`
- No comments on environment, clothing, identity, movement, or anything outside the face.

Returned `t` values are matched against the sent keyframe list after rounding to 0.1 s; frames whose `t`
matches nothing sent, or whose `expression`/`gaze` is off-vocabulary, are dropped at parse time inside
`vlm_analyze` (the sidecar's own grounding filter).

**Mapping to schema events:**

- `expression != "neutral"` → one `facialExpression` event; `gaze != "camera"` → one `eyeMovements` event.
  Neutral-and-at-camera frames produce nothing (no forced filler).
- Event span: `startSec = max(0, t - 1.0)`, `endSec = min(duration, t + 1.0)` (point observations need a
  small interval for display and IoU scoring).
- `label` = the VLM's `note`; `evidence` = built in code, e.g.
  `"keyframe at 00:12: expression=smile, gaze=camera"`; `startTime`/`endTime` = MM:SS from the span.
- No merging of adjacent same-label events in v1 (≤ 8 keyframes bounds the noise; revisit if reports feel
  repetitive).

## 7. Merge + grounding firewall (`pipeline.py`)

- **Movement categories** (`handGestures`, `headDirectionAndMovements`, `postureAndBodyChanges`): an event
  is kept only if `(category, round(startSec,2), round(endSec,2))` matches a detected candidate — the base
  plan's invariant, unchanged.
- **Face/gaze categories**: enforced inside `vlm_analyze` at parse time (see §6) — an event exists only if
  its source keyframe `t` (rounded to 0.1 s) was actually sent AND its `expression`/`gaze` values are from
  the allowed vocabularies. `pipeline.py` treats `vlm_analyze` output as already grounded.
- `audioEvents = []`, `transcription = ""`, `otherEventsInVideo = []` — always (nothing produces them).
- All 8 top-level keys always present. Additive fields only: `startSec`, `endSec`, `evidence` (same
  contract as the base design; frontend-safe).

## 8. Cost tracking (`costs.py`)

- `PRICES` table, dated in a comment (June 2026), USD per 1M tokens:
  `gpt-4.1-nano: (0.10, 0.40)`, `gpt-4.1-mini: (0.40, 1.60)` (input, output). Unknown model → cost `None`,
  never a crash.
- Each API response's `usage` (`prompt_tokens`, `completion_tokens`) → per-call dict
  `{call, model, tokens_in, tokens_out, usd}`.
- `pipeline.run_pipeline` returns `(report, costs)`; CLI writes `outputs/costs.json` and prints one line:
  `Cost: narration $0.00021 (2,103 in / 412 out) + vlm $0.00038 (3,720 in / 305 out) = $0.00059 total`.
- Costs never enter `analysis.json` (operational artifact, not report content).

## 9. Eval (`eval.py`)

- `score(analysis, ground_truth, iou_threshold=0.3)` — greedy match by category + best temporal IoU;
  reports recall / precision / mean-IoU / counts, overall and per category. Scored categories:
  `postureAndBodyChanges`, `facialExpression`, `handGestures`, `headDirectionAndMovements`,
  `eyeMovements`. (`otherEventsInVideo` always empty → excluded.)
- CLI: `python -m src.eval <video> <ground_truth.json> [--fps] [--keyframes] [--no-vlm]` → runs
  `pipeline.run_pipeline` once, prints the score table and the cost summary together.
- Ground-truth template includes movement AND facial/gaze example rows with the how-to.
- Caveat carried from base design: one annotated video validates that video, not generalization; the
  harness accepts more annotated clips later.

## 10. Error handling

| Failure | Behavior |
|---|---|
| Vision call raises / unparseable JSON | Retry once; on second failure log a warning, face+gaze categories ship empty, report still produced |
| Frame grab fails at a timestamp | Skip that keyframe, continue with the rest |
| VLM returns unknown timestamps / off-vocab values | Grounding filter drops them |
| Narration call fails | Hard error (no report worth shipping without movement analysis) |
| No pose detected in the entire video | No candidates → uniform keyframes still give facial feedback; movement categories empty |
| `--no-vlm` / `--keyframes 0` | Sidecar skipped entirely; face/gaze categories empty; zero vision cost |

## 11. Testing

- **Unit (pure, no network, no real video):** `keyframes.py` (budget, min-gap, peak-priority,
  uniform-fill, empty/short/zero-budget edges); `costs.py` (token math, unknown model);
  `vlm_analyze` mapping (neutral filtered, spans clamped, vocab/timestamp grounding); `features.py`,
  `detect.py`, `encoders.py`, `prompt.py`, `eval.score` — as in the base plan.
- **Integration (mocked OpenAI clients):** `pipeline.run_pipeline` end-to-end with both clients faked →
  all 8 keys, both grounding invariants, costs tallied; `grab_frames` against a tiny synthetic video
  written with `cv2.VideoWriter` into `tmp_path`.
- **Smoke (real API, real video):** `python -m src.main "WIN_20260512_14_55_26_Pro.mp4" --debug` →
  eyeball `analysis.json`; annotate ground truth; run `python -m src.eval … ` for the quality + cost table.

## 12. Constraints carried forward

- The 8 top-level schema keys are never renamed or removed; additive fields only.
- Python 3.11; MediaPipe on Windows; `pathlib.Path` for file I/O; `str(Path(...))` into `cv2.VideoCapture`.
- All model names/temperatures via env (`LLM_MODEL`, `VLM_MODEL`, `LLM_TEMPERATURE`) with CLI overrides.
- Privacy note: the sidecar sends user face images to the OpenAI API (pose coordinates did not). Flag in
  the product's privacy policy before launch; out of scope for this prototype.
- Deferred (explicitly out of scope for v1): MediaPipe Face Landmarker blendshapes as a free local
  replacement for the VLM sidecar; adjacent-event merging; Batch API; threshold auto-tuning (`--tune`).
