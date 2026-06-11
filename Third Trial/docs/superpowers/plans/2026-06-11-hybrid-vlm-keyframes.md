# Hybrid Pipeline (Trimmed Detector Base + Keyframe-VLM Sidecar) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Movement feedback from code-detected MediaPipe events narrated by a cheap text LLM, plus facial-expression/gaze feedback from one vision call on ~8 selected keyframes — full report for well under $0.01/video, with ground-truth scoring and per-run cost accounting.

**Architecture:** `extract_landmarks` (5 fps, normalized + global) → `features.py` signals → `detect.py` candidate events → two parallel narrow API calls: `llm_analyze.analyze_movement` (text nano narrates candidates) and `vlm_analyze.analyze_keyframes` (vision nano reads keyframes chosen by `keyframes.py`) → `pipeline.py` merges with a two-sided grounding firewall and tallies costs via `costs.py` → `eval.py` scores against hand-annotated ground truth.

**Tech Stack:** Python 3.11, MediaPipe Tasks, OpenCV, OpenAI SDK (`gpt-4.1-nano` default for both calls), pytest. All work under `Third Trial/`; run commands from that directory with the venv active (`.venv\Scripts\Activate.ps1`).

**Spec:** `docs/superpowers/specs/2026-06-11-hybrid-vlm-keyframes-design.md`
**Supersedes:** the 2026-06-04 plan (`RawEncoder`, `fixed_windows`, raw prompt mode, `--encoder`, `--compare` are deliberately NOT built).

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `src/extract_landmarks.py` | modify | Add `compute_global()`; emit `"global"` per frame; default fps 5. |
| `src/features.py` | create | Pure geometry/motion helpers + `compute_signals()`. |
| `src/detect.py` | create | `THRESHOLDS` (movement only — no mouth_width row), `detect_events()`, `detect_transitions()`, `detect_candidates()`. |
| `src/encoders.py` | create | `FeatureEncoder` only: candidates → prompt text. |
| `src/prompt.py` | modify | Narration-only `build_system_prompt(duration_s, input_format_doc)`. |
| `src/llm_analyze.py` | modify | `analyze_movement(frames, candidates, ...) -> (report, usage)`; movement grounding + MM:SS fill; non-movement keys forced empty. |
| `src/keyframes.py` | create | `select_keyframes(candidates, duration_s, budget, min_gap)` — pure logic. |
| `src/costs.py` | create | Dated price table; `call_cost()`, `summarize()`. |
| `src/vlm_analyze.py` | create | `frames_to_events()` (pure mapping + grounding), `grab_frames()`, `analyze_keyframes()` (vision call, retry-once, degrade-to-empty). |
| `src/pipeline.py` | create | `run_pipeline()` — single orchestration entry point for CLI and eval. |
| `src/main.py` | modify | `build_parser()` with `--fps/--keyframes/--no-vlm/--vlm-model`; thin wrapper over pipeline; writes analysis.json + costs.json. |
| `src/eval.py` | create | `score()` (category + IoU), CLI printing score table + cost line. |
| `tests/test_extract_landmarks.py` | append | `compute_global` tests. |
| `tests/test_features.py` | create | Geometry + `compute_signals` tests. |
| `tests/test_detect.py` | create | Detector + transitions + candidates tests. |
| `tests/test_encoders.py` | create | `FeatureEncoder` text shape. |
| `tests/test_prompt.py` | create | Prompt substring tests. |
| `tests/test_llm_analyze.py` | create | Mocked-LLM tests incl. grounding invariant + usage passthrough. |
| `tests/test_keyframes.py` | create | Budget/min-gap/priority/edge tests. |
| `tests/test_costs.py` | create | Token math, unknown model, summary line. |
| `tests/test_vlm_analyze.py` | create | Mapping/grounding tests; synthetic-video `grab_frames`; degrade-on-failure. |
| `tests/test_pipeline.py` | create | Mocked end-to-end: 8 keys, both grounding invariants, costs. |
| `tests/test_main.py` | create | Argparse defaults. |
| `tests/test_eval.py` | create | Scoring tests incl. eyeMovements. |
| `tests/test_pipeline_integration.py` | create | Candidates → narration → merge round trip. |
| `tests/fixtures/ground_truth_template.json` | create | Annotation skeleton incl. facial/gaze rows. |

**Build order rationale:** pure math first (Tasks 1–3), detection (4–6), encoding+prompt+narration (7–9), sidecar pieces smallest-first (10–13), orchestration (14), CLI (15), scoring (16), fixture (17), end-to-end (18).

---

## Task 1: Coarse global signal in `extract_landmarks`

**Files:**
- Modify: `src/extract_landmarks.py`
- Test: `tests/test_extract_landmarks.py` (append)

- [ ] **Step 1: Write the failing tests** — append to `tests/test_extract_landmarks.py`:

```python
from src.extract_landmarks import compute_global


def test_compute_global_midpoint_and_width():
    raw = {"left_shoulder": (0.3, 0.5, 0.0, 1.0), "right_shoulder": (0.7, 0.5, 0.0, 1.0)}
    g = compute_global(raw)
    assert g["mid_x"] == 0.5
    assert g["mid_y"] == 0.5
    assert abs(g["shoulder_w"] - 0.4) < 1e-3


def test_compute_global_none_when_shoulders_coincide():
    raw = {"left_shoulder": (0.5, 0.5, 0.0, 1.0), "right_shoulder": (0.5, 0.5, 0.0, 1.0)}
    assert compute_global(raw) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_extract_landmarks.py::test_compute_global_midpoint_and_width -v`
Expected: FAIL with `ImportError: cannot import name 'compute_global'`

- [ ] **Step 3: Add `compute_global` and wire it into the frame loop** — in `src/extract_landmarks.py`, add after `normalize_frame`:

```python
def compute_global(raw: dict) -> dict | None:
    """
    Coarse un-normalized signal from image-space shoulders.
    Normalization re-centers every frame on the shoulder midpoint, which erases
    whole-body sway/bob/approach. This recovers it in raw image coords [0,1].
    Returns None if the shoulders coincide.
    """
    ls = raw["left_shoulder"]
    rs = raw["right_shoulder"]
    w = ((ls[0] - rs[0]) ** 2 + (ls[1] - rs[1]) ** 2) ** 0.5
    if w < 1e-6:
        return None
    return {
        "mid_x": round((ls[0] + rs[0]) / 2, 4),
        "mid_y": round((ls[1] + rs[1]) / 2, 4),
        "shoulder_w": round(w, 4),
    }
```

Then update the two `frames.append(...)` calls inside `extract_landmarks`. Replace:

```python
                if not result.pose_landmarks:
                    frames.append({"t": t, "landmarks": None})
                else:
                    lm = result.pose_landmarks[0]  # first (and usually only) person
                    raw = {
                        name: (lm[idx].x, lm[idx].y, lm[idx].z, lm[idx].visibility)
                        for name, idx in KEEP.items()
                    }
                    normalized = normalize_frame(raw)
                    frames.append({"t": t, "landmarks": normalized})
```

with:

```python
                if not result.pose_landmarks:
                    frames.append({"t": t, "landmarks": None, "global": None})
                else:
                    lm = result.pose_landmarks[0]  # first (and usually only) person
                    raw = {
                        name: (lm[idx].x, lm[idx].y, lm[idx].z, lm[idx].visibility)
                        for name, idx in KEEP.items()
                    }
                    normalized = normalize_frame(raw)
                    frames.append({"t": t, "landmarks": normalized, "global": compute_global(raw)})
```

- [ ] **Step 4: Change the default sampling rate to 5 fps** — in `extract_landmarks`'s signature, change `target_fps: float = 3.0` to `target_fps: float = 5.0`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_extract_landmarks.py -v`
Expected: PASS (all, including the existing tests — `normalize_frame` is untouched)

- [ ] **Step 6: Commit**

```bash
git add src/extract_landmarks.py tests/test_extract_landmarks.py
git commit -m "feat: emit coarse global signal per frame; default 5 fps"
```

---

## Task 2: Geometry helpers in `features.py`

**Files:**
- Create: `src/features.py`
- Test: `tests/test_features.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_features.py`:

```python
from src.features import (
    angle_deg,
    wrist_zone,
    head_yaw,
    head_pitch,
    head_roll,
    shoulder_roll,
    torso_twist,
    mouth_width,
)


def test_angle_straight_is_180():
    # a, b, c colinear with b in the middle → 180 degrees
    assert abs(angle_deg((-1, 0), (0, 0), (1, 0)) - 180.0) < 1e-6


def test_angle_right_is_90():
    assert abs(angle_deg((0, -1), (0, 0), (1, 0)) - 90.0) < 1e-6


def test_wrist_zone_boundaries():
    assert wrist_zone(-0.8) == "above_head"
    assert wrist_zone(-0.3) == "above_shoulder"
    assert wrist_zone(0.2) == "chest"
    assert wrist_zone(0.9) == "waist_down"


def test_head_yaw_positive_when_nose_right_of_ears():
    lm = {"nose": (0.4, 0, 0, 1), "left_ear": (0.0, 0, 0, 1), "right_ear": (0.0, 0, 0, 1)}
    assert head_yaw(lm) == 0.4


def test_head_roll_sign_follows_eye_tilt():
    lm = {"left_eye": (0, 0.2, 0, 1), "right_eye": (0, -0.1, 0, 1)}
    assert head_roll(lm) == round(0.2 - (-0.1), 3)


def test_shoulder_and_torso_and_pitch_and_mouth():
    lm = {
        "left_shoulder": (-0.5, 0.1, 0.3, 1), "right_shoulder": (0.5, -0.1, 0.0, 1),
        "nose": (0.0, -0.4, 0, 1), "left_eye": (-0.1, -0.5, 0, 1), "right_eye": (0.1, -0.5, 0, 1),
        "mouth_left": (-0.1, 0.0, 0, 1), "mouth_right": (0.1, 0.0, 0, 1),
    }
    assert shoulder_roll(lm) == round(0.1 - (-0.1), 3)
    assert torso_twist(lm) == round(0.3 - 0.0, 3)
    assert head_pitch(lm) == round(-0.4 - (-0.5), 3)
    assert mouth_width(lm) == 0.2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.features'`

- [ ] **Step 3: Create `src/features.py` with the helpers**

```python
import math

# y is down-positive; the shoulder line sits at y = 0.
_ZONE_ABOVE_HEAD = -0.6
_ZONE_ABOVE_SHOULDER = -0.1
_ZONE_CHEST = 0.4


def angle_deg(a, b, c) -> float:
    """Angle at vertex b formed by a-b-c, in degrees [0, 180]. Uses x, y only."""
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    na = math.hypot(bax, bay)
    nc = math.hypot(bcx, bcy)
    if na < 1e-9 or nc < 1e-9:
        return 0.0
    cos = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / (na * nc)))
    return round(math.degrees(math.acos(cos)), 1)


def wrist_zone(wrist_y: float) -> str:
    """Classify wrist height by normalized y."""
    if wrist_y < _ZONE_ABOVE_HEAD:
        return "above_head"
    if wrist_y < _ZONE_ABOVE_SHOULDER:
        return "above_shoulder"
    if wrist_y < _ZONE_CHEST:
        return "chest"
    return "waist_down"


def head_yaw(lm: dict) -> float:
    """Nose x relative to the ear midpoint. Sign indicates turn direction."""
    ear_mid_x = (lm["left_ear"][0] + lm["right_ear"][0]) / 2
    return round(lm["nose"][0] - ear_mid_x, 3)


def head_pitch(lm: dict) -> float:
    """Nose y relative to the eye-line midpoint. Sign indicates up/down."""
    eye_mid_y = (lm["left_eye"][1] + lm["right_eye"][1]) / 2
    return round(lm["nose"][1] - eye_mid_y, 3)


def head_roll(lm: dict) -> float:
    """Eye-line tilt (left_eye.y - right_eye.y)."""
    return round(lm["left_eye"][1] - lm["right_eye"][1], 3)


def shoulder_roll(lm: dict) -> float:
    """Shoulder-line tilt (left_shoulder.y - right_shoulder.y)."""
    return round(lm["left_shoulder"][1] - lm["right_shoulder"][1], 3)


def torso_twist(lm: dict) -> float:
    """Depth difference between shoulders (left.z - right.z) → torso rotation."""
    return round(lm["left_shoulder"][2] - lm["right_shoulder"][2], 3)


def mouth_width(lm: dict) -> float:
    """Distance between mouth corners. Computed for completeness/tuning; no
    detector consumes it — facial expression comes from the VLM sidecar."""
    return round(
        math.hypot(
            lm["mouth_left"][0] - lm["mouth_right"][0],
            lm["mouth_left"][1] - lm["mouth_right"][1],
        ),
        3,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_features.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "feat: add per-frame geometry helpers (angles, zones, head/shoulder pose)"
```

---

## Task 3: `compute_signals` — per-frame signal timeline

**Files:**
- Modify: `src/features.py`
- Test: `tests/test_features.py` (append)

- [ ] **Step 1: Write the failing tests** — append to `tests/test_features.py`:

```python
from src.features import compute_signals


def _frame(t, wrist_y, global_=None):
    lm = {
        "nose": (0.0, -0.4, 0, 1), "left_eye": (-0.1, -0.5, 0, 1), "right_eye": (0.1, -0.5, 0, 1),
        "left_ear": (-0.2, -0.45, 0, 1), "right_ear": (0.2, -0.45, 0, 1),
        "mouth_left": (-0.1, 0.0, 0, 1), "mouth_right": (0.1, 0.0, 0, 1),
        "left_shoulder": (-0.5, 0.0, 0, 1), "right_shoulder": (0.5, 0.0, 0, 1),
        "left_elbow": (-0.6, 0.5, 0, 1), "right_elbow": (0.6, 0.5, 0, 1),
        "left_wrist": (-0.7, wrist_y, 0, 1), "right_wrist": (0.7, wrist_y, 0, 1),
    }
    return {"t": t, "landmarks": lm, "global": global_}


def test_compute_signals_shape_and_speed():
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]  # both wrists rise
    sig = compute_signals(frames)
    assert len(sig) == 2
    assert sig[0]["signals"]["right_wrist_speed"] == 0.0          # no previous frame
    assert sig[1]["signals"]["right_wrist_zone"] == "above_shoulder"
    assert sig[1]["signals"]["right_wrist_speed"] > 0.0           # moved 1.0 over 0.2s


def test_compute_signals_handles_none_landmarks():
    frames = [{"t": 0.0, "landmarks": None, "global": None}, _frame(0.2, 0.2)]
    sig = compute_signals(frames)
    assert sig[0]["signals"] is None
    assert sig[1]["signals"]["right_wrist_speed"] == 0.0          # previous frame was None → no speed


def test_compute_signals_passes_global_through():
    frames = [_frame(0.0, 0.2, global_={"mid_x": 0.5, "mid_y": 0.4, "shoulder_w": 0.3})]
    s = compute_signals(frames)[0]["signals"]
    assert s["sway_x"] == 0.5 and s["bob_y"] == 0.4 and s["approach"] == 0.3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_features.py::test_compute_signals_shape_and_speed -v`
Expected: FAIL with `ImportError: cannot import name 'compute_signals'`

- [ ] **Step 3: Add `compute_signals` and `_dist` to `src/features.py`**

```python
def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def compute_signals(frames: list[dict]) -> list[dict]:
    """
    Per-frame derived signals aligned 1:1 with frames.
    Each entry: {"t": float, "signals": {...} | None}.
    signals is None when the frame has no landmarks. Speed is computed against
    the previous valid frame and is 0.0 after a gap or at the start.
    """
    out: list[dict] = []
    prev_lm = None
    prev_t = None
    for f in frames:
        lm = f.get("landmarks")
        t = f["t"]
        if lm is None:
            out.append({"t": t, "signals": None})
            prev_lm, prev_t = None, None
            continue

        sig = {
            "left_wrist_zone": wrist_zone(lm["left_wrist"][1]),
            "right_wrist_zone": wrist_zone(lm["right_wrist"][1]),
            "left_elbow_angle": angle_deg(lm["left_shoulder"], lm["left_elbow"], lm["left_wrist"]),
            "right_elbow_angle": angle_deg(lm["right_shoulder"], lm["right_elbow"], lm["right_wrist"]),
            "wrist_distance": round(_dist(lm["left_wrist"], lm["right_wrist"]), 3),
            "head_yaw": head_yaw(lm),
            "head_pitch": head_pitch(lm),
            "head_roll": head_roll(lm),
            "shoulder_roll": shoulder_roll(lm),
            "torso_twist": torso_twist(lm),
            "mouth_width": mouth_width(lm),
        }

        if prev_lm is not None and prev_t is not None and t > prev_t:
            dt = t - prev_t
            sig["left_wrist_speed"] = round(_dist(lm["left_wrist"], prev_lm["left_wrist"]) / dt, 3)
            sig["right_wrist_speed"] = round(_dist(lm["right_wrist"], prev_lm["right_wrist"]) / dt, 3)
        else:
            sig["left_wrist_speed"] = 0.0
            sig["right_wrist_speed"] = 0.0

        g = f.get("global")
        if g:
            sig["sway_x"] = g["mid_x"]
            sig["bob_y"] = g["mid_y"]
            sig["approach"] = g["shoulder_w"]

        out.append({"t": t, "signals": sig})
        prev_lm, prev_t = lm, t
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_features.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "feat: compute per-frame signal timeline with speed and global passthrough"
```

---

## Task 4: `detect_events` core + `THRESHOLDS` (movement only)

**Files:**
- Create: `src/detect.py`
- Test: `tests/test_detect.py`

> Divergence from the 2026-06-04 plan: NO `mouth_width` row in `THRESHOLDS`. Facial
> expression comes from the VLM sidecar, so no detector maps to `facialExpression`.

- [ ] **Step 1: Write the failing tests** — create `tests/test_detect.py`:

```python
from src.detect import THRESHOLDS, detect_events


def test_detect_one_sustained_event():
    times = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    values = [0.0, 0.0, 1.0, 1.2, 0.9, 0.0]
    ev = detect_events(times, values, threshold=0.5, min_duration=0.3)
    assert len(ev) == 1
    assert ev[0]["start"] == 0.4
    assert ev[0]["end"] == 0.8
    assert ev[0]["peak_time"] == 0.6
    assert ev[0]["direction"] == "increase"


def test_detect_ignores_subthreshold_jitter():
    times = [0.0, 0.2, 0.4, 0.6]
    values = [0.1, -0.2, 0.15, -0.1]
    assert detect_events(times, values, threshold=0.5, min_duration=0.3) == []


def test_detect_filters_short_blip():
    times = [0.0, 0.2, 0.4, 0.6]
    values = [0.0, 1.0, 0.0, 0.0]  # single sample over threshold → duration 0
    assert detect_events(times, values, threshold=0.5, min_duration=0.3) == []


def test_detect_uses_rolling_baseline():
    # value sits at a high constant baseline, then dips — absolute threshold would
    # fire on the whole series, but deviation-from-baseline only fires on the dip.
    times = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    values = [5.0, 5.0, 5.0, 4.0, 3.9, 5.0, 5.0]
    ev = detect_events(times, values, threshold=0.8, min_duration=0.3, baseline_window=5)
    assert len(ev) == 1
    assert ev[0]["direction"] == "decrease"


def test_thresholds_have_no_facial_category():
    assert all(cfg["category"] != "facialExpression" for cfg in THRESHOLDS.values())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_detect.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.detect'`

- [ ] **Step 3: Create `src/detect.py` with the threshold table and core detector**

```python
import statistics

# Detection thresholds. One row per signal. Tunable against ground truth (eval.py).
#   threshold        : how far from baseline counts as "notable"
#   min_duration     : seconds the deviation must persist
#   baseline_window  : samples for the rolling-median baseline (0 = absolute, baseline 0)
#   category         : which output-schema key this signal maps to
# Note: no facialExpression detectors — face/gaze come from the VLM sidecar.
THRESHOLDS = {
    "right_wrist_speed": {"threshold": 0.5, "min_duration": 0.4, "baseline_window": 0, "category": "handGestures"},
    "left_wrist_speed":  {"threshold": 0.5, "min_duration": 0.4, "baseline_window": 0, "category": "handGestures"},
    "wrist_distance":    {"threshold": 0.4, "min_duration": 0.6, "baseline_window": 9, "category": "handGestures"},
    "right_elbow_angle": {"threshold": 35.0, "min_duration": 0.6, "baseline_window": 9, "category": "handGestures"},
    "left_elbow_angle":  {"threshold": 35.0, "min_duration": 0.6, "baseline_window": 9, "category": "handGestures"},
    "head_yaw":          {"threshold": 0.15, "min_duration": 0.4, "baseline_window": 9, "category": "headDirectionAndMovements"},
    "head_pitch":        {"threshold": 0.12, "min_duration": 0.4, "baseline_window": 9, "category": "headDirectionAndMovements"},
    "head_roll":         {"threshold": 0.12, "min_duration": 0.4, "baseline_window": 9, "category": "headDirectionAndMovements"},
    "shoulder_roll":     {"threshold": 0.15, "min_duration": 0.6, "baseline_window": 9, "category": "postureAndBodyChanges"},
    "torso_twist":       {"threshold": 0.20, "min_duration": 0.6, "baseline_window": 9, "category": "postureAndBodyChanges"},
    "sway_x":            {"threshold": 0.03, "min_duration": 0.8, "baseline_window": 15, "category": "postureAndBodyChanges"},
    "approach":          {"threshold": 0.03, "min_duration": 0.8, "baseline_window": 15, "category": "postureAndBodyChanges"},
}

HYSTERESIS = 0.6  # deactivate when |deviation| drops below threshold * HYSTERESIS


def _rolling_median(values: list[float], window: int) -> list[float]:
    if window <= 1:
        return [0.0] * len(values)
    half = window // 2
    out = []
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        out.append(statistics.median(values[lo:hi]))
    return out


def _finalize(times, dev, lo, hi) -> dict:
    seg = dev[lo:hi + 1]
    peak_local = max(range(len(seg)), key=lambda k: abs(seg[k]))
    pv = seg[peak_local]
    return {
        "start": round(times[lo], 2),
        "end": round(times[hi], 2),
        "peak_value": round(pv, 3),
        "peak_time": round(times[lo + peak_local], 2),
        "direction": "increase" if pv >= 0 else "decrease",
    }


def detect_events(times, values, threshold, min_duration, baseline_window=0, hysteresis=HYSTERESIS):
    """
    Find spans where |value - baseline| stays above `threshold`, with hysteresis to
    avoid flicker. Spans shorter than `min_duration` seconds are dropped.
    Returns [{start, end, peak_value, peak_time, direction}], sorted by start.
    """
    n = len(values)
    if n == 0:
        return []
    baseline = _rolling_median(values, baseline_window) if baseline_window > 0 else [0.0] * n
    dev = [values[i] - baseline[i] for i in range(n)]
    on_thr = threshold
    off_thr = threshold * hysteresis

    events = []
    active = False
    start_i = 0
    for i in range(n):
        mag = abs(dev[i])
        if not active and mag >= on_thr:
            active, start_i = True, i
        elif active and mag < off_thr:
            events.append(_finalize(times, dev, start_i, i - 1))
            active = False
    if active:
        events.append(_finalize(times, dev, start_i, n - 1))

    return [e for e in events if (e["end"] - e["start"]) >= min_duration]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_detect.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/detect.py tests/test_detect.py
git commit -m "feat: add threshold/hysteresis event detector and movement THRESHOLDS table"
```

---

## Task 5: `detect_transitions` for categorical zone signals

**Files:**
- Modify: `src/detect.py`
- Test: `tests/test_detect.py` (append)

- [ ] **Step 1: Write the failing test** — append to `tests/test_detect.py`:

```python
from src.detect import detect_transitions


def test_detect_transitions_fires_on_zone_change():
    times = [0.0, 0.2, 0.4, 0.6]
    zones = ["chest", "chest", "above_shoulder", "above_shoulder"]
    ev = detect_transitions(times, zones)
    assert len(ev) == 1
    assert ev[0]["from_zone"] == "chest"
    assert ev[0]["to_zone"] == "above_shoulder"
    assert ev[0]["start"] == 0.2
    assert ev[0]["end"] == 0.4


def test_detect_transitions_skips_none():
    times = [0.0, 0.2, 0.4]
    zones = ["chest", None, "above_shoulder"]
    assert detect_transitions(times, zones) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_detect.py::test_detect_transitions_fires_on_zone_change -v`
Expected: FAIL with `ImportError: cannot import name 'detect_transitions'`

- [ ] **Step 3: Add `detect_transitions` to `src/detect.py`**

```python
def detect_transitions(times, zones) -> list[dict]:
    """
    Emit an event at each change between consecutive non-None categorical values.
    Returns [{start, end, from_zone, to_zone}] where the change spans samples i-1 → i.
    """
    events = []
    for i in range(1, len(zones)):
        a, b = zones[i - 1], zones[i]
        if a is not None and b is not None and a != b:
            events.append({
                "start": round(times[i - 1], 2),
                "end": round(times[i], 2),
                "from_zone": a,
                "to_zone": b,
            })
    return events
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_detect.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/detect.py tests/test_detect.py
git commit -m "feat: add zone-transition detector"
```

---

## Task 6: `detect_candidates` — signals → categorized candidate events

**Files:**
- Modify: `src/detect.py`
- Test: `tests/test_detect.py` (append)

- [ ] **Step 1: Write the failing test** — append to `tests/test_detect.py`:

```python
from src.detect import detect_candidates


def _sig_frame(t, **kw):
    base = {
        "left_wrist_zone": "chest", "right_wrist_zone": "chest",
        "left_elbow_angle": 150.0, "right_elbow_angle": 150.0, "wrist_distance": 1.0,
        "head_yaw": 0.0, "head_pitch": 0.0, "head_roll": 0.0,
        "shoulder_roll": 0.0, "torso_twist": 0.0, "mouth_width": 0.2,
        "left_wrist_speed": 0.0, "right_wrist_speed": 0.0,
    }
    base.update(kw)
    return {"t": t, "signals": base}


def test_detect_candidates_finds_head_turn_and_zone_change():
    frames = [
        _sig_frame(0.0),
        _sig_frame(0.2),
        _sig_frame(0.4, head_yaw=0.3, right_wrist_zone="above_shoulder"),
        _sig_frame(0.6, head_yaw=0.32, right_wrist_zone="above_shoulder"),
        _sig_frame(0.8, head_yaw=0.31, right_wrist_zone="above_shoulder"),
        _sig_frame(1.0),
    ]
    cands = detect_candidates(frames)
    cats = {c["category"] for c in cands}
    assert "headDirectionAndMovements" in cats
    assert any(c["signal"] == "right_wrist_zone" for c in cands)
    # candidates are sorted by start time
    assert cands == sorted(cands, key=lambda c: c["start"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_detect.py::test_detect_candidates_finds_head_turn_and_zone_change -v`
Expected: FAIL with `ImportError: cannot import name 'detect_candidates'`

- [ ] **Step 3: Add `_series`, `_series_zone`, and `detect_candidates` to `src/detect.py`**

```python
def _series(signal_frames, key):
    times, values = [], []
    for sf in signal_frames:
        s = sf["signals"]
        if s is not None and key in s:
            times.append(sf["t"])
            values.append(s[key])
    return times, values


def _series_zone(signal_frames, key):
    times, zones = [], []
    for sf in signal_frames:
        s = sf["signals"]
        times.append(sf["t"])
        zones.append(s[key] if s is not None and key in s else None)
    return times, zones


def detect_candidates(signal_frames) -> list[dict]:
    """
    Turn a per-frame signal timeline (from features.compute_signals) into a flat,
    time-sorted list of candidate events. Each candidate:
      {category, signal, start, end, peak_value, peak_time, direction}
    """
    candidates = []

    for key, cfg in THRESHOLDS.items():
        times, values = _series(signal_frames, key)
        if len(values) < 2:
            continue
        for ev in detect_events(times, values, cfg["threshold"], cfg["min_duration"], cfg["baseline_window"]):
            candidates.append({
                "category": cfg["category"],
                "signal": key,
                "start": ev["start"],
                "end": ev["end"],
                "peak_value": ev["peak_value"],
                "peak_time": ev["peak_time"],
                "direction": ev["direction"],
            })

    for side in ("left", "right"):
        times, zones = _series_zone(signal_frames, f"{side}_wrist_zone")
        for ev in detect_transitions(times, zones):
            candidates.append({
                "category": "handGestures",
                "signal": f"{side}_wrist_zone",
                "start": ev["start"],
                "end": ev["end"],
                "peak_value": None,
                "peak_time": ev["start"],
                "direction": f'{ev["from_zone"]}->{ev["to_zone"]}',
            })

    candidates.sort(key=lambda c: c["start"])
    return candidates
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_detect.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/detect.py tests/test_detect.py
git commit -m "feat: assemble categorized candidate events from signal timeline"
```

---

## Task 7: `encoders.py` — `FeatureEncoder` only

**Files:**
- Create: `src/encoders.py`
- Test: `tests/test_encoders.py`

> Divergence from the 2026-06-04 plan: no `RawEncoder`, no `fixed_windows`, and
> `encode()` takes only `candidates` (no frames/windows params).

- [ ] **Step 1: Write the failing test** — create `tests/test_encoders.py`:

```python
import json
from src.encoders import FeatureEncoder


def test_feature_encoder_emits_one_line_per_candidate():
    enc = FeatureEncoder()
    assert enc.name == "features"
    candidates = [
        {"category": "headDirectionAndMovements", "signal": "head_yaw",
         "start": 0.4, "end": 0.8, "peak_value": 0.31, "peak_time": 0.6, "direction": "increase"},
    ]
    body = enc.encode(candidates)
    parsed = json.loads(body)
    assert len(parsed) == 1
    assert parsed[0]["category"] == "headDirectionAndMovements"
    assert parsed[0]["startSec"] == 0.4
    assert parsed[0]["endSec"] == 0.8
    assert "FORMAT" in enc.input_format_doc().upper()


def test_feature_encoder_empty_candidates_is_valid_json():
    assert json.loads(FeatureEncoder().encode([])) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_encoders.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.encoders'`

- [ ] **Step 3: Create `src/encoders.py`**

```python
import json


class FeatureEncoder:
    """Encode code-detected candidate events as text for the LLM to narrate.
    Kept behind a tiny class so an alternative representation can drop in later."""

    name = "features"

    def input_format_doc(self) -> str:
        return (
            "INPUT FORMAT\n"
            "A JSON array of DETECTED body-language events, one per line. Each event:\n"
            '  {"category": <schema category>, "signal": <which measurement fired>,\n'
            '   "startSec": <float>, "endSec": <float>, "peak": <value or null>,\n'
            '   "peakSec": <float>, "direction": <text, e.g. "increase" or "chest->above_shoulder">}\n'
            "These were detected from body-landmark motion; peak/direction quantify the change."
        )

    def encode(self, candidates) -> str:
        lines = []
        for c in candidates:
            lines.append(json.dumps({
                "category": c["category"],
                "signal": c["signal"],
                "startSec": c["start"],
                "endSec": c["end"],
                "peak": c["peak_value"],
                "peakSec": c["peak_time"],
                "direction": c["direction"],
            }, separators=(",", ":")))
        return "[\n" + ",\n".join(lines) + "\n]"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_encoders.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/encoders.py tests/test_encoders.py
git commit -m "feat: add FeatureEncoder (candidate-event encoding)"
```

---

## Task 8: Rework `prompt.py` for narration

**Files:**
- Modify: `src/prompt.py`
- Test: `tests/test_prompt.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_prompt.py`:

```python
from src.prompt import build_system_prompt, SCHEMA_KEYS


def test_prompt_demands_one_event_per_candidate():
    p = build_system_prompt(60.0, "INPUT FORMAT\n(events here)")
    assert "exactly one event" in p.lower()
    assert "evidence" in p.lower()
    assert "INPUT FORMAT" in p
    for key in SCHEMA_KEYS:
        assert key in p


def test_prompt_states_duration():
    p = build_system_prompt(87.4, "INPUT FORMAT")
    assert "t=87.4" in p
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_prompt.py -v`
Expected: FAIL — `build_system_prompt` currently takes only `duration_s` (TypeError: takes 1 positional argument)

- [ ] **Step 3: Replace the body of `src/prompt.py`**

Keep `SCHEMA_KEYS` and `_to_mmss` exactly as they are. Delete `_PROMPT_STATIC`, the old
`USER_PROMPT_TEMPLATE`, `_compute_segments`, and the old `build_system_prompt`. Add:

```python
USER_PROMPT_TEMPLATE = (
    "Here is the input. Produce only the JSON object described in the system prompt.\n\n{body}"
)

_TASK = """\
You are an expert public-speaking coach. You are given a list of body-language
events that have ALREADY been DETECTED from a speaker's body-landmark motion.
The video runs from t=0.0 to t={duration:.1f} seconds.

{input_format_doc}

YOUR TASK
Narrate the detected events. For EACH input event produce EXACTLY ONE event in
the output, placed under the JSON key named by its "category", reusing its
startSec and endSec unchanged. Do NOT invent, merge, split, drop, or re-time
events. If the input list is empty, every category is an empty list.
"""

_COMMON_RULES = """\
COACHING DETAIL
For every event, "label" must state BOTH the observation AND its public-speaking
implication (e.g. "raises right hand above the shoulder to emphasise a point —
draws attention to a key moment", not just "right hand raised").

"evidence" must cite the specific measured numbers behind the event
(e.g. "right_wrist rose to the above_shoulder zone; head_yaw peaked at 0.31").

NEVER mention anything you cannot derive from the body data: no objects, audio,
clothing, identity, environment, tables, slides, or audience.

OUTPUT SCHEMA (return exactly these 8 keys)
Each event object:
  {"startTime": "MM:SS", "endTime": "MM:SS",
   "startSec": <float>, "endSec": <float>,
   "label": "<observation + implication>", "evidence": "<cited numbers>"}

  "audioEvents": []          (you have no audio)
  "transcription": ""        (you have no audio)
  "eyeMovements": []         (analysed separately from keyframes)
  "facialExpression": []     (analysed separately from keyframes)
  "otherEventsInVideo": []   (nothing maps here)
Do not omit any of the 8 keys: postureAndBodyChanges, facialExpression,
handGestures, headDirectionAndMovements, eyeMovements, audioEvents,
otherEventsInVideo, transcription.
"""


def build_system_prompt(duration_s: float, input_format_doc: str) -> str:
    """Build the narration system prompt: narrate pre-detected candidate events."""
    return _TASK.format(duration=duration_s, input_format_doc=input_format_doc) + "\n" + _COMMON_RULES
```

Note: `_COMMON_RULES` is never run through `.format()`, so it uses single literal braces.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_prompt.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/prompt.py tests/test_prompt.py
git commit -m "refactor: narration-only system prompt (movement categories)"
```

---

## Task 9: Rework `llm_analyze.py` — `analyze_movement` + grounding

**Files:**
- Modify: `src/llm_analyze.py`
- Test: `tests/test_llm_analyze.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_llm_analyze.py`:

```python
import json

from src.detect import detect_candidates
from src.features import compute_signals
from src.llm_analyze import analyze_movement


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeUsage:
    prompt_tokens = 1000
    completion_tokens = 200


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage()


class _FakeClient:
    """Stands in for the OpenAI client; returns a fixed JSON string."""
    def __init__(self, content):
        self._content = content
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        return _FakeResponse(self._content)


def _frame(t, wrist_y):
    lm = {
        "nose": (0.0, -0.4, 0, 1), "left_eye": (-0.1, -0.5, 0, 1), "right_eye": (0.1, -0.5, 0, 1),
        "left_ear": (-0.2, -0.45, 0, 1), "right_ear": (0.2, -0.45, 0, 1),
        "mouth_left": (-0.1, 0.0, 0, 1), "mouth_right": (0.1, 0.0, 0, 1),
        "left_shoulder": (-0.5, 0.0, 0, 1), "right_shoulder": (0.5, 0.0, 0, 1),
        "left_elbow": (-0.6, 0.5, 0, 1), "right_elbow": (0.6, 0.5, 0, 1),
        "left_wrist": (-0.7, wrist_y, 0, 1), "right_wrist": (0.7, wrist_y, 0, 1),
    }
    return {"t": t, "landmarks": lm, "global": None}


def _llm_json(hand_events, head_events):
    return json.dumps({
        "postureAndBodyChanges": [],
        "facialExpression": [{"startSec": 0.0, "endSec": 0.2, "label": "smiles", "evidence": "made up"}],
        "handGestures": hand_events,
        "headDirectionAndMovements": head_events,
        "eyeMovements": [],
        "audioEvents": [{"startSec": 1.0, "endSec": 2.0, "label": "noise"}],
        "otherEventsInVideo": [],
        "transcription": "hello world",
    })


def test_analyze_movement_fills_mmss_and_forces_non_movement_empty():
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]  # wrists rise: waist_down -> above_shoulder
    candidates = detect_candidates(compute_signals(frames))
    assert candidates, "expected zone-transition candidates"
    hand = [c for c in candidates if c["signal"] == "right_wrist_zone"][0]

    llm = _llm_json(
        [{"startSec": hand["start"], "endSec": hand["end"],
          "label": "raises hands", "evidence": f"zone {hand['direction']}"}],
        [],
    )
    report, usage = analyze_movement(frames, candidates, client=_FakeClient(llm))

    assert set(report.keys()) >= {
        "postureAndBodyChanges", "facialExpression", "handGestures",
        "headDirectionAndMovements", "eyeMovements", "audioEvents",
        "otherEventsInVideo", "transcription",
    }
    ev = report["handGestures"][0]
    assert ev["startTime"] == "00:00"          # filled from startSec
    assert ev["evidence"]                      # preserved
    # everything non-movement is forced empty, whatever the LLM said:
    assert report["facialExpression"] == []
    assert report["audioEvents"] == []
    assert report["eyeMovements"] == []
    assert report["transcription"] == ""
    assert usage.prompt_tokens == 1000         # usage passed through for cost tracking


def test_analyze_movement_drops_invented_events():
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]
    candidates = detect_candidates(compute_signals(frames))
    llm = _llm_json([], [{"startSec": 9.9, "endSec": 10.0, "label": "turns head", "evidence": "made up"}])
    report, _ = analyze_movement(frames, candidates, client=_FakeClient(llm))
    assert report["headDirectionAndMovements"] == []   # no matching candidate → dropped
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_llm_analyze.py -v`
Expected: FAIL with `ImportError: cannot import name 'analyze_movement'`

- [ ] **Step 3: Replace `src/llm_analyze.py`**

```python
import json
import os
from pathlib import Path

from openai import OpenAI

from .encoders import FeatureEncoder
from .prompt import SCHEMA_KEYS, USER_PROMPT_TEMPLATE, build_system_prompt, _to_mmss

REQUIRED_KEYS = set(SCHEMA_KEYS)
MOVEMENT_CATEGORIES = ("postureAndBodyChanges", "handGestures", "headDirectionAndMovements")


def video_duration(frames: list[dict]) -> float:
    """Duration from the last frame's timestamp. 0.0 if empty."""
    if not frames:
        return 0.0
    return float(frames[-1].get("t", 0.0))


def _postprocess(parsed: dict, candidates: list[dict]) -> dict:
    """
    Movement grounding + MM:SS fill. Every kept movement event must map to a
    detected candidate by (category, startSec, endSec); unmatched events are
    dropped. All non-movement keys are forced empty — face/gaze are merged in
    later by the pipeline from the VLM sidecar.
    """
    cand_keys = {(c["category"], round(c["start"], 2), round(c["end"], 2)) for c in candidates}

    for key in SCHEMA_KEYS:
        if key == "transcription":
            parsed[key] = ""
            continue
        if key not in MOVEMENT_CATEGORIES:
            parsed[key] = []
            continue
        events = parsed.get(key)
        if not isinstance(events, list):
            parsed[key] = []
            continue
        kept = []
        for ev in events:
            ss, es = ev.get("startSec"), ev.get("endSec")
            if ss is None or es is None:
                continue
            ss, es = float(ss), float(es)
            if (key, round(ss, 2), round(es, 2)) not in cand_keys:
                continue
            ev["startTime"] = _to_mmss(ss)
            ev["endTime"] = _to_mmss(es)
            ev.setdefault("label", "")
            ev.setdefault("evidence", "")
            kept.append(ev)
        parsed[key] = kept
    return parsed


def analyze_movement(
    frames: list[dict],
    candidates: list[dict],
    model: str | None = None,
    temperature: float | None = None,
    client=None,
    debug_dir: str | None = None,
):
    """
    Narrate detected movement candidates with the text LLM.
    Returns (report, usage): report has all 8 schema keys with only movement
    categories populated; usage is the OpenAI usage object (or None) for cost
    tracking. Raises ValueError if the response is missing required keys.
    """
    model = model or os.getenv("LLM_MODEL", "gpt-4.1-nano")
    temperature = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.0"))
    client = client or OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    encoder = FeatureEncoder()
    duration_s = video_duration(frames)
    system_prompt = build_system_prompt(duration_s, encoder.input_format_doc())
    user_content = USER_PROMPT_TEMPLATE.format(body=encoder.encode(candidates))

    if debug_dir:
        dbg = Path(debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        (dbg / "debug_prompt.txt").write_text(
            "=== SYSTEM PROMPT ===\n" + system_prompt
            + "\n\n=== USER PROMPT ===\n" + user_content
            + f"\n\n=== MODEL ===\n{model}\n=== CANDIDATES ===\n{len(candidates)}\n",
            encoding="utf-8",
        )

    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        seed=42,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    raw = response.choices[0].message.content

    if debug_dir:
        (Path(debug_dir) / "debug_response.txt").write_text(raw, encoding="utf-8")

    parsed = json.loads(raw)
    missing = REQUIRED_KEYS - parsed.keys()
    if missing:
        raise ValueError(f"LLM response missing required keys: {missing}\nRaw response:\n{raw}")

    return _postprocess(parsed, candidates), getattr(response, "usage", None)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_llm_analyze.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/llm_analyze.py tests/test_llm_analyze.py
git commit -m "feat: analyze_movement with grounding invariant, MM:SS fill, usage passthrough"
```

---

## Task 10: `keyframes.py` — keyframe selection

**Files:**
- Create: `src/keyframes.py`
- Test: `tests/test_keyframes.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_keyframes.py`:

```python
from src.keyframes import select_keyframes


def _cand(signal, peak_value, peak_time):
    return {
        "category": "handGestures", "signal": signal, "start": peak_time - 0.2,
        "end": peak_time + 0.2, "peak_value": peak_value, "peak_time": peak_time,
        "direction": "increase",
    }


def test_uniform_grid_when_no_candidates():
    ks = select_keyframes([], 80.0, budget=8, min_gap=5.0)
    assert ks == [5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0]


def test_event_peaks_beat_uniform_fill_and_min_gap_holds():
    cands = [
        _cand("head_yaw", 0.45, 22.0),            # score 0.45/0.15 = 3.0 → picked first
        _cand("right_wrist_zone", None, 23.0),    # score 1.0, within 5s of 22.0 → skipped
    ]
    ks = select_keyframes(cands, 80.0, budget=8, min_gap=5.0)
    assert 22.0 in ks
    assert 23.0 not in ks
    assert len(ks) == 8
    assert all(b - a >= 5.0 for a, b in zip(ks, ks[1:]))
    assert ks == sorted(ks)


def test_budget_respected():
    cands = [_cand("head_yaw", 0.45, float(t)) for t in range(0, 100, 10)]
    ks = select_keyframes(cands, 100.0, budget=4, min_gap=5.0)
    assert len(ks) == 4


def test_short_video_returns_midpoint():
    assert select_keyframes([], 3.0, budget=8, min_gap=5.0) == [1.5]


def test_zero_budget_returns_empty():
    assert select_keyframes([], 60.0, budget=0, min_gap=5.0) == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_keyframes.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.keyframes'`

- [ ] **Step 3: Create `src/keyframes.py`**

```python
from .detect import THRESHOLDS


def _score(candidate: dict) -> float:
    """Comparable importance across signals: |peak| as a multiple of that
    signal's detection threshold. Zone transitions (no peak) score 1.0."""
    pv = candidate.get("peak_value")
    if pv is None:
        return 1.0
    thr = THRESHOLDS.get(candidate.get("signal"), {}).get("threshold")
    if not thr:
        return 1.0
    return abs(pv) / thr


def select_keyframes(
    candidates: list[dict],
    duration_s: float,
    budget: int = 8,
    min_gap: float = 5.0,
) -> list[float]:
    """
    Pick up to `budget` timestamps to send to the VLM: strongest detected-event
    peaks first, then a uniform grid to fill remaining slots, never placing two
    keyframes within `min_gap` seconds. Returns sorted times rounded to 0.1 s.
    """
    if budget <= 0 or duration_s <= 0:
        return []
    if duration_s <= min_gap:
        return [round(duration_s / 2, 1)]

    picked: list[float] = []

    def _ok(t: float) -> bool:
        return all(abs(t - p) >= min_gap for p in picked)

    for cand in sorted(candidates, key=_score, reverse=True):
        if len(picked) >= budget:
            break
        t = round(cand["peak_time"], 1)
        if 0.0 <= t <= duration_s and _ok(t):
            picked.append(t)

    for i in range(budget):
        if len(picked) >= budget:
            break
        t = round(duration_s * (i + 0.5) / budget, 1)
        if _ok(t):
            picked.append(t)

    return sorted(picked)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_keyframes.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/keyframes.py tests/test_keyframes.py
git commit -m "feat: keyframe selection (event peaks + uniform fill, min-gap)"
```

---

## Task 11: `costs.py` — token-usage → USD

**Files:**
- Create: `src/costs.py`
- Test: `tests/test_costs.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_costs.py`:

```python
from src.costs import call_cost, summarize


def test_call_cost_math_nano():
    c = call_cost("narration", "gpt-4.1-nano", {"prompt_tokens": 2_000_000, "completion_tokens": 1_000_000})
    assert c["usd"] == 0.6  # 2*0.10 + 1*0.40
    assert c["tokens_in"] == 2_000_000
    assert c["call"] == "narration"


def test_call_cost_accepts_object_usage():
    class U:
        prompt_tokens = 1000
        completion_tokens = 200
    c = call_cost("vlm", "gpt-4.1-nano", U())
    assert c["usd"] == round((1000 * 0.10 + 200 * 0.40) / 1_000_000, 6)


def test_call_cost_unknown_model_is_none_not_crash():
    c = call_cost("narration", "some-future-model", {"prompt_tokens": 10, "completion_tokens": 10})
    assert c["usd"] is None


def test_call_cost_none_usage():
    c = call_cost("vlm", "gpt-4.1-nano", None)
    assert c["tokens_in"] == 0 and c["usd"] == 0.0


def test_summarize_line():
    costs = [
        {"call": "narration", "model": "gpt-4.1-nano", "tokens_in": 2103, "tokens_out": 412, "usd": 0.00021},
        {"call": "vlm", "model": "gpt-4.1-nano", "tokens_in": 3720, "tokens_out": 305, "usd": 0.00038},
    ]
    line = summarize(costs)
    assert "narration" in line and "vlm" in line
    assert "$0.00059 total" in line


def test_summarize_empty():
    assert "no API calls" in summarize([])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_costs.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.costs'`

- [ ] **Step 3: Create `src/costs.py`**

```python
# USD per 1M tokens (input, output). Prices checked June 2026 — update when models change.
PRICES = {
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
}


def _get(usage, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get(key, 0) or 0)
    return int(getattr(usage, key, 0) or 0)


def call_cost(call: str, model: str, usage) -> dict:
    """One cost record per API call. usd is None for unknown models (never a crash)."""
    tokens_in = _get(usage, "prompt_tokens")
    tokens_out = _get(usage, "completion_tokens")
    price = PRICES.get(model)
    usd = None
    if price is not None:
        usd = round((tokens_in * price[0] + tokens_out * price[1]) / 1_000_000, 6)
    return {"call": call, "model": model, "tokens_in": tokens_in, "tokens_out": tokens_out, "usd": usd}


def summarize(costs: list[dict]) -> str:
    """One console line: per-call cost + total."""
    if not costs:
        return "Cost: no API calls"
    parts = []
    total = 0.0
    any_priced = False
    for c in costs:
        usd = c.get("usd")
        if usd is None:
            parts.append(f'{c["call"]} $? ({c["tokens_in"]:,} in / {c["tokens_out"]:,} out)')
        else:
            any_priced = True
            total += usd
            parts.append(f'{c["call"]} ${usd:.5f} ({c["tokens_in"]:,} in / {c["tokens_out"]:,} out)')
    tail = f" = ${total:.5f} total" if any_priced else ""
    return "Cost: " + " + ".join(parts) + tail
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_costs.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/costs.py tests/test_costs.py
git commit -m "feat: per-call cost accounting with dated price table"
```

---

## Task 12: `vlm_analyze.py` part 1 — response mapping + grounding (pure)

**Files:**
- Create: `src/vlm_analyze.py`
- Test: `tests/test_vlm_analyze.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_vlm_analyze.py`:

```python
from src.vlm_analyze import frames_to_events


def test_frames_to_events_maps_and_filters():
    parsed = {"frames": [
        {"t": 12.4, "expression": "smile", "gaze": "camera", "note": "warm smile — builds rapport"},
        {"t": 20.0, "expression": "neutral", "gaze": "down", "note": "looking down — loses audience"},
        {"t": 99.0, "expression": "frown", "gaze": "down", "note": "not a sent keyframe"},
        {"t": 30.0, "expression": "angry", "gaze": "sideways", "note": "off vocabulary"},
    ]}
    ev = frames_to_events(parsed, [12.4, 20.0, 30.0], 60.0)

    # smile at 12.4 → facialExpression; neutral filtered; 99.0 not sent; off-vocab dropped
    assert len(ev["facialExpression"]) == 1
    fe = ev["facialExpression"][0]
    assert fe["startSec"] == 11.4 and fe["endSec"] == 13.4
    assert fe["label"].startswith("warm smile")
    assert "expression=smile" in fe["evidence"]

    # gaze down at 20.0 → eyeMovements; camera gaze filtered
    assert len(ev["eyeMovements"]) == 1
    em = ev["eyeMovements"][0]
    assert em["startSec"] == 19.0 and em["endSec"] == 21.0
    assert "gaze=down" in em["evidence"]


def test_frames_to_events_clamps_spans_to_video():
    parsed = {"frames": [{"t": 0.5, "expression": "smile", "gaze": "camera", "note": "n"}]}
    ev = frames_to_events(parsed, [0.5], 30.0)
    assert ev["facialExpression"][0]["startSec"] == 0.0
    parsed = {"frames": [{"t": 29.8, "expression": "smile", "gaze": "camera", "note": "n"}]}
    ev = frames_to_events(parsed, [29.8], 30.0)
    assert ev["facialExpression"][0]["endSec"] == 30.0


def test_frames_to_events_garbage_safe():
    assert frames_to_events({}, [1.0], 10.0) == {"facialExpression": [], "eyeMovements": []}
    assert frames_to_events({"frames": "nope"}, [1.0], 10.0) == {"facialExpression": [], "eyeMovements": []}
    assert frames_to_events({"frames": [{"t": "x"}, 42]}, [1.0], 10.0) == {"facialExpression": [], "eyeMovements": []}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_vlm_analyze.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.vlm_analyze'`

- [ ] **Step 3: Create `src/vlm_analyze.py` with constants, prompt, and mapping**

```python
import base64
import json
import os
import sys
from pathlib import Path

import cv2
from openai import OpenAI

from .prompt import _to_mmss

EXPRESSIONS = {"neutral", "smile", "frown", "tense", "surprised", "other"}
GAZES = {"camera", "left", "right", "up", "down"}

VLM_SYSTEM_PROMPT = """\
You are a public-speaking coach examining still frames of a speaker, captured
at the timestamps given with each image.

For EACH frame report ONLY:
  "expression": one of "neutral", "smile", "frown", "tense", "surprised", "other"
  "gaze": where the speaker is looking — one of "camera", "left", "right", "up", "down"
  "note": ONE short sentence — the observation plus its public-speaking
          implication, about the face or gaze only.

Return ONLY this JSON object, one entry per frame, using the exact timestamps
you were given:
  {"frames": [{"t": <timestamp>, "expression": "...", "gaze": "...", "note": "..."}]}

Do NOT comment on movement, posture, hands, environment, clothing, identity,
or anything outside the face and gaze. If unsure, use "neutral" / "camera".
"""


def frames_to_events(parsed: dict, sent_times: list[float], duration_s: float) -> dict:
    """
    Map a VLM response to schema events, enforcing the sidecar grounding filter:
    only timestamps actually sent (after rounding to 0.1 s) and on-vocabulary
    values survive. neutral expression / camera gaze produce no events.
    """
    out = {"facialExpression": [], "eyeMovements": []}
    sent = {round(t, 1) for t in sent_times}
    entries = parsed.get("frames")
    if not isinstance(entries, list):
        return out
    for e in entries:
        if not isinstance(e, dict):
            continue
        try:
            t = round(float(e.get("t")), 1)
        except (TypeError, ValueError):
            continue
        if t not in sent:
            continue
        expression = e.get("expression")
        gaze = e.get("gaze")
        note = str(e.get("note") or "").strip()
        start = round(max(0.0, t - 1.0), 2)
        end = round(min(duration_s, t + 1.0), 2) if duration_s > 0 else round(t + 1.0, 2)
        evidence = f"keyframe at {_to_mmss(t)}: expression={expression}, gaze={gaze}"
        base = {
            "startTime": _to_mmss(start),
            "endTime": _to_mmss(end),
            "startSec": start,
            "endSec": end,
            "evidence": evidence,
        }
        if expression in EXPRESSIONS and expression != "neutral":
            out["facialExpression"].append({**base, "label": note or f"facial expression: {expression}"})
        if gaze in GAZES and gaze != "camera":
            out["eyeMovements"].append({**base, "label": note or f"gaze directed {gaze}, away from the camera"})
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_vlm_analyze.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/vlm_analyze.py tests/test_vlm_analyze.py
git commit -m "feat: VLM response mapping with vocabulary + timestamp grounding"
```

---

## Task 13: `vlm_analyze.py` part 2 — `grab_frames` + `analyze_keyframes`

**Files:**
- Modify: `src/vlm_analyze.py`
- Test: `tests/test_vlm_analyze.py` (append)

- [ ] **Step 1: Write the failing tests** — append to `tests/test_vlm_analyze.py`:

```python
import json

import cv2
import numpy as np

from src.vlm_analyze import analyze_keyframes, grab_frames


def _make_video(tmp_path, seconds=3, fps=10, size=(64, 48)):
    path = tmp_path / "tiny.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
    for i in range(seconds * fps):
        frame = np.full((size[1], size[0], 3), (i * 8) % 255, dtype=np.uint8)
        w.write(frame)
    w.release()
    return path


def test_grab_frames_from_synthetic_video(tmp_path):
    video = _make_video(tmp_path)
    frames = grab_frames(str(video), [0.5, 1.5, 99.0])
    assert {f["t"] for f in frames} <= {0.5, 1.5, 99.0}
    assert len(frames) >= 2                      # 99.0 is past the end and is skipped
    assert all(isinstance(f["b64"], str) and f["b64"] for f in frames)


class _FakeVLMUsage:
    prompt_tokens = 1234
    completion_tokens = 99


class _FakeVLMClient:
    def __init__(self, content):
        self._content = content
        self.calls = 0
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls += 1
        class R:
            pass
        r = R()
        r.choices = [type("C", (), {"message": type("M", (), {"content": self._content})()})()]
        r.usage = _FakeVLMUsage()
        return r


class _BoomClient:
    def __init__(self):
        self.calls = 0
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls += 1
        raise RuntimeError("boom")


def test_analyze_keyframes_maps_response(tmp_path):
    video = _make_video(tmp_path)
    content = json.dumps({"frames": [{"t": 0.5, "expression": "smile", "gaze": "down", "note": "n"}]})
    client = _FakeVLMClient(content)
    events, usage = analyze_keyframes(str(video), [0.5], 3.0, client=client)
    assert len(events["facialExpression"]) == 1
    assert len(events["eyeMovements"]) == 1
    assert usage.prompt_tokens == 1234
    assert client.calls == 1


def test_analyze_keyframes_degrades_gracefully_after_retry(tmp_path):
    video = _make_video(tmp_path)
    client = _BoomClient()
    events, usage = analyze_keyframes(str(video), [0.5], 3.0, client=client)
    assert events == {"facialExpression": [], "eyeMovements": []}
    assert usage is None
    assert client.calls == 2                     # exactly one retry


def test_analyze_keyframes_no_times_no_call():
    events, usage = analyze_keyframes("does-not-matter.mp4", [], 3.0, client=_BoomClient())
    assert events == {"facialExpression": [], "eyeMovements": []}
    assert usage is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_vlm_analyze.py::test_grab_frames_from_synthetic_video -v`
Expected: FAIL with `ImportError: cannot import name 'grab_frames'`

- [ ] **Step 3: Add `grab_frames` and `analyze_keyframes` to `src/vlm_analyze.py`**

```python
def grab_frames(video_path: str, times: list[float], max_side: int = 512, jpeg_quality: int = 80) -> list[dict]:
    """
    Seek to each timestamp and return [{"t": float, "b64": str}] of JPEG frames,
    downscaled so the long side is <= max_side. Unreadable timestamps are skipped.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    out = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ret, frame = cap.read()
            if not ret:
                continue
            h, w = frame.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            if not ok:
                continue
            out.append({"t": round(t, 1), "b64": base64.b64encode(buf.tobytes()).decode("ascii")})
    finally:
        cap.release()
    return out


def analyze_keyframes(
    video_path: str,
    times: list[float],
    duration_s: float,
    model: str | None = None,
    client=None,
    debug_dir: str | None = None,
):
    """
    The vision sidecar. Returns ({"facialExpression": [...], "eyeMovements": [...]}, usage).
    Never raises on API/JSON failure: retries once, then degrades to empty
    categories with a stderr warning (the movement report must still ship).
    """
    empty = {"facialExpression": [], "eyeMovements": []}
    if not times:
        return empty, None

    grabbed = grab_frames(video_path, times)
    if not grabbed:
        return empty, None

    model = model or os.getenv("VLM_MODEL", "gpt-4.1-nano")
    client = client or OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    content = []
    for g in grabbed:
        content.append({"type": "text", "text": f'Frame at t={g["t"]}s'})
        content.append({
            "type": "image_url",
            "image_url": {"url": f'data:image/jpeg;base64,{g["b64"]}', "detail": "low"},
        })
    sent_times = [g["t"] for g in grabbed]

    if debug_dir:
        dbg = Path(debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        (dbg / "debug_vlm_prompt.txt").write_text(
            "=== VLM SYSTEM PROMPT ===\n" + VLM_SYSTEM_PROMPT
            + f"\n=== KEYFRAMES SENT ===\n{sent_times}\n=== MODEL ===\n{model}\n",
            encoding="utf-8",
        )

    last_err = None
    for _attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": VLM_SYSTEM_PROMPT},
                    {"role": "user", "content": content},
                ],
            )
            raw = response.choices[0].message.content
            if debug_dir:
                (Path(debug_dir) / "debug_vlm_response.txt").write_text(raw, encoding="utf-8")
            parsed = json.loads(raw)
            return frames_to_events(parsed, sent_times, duration_s), getattr(response, "usage", None)
        except Exception as exc:  # noqa: BLE001 — sidecar must never kill the run
            last_err = exc

    print(f"WARNING: VLM sidecar failed twice ({last_err}); face/gaze categories will be empty",
          file=sys.stderr)
    return empty, None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_vlm_analyze.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/vlm_analyze.py tests/test_vlm_analyze.py
git commit -m "feat: keyframe grabbing + vision call with retry-once and graceful degrade"
```

---

## Task 14: `pipeline.py` — orchestration + merge

**Files:**
- Create: `src/pipeline.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: Write the failing test** — create `tests/test_pipeline.py`:

```python
import json

import cv2
import numpy as np

from src.pipeline import run_pipeline
from src.prompt import SCHEMA_KEYS


def _make_video(tmp_path, seconds=3, fps=10, size=(64, 48)):
    path = tmp_path / "tiny.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
    for i in range(seconds * fps):
        frame = np.full((size[1], size[0], 3), (i * 8) % 255, dtype=np.uint8)
        w.write(frame)
    w.release()
    return path


def _frame(t, wrist_y):
    lm = {
        "nose": (0.0, -0.4, 0, 1), "left_eye": (-0.1, -0.5, 0, 1), "right_eye": (0.1, -0.5, 0, 1),
        "left_ear": (-0.2, -0.45, 0, 1), "right_ear": (0.2, -0.45, 0, 1),
        "mouth_left": (-0.1, 0.0, 0, 1), "mouth_right": (0.1, 0.0, 0, 1),
        "left_shoulder": (-0.5, 0.0, 0, 1), "right_shoulder": (0.5, 0.0, 0, 1),
        "left_elbow": (-0.6, 0.5, 0, 1), "right_elbow": (0.6, 0.5, 0, 1),
        "left_wrist": (-0.7, wrist_y, 0, 1), "right_wrist": (0.7, wrist_y, 0, 1),
    }
    return {"t": t, "landmarks": lm, "global": None}


class _FakeUsage:
    prompt_tokens = 1000
    completion_tokens = 200


class _FakeClient:
    def __init__(self, content):
        self._content = content
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        class R:
            pass
        r = R()
        r.choices = [type("C", (), {"message": type("M", (), {"content": self._content})()})()]
        r.usage = _FakeUsage()
        return r


def test_run_pipeline_merges_both_halves(tmp_path):
    video = _make_video(tmp_path)
    # frames injected to skip MediaPipe; duration = 0.4s → one keyframe at 0.2
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3), _frame(0.4, -0.3)]

    from src.detect import detect_candidates
    from src.features import compute_signals
    cands = detect_candidates(compute_signals(frames))
    hand = [c for c in cands if c["signal"] == "right_wrist_zone"][0]

    llm_json = json.dumps({
        "postureAndBodyChanges": [], "facialExpression": [],
        "handGestures": [{
            "startSec": hand["start"], "endSec": hand["end"],
            "label": "raises hands above shoulders to emphasise a point",
            "evidence": f"{hand['signal']} {hand['direction']}",
        }],
        "headDirectionAndMovements": [], "eyeMovements": [],
        "audioEvents": [], "otherEventsInVideo": [], "transcription": "",
    })
    vlm_json = json.dumps({"frames": [{"t": 0.2, "expression": "smile", "gaze": "down", "note": "warm smile"}]})

    report, costs = run_pipeline(
        str(video), frames=frames,
        llm_client=_FakeClient(llm_json), vlm_client=_FakeClient(vlm_json),
    )

    for key in SCHEMA_KEYS:
        assert key in report
    assert len(report["handGestures"]) == 1                 # narration half survived grounding
    assert len(report["facialExpression"]) == 1             # VLM half merged in
    assert len(report["eyeMovements"]) == 1
    assert report["audioEvents"] == [] and report["transcription"] == ""

    assert [c["call"] for c in costs] == ["narration", "vlm"]
    assert costs[0]["usd"] == round((1000 * 0.10 + 200 * 0.40) / 1_000_000, 6)


def test_run_pipeline_no_vlm_skips_sidecar(tmp_path):
    video = _make_video(tmp_path)
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3), _frame(0.4, -0.3)]
    llm_json = json.dumps({k: ([] if k != "transcription" else "") for k in SCHEMA_KEYS})

    report, costs = run_pipeline(str(video), frames=frames, vlm=False, llm_client=_FakeClient(llm_json))

    assert report["facialExpression"] == [] and report["eyeMovements"] == []
    assert [c["call"] for c in costs] == ["narration"]      # one call only
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.pipeline'`

- [ ] **Step 3: Create `src/pipeline.py`**

```python
import os
from pathlib import Path

from .costs import call_cost
from .detect import detect_candidates
from .extract_landmarks import extract_landmarks, save_landmarks
from .features import compute_signals
from .keyframes import select_keyframes
from .llm_analyze import analyze_movement, video_duration
from .vlm_analyze import analyze_keyframes


def run_pipeline(
    video_path: str,
    fps: float = 5.0,
    keyframe_budget: int = 8,
    vlm: bool = True,
    llm_model: str | None = None,
    vlm_model: str | None = None,
    outdir: str | None = None,
    debug_dir: str | None = None,
    llm_client=None,
    vlm_client=None,
    frames: list[dict] | None = None,
) -> tuple[dict, list[dict]]:
    """
    Full hybrid analysis: extraction → detection → narration call + vision
    sidecar → merged 8-key report. Returns (report, costs).
    `frames` may be supplied to skip re-extraction (tests / eval reuse).
    """
    if frames is None:
        frames = extract_landmarks(str(Path(video_path)), target_fps=fps)
    if outdir:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        save_landmarks(frames, str(out / "landmarks.json"))

    duration_s = video_duration(frames)
    candidates = detect_candidates(compute_signals(frames))

    costs: list[dict] = []

    report, usage = analyze_movement(
        frames, candidates, model=llm_model, client=llm_client, debug_dir=debug_dir,
    )
    costs.append(call_cost("narration", llm_model or os.getenv("LLM_MODEL", "gpt-4.1-nano"), usage))

    if vlm and keyframe_budget > 0:
        times = select_keyframes(candidates, duration_s, budget=keyframe_budget)
        face, vlm_usage = analyze_keyframes(
            video_path, times, duration_s, model=vlm_model, client=vlm_client, debug_dir=debug_dir,
        )
        report["facialExpression"] = face["facialExpression"]
        report["eyeMovements"] = face["eyeMovements"]
        costs.append(call_cost("vlm", vlm_model or os.getenv("VLM_MODEL", "gpt-4.1-nano"), vlm_usage))

    return report, costs
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline.py tests/test_pipeline.py
git commit -m "feat: pipeline orchestration with merge firewall and cost tally"
```

---

## Task 15: Rework `main.py` CLI

**Files:**
- Modify: `src/main.py`
- Test: `tests/test_main.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_main.py`:

```python
from src.main import build_parser


def test_parser_defaults():
    args = build_parser().parse_args(["video.mp4"])
    assert args.fps == 5.0
    assert args.keyframes == 8
    assert args.no_vlm is False
    assert args.vlm_model is None
    assert args.outdir == "outputs"


def test_parser_no_vlm_flag():
    args = build_parser().parse_args(["video.mp4", "--no-vlm", "--keyframes", "4"])
    assert args.no_vlm is True
    assert args.keyframes == 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_main.py -v`
Expected: FAIL with `ImportError: cannot import name 'build_parser'`

- [ ] **Step 3: Replace `src/main.py`**

```python
"""
CLI runner: hybrid MediaPipe + LLM/VLM analysis pipeline.

Usage:
    python -m src.main <video_path> [--fps 5.0] [--keyframes 8] [--no-vlm]
                       [--vlm-model gpt-4.1-mini] [--outdir outputs]
                       [--skip-llm] [--debug]

Outputs:
    outputs/landmarks.json   — normalized landmark timeline
    outputs/analysis.json    — coaching report (vision_analysis_output schema)
    outputs/costs.json       — per-call API cost breakdown
"""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="pitchme — hybrid MediaPipe + LLM/VLM analysis pipeline")
    parser.add_argument("video", help="Path to input video (MP4)")
    parser.add_argument("--fps", type=float, default=5.0, help="Landmark sampling rate (default: 5.0)")
    parser.add_argument("--keyframes", type=int, default=8, help="VLM keyframe budget (default: 8)")
    parser.add_argument("--no-vlm", action="store_true", help="Skip the vision sidecar (face/gaze empty, zero vision cost)")
    parser.add_argument("--vlm-model", default=None, help="Vision model override (default: $VLM_MODEL or gpt-4.1-nano)")
    parser.add_argument("--outdir", default="outputs", help="Directory for output files (default: outputs)")
    parser.add_argument("--skip-llm", action="store_true", help="Extract landmarks only, no API calls")
    parser.add_argument("--debug", action="store_true", help="Save prompts + raw responses into <outdir>")
    return parser


def main() -> None:
    # Make stdout/stderr UTF-8 so arrow/Unicode chars don't crash Windows cp1252
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    load_dotenv()
    args = build_parser().parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"ERROR: video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    if args.skip_llm:
        from .extract_landmarks import extract_landmarks, save_landmarks
        print(f"[1/1] Extracting landmarks @ {args.fps} fps from: {video_path.name}", file=sys.stderr)
        frames = extract_landmarks(str(video_path), target_fps=args.fps)
        save_landmarks(frames, str(outdir / "landmarks.json"))
        valid = sum(1 for f in frames if f["landmarks"] is not None)
        print(f"      {len(frames)} frames, {valid} with valid pose. --skip-llm set, stopping here.",
              file=sys.stderr)
        return

    from .costs import summarize
    from .pipeline import run_pipeline

    debug_dir = str(outdir) if args.debug else None
    print(f"[1/2] Extracting + detecting; [2/2] narration + VLM sidecar …", file=sys.stderr)
    try:
        report, costs = run_pipeline(
            str(video_path),
            fps=args.fps,
            keyframe_budget=args.keyframes,
            vlm=not args.no_vlm,
            vlm_model=args.vlm_model,
            outdir=str(outdir),
            debug_dir=debug_dir,
        )
    except Exception as exc:
        print(f"ERROR during analysis: {exc}", file=sys.stderr)
        sys.exit(1)

    (outdir / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (outdir / "costs.json").write_text(json.dumps(costs, indent=2), encoding="utf-8")
    print(f"      Saved → {outdir / 'analysis.json'}", file=sys.stderr)

    total_events = sum(len(v) for v in report.values() if isinstance(v, list))
    print(f"\n=== Analysis complete: {total_events} events ===")
    for key, events in report.items():
        if isinstance(events, list) and events:
            print(f"\n{key}:")
            for ev in events:
                print(f"  [{ev.get('startTime', '?')} → {ev.get('endTime', '?')}] {ev.get('label', '')}")
    print("\n" + summarize(costs))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_main.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/main.py tests/test_main.py
git commit -m "feat: hybrid CLI (--keyframes/--no-vlm/--vlm-model), costs.json output"
```

---

## Task 16: `eval.py` — scoring + CLI with cost line

**Files:**
- Create: `src/eval.py`
- Test: `tests/test_eval.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_eval.py`:

```python
from src.eval import score


def _empty_analysis(**overrides):
    base = {
        "postureAndBodyChanges": [], "facialExpression": [], "handGestures": [],
        "headDirectionAndMovements": [], "eyeMovements": [], "audioEvents": [],
        "otherEventsInVideo": [], "transcription": "",
    }
    base.update(overrides)
    return base


def test_score_perfect_match():
    analysis = _empty_analysis(
        handGestures=[{"startSec": 6.5, "endSec": 9.0, "label": "x", "evidence": "y"}],
    )
    gt = {"events": [{"category": "handGestures", "startSec": 6.5, "endSec": 9.0, "description": "raises hand"}]}
    s = score(analysis, gt)
    assert s["overall"]["recall"] == 1.0
    assert s["overall"]["precision"] == 1.0
    assert s["overall"]["mean_iou"] > 0.99


def test_score_spurious_lowers_precision():
    analysis = _empty_analysis(
        handGestures=[
            {"startSec": 6.5, "endSec": 9.0},
            {"startSec": 30.0, "endSec": 31.0},  # spurious — no GT match
        ],
    )
    gt = {"events": [{"category": "handGestures", "startSec": 6.5, "endSec": 9.0, "description": "raises hand"}]}
    s = score(analysis, gt)
    assert s["overall"]["recall"] == 1.0
    assert s["overall"]["precision"] == 0.5


def test_eye_movements_are_scored():
    analysis = _empty_analysis(
        eyeMovements=[{"startSec": 11.0, "endSec": 13.0, "label": "looks down"}],
    )
    gt = {"events": [{"category": "eyeMovements", "startSec": 11.5, "endSec": 13.5, "description": "looks down"}]}
    s = score(analysis, gt)
    assert s["by_category"]["eyeMovements"]["recall"] == 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_eval.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.eval'`

- [ ] **Step 3: Create `src/eval.py`**

```python
import json
from pathlib import Path

_SCORED_CATEGORIES = [
    "postureAndBodyChanges", "facialExpression", "handGestures",
    "headDirectionAndMovements", "eyeMovements",
]


def _iou(a_start, a_end, b_start, b_end) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def _predicted_events(analysis: dict) -> list[dict]:
    out = []
    for cat in _SCORED_CATEGORIES:
        events = analysis.get(cat)
        if not isinstance(events, list):
            continue
        for ev in events:
            if ev.get("startSec") is None or ev.get("endSec") is None:
                continue
            out.append({"category": cat, "start": float(ev["startSec"]), "end": float(ev["endSec"])})
    return out


def score(analysis: dict, ground_truth: dict, iou_threshold: float = 0.3) -> dict:
    """
    Greedy match predicted events to ground-truth events by category + best IoU.
    Returns {"overall": {...}, "by_category": {cat: {...}}}.
    """
    preds = _predicted_events(analysis)
    gts = [{"category": g["category"], "start": float(g["startSec"]), "end": float(g["endSec"])}
           for g in ground_truth["events"]]

    matched_pred = set()
    matched_gt = set()
    iou_sum = 0.0
    for gi, g in enumerate(gts):
        best_pi, best_iou = None, iou_threshold
        for pi, p in enumerate(preds):
            if pi in matched_pred or p["category"] != g["category"]:
                continue
            iou = _iou(p["start"], p["end"], g["start"], g["end"])
            if iou >= best_iou:
                best_pi, best_iou = pi, iou
        if best_pi is not None:
            matched_pred.add(best_pi)
            matched_gt.add(gi)
            iou_sum += best_iou

    def _metrics(n_match, n_pred, n_gt, iou_total):
        return {
            "recall": round(n_match / n_gt, 3) if n_gt else 0.0,
            "precision": round(n_match / n_pred, 3) if n_pred else 0.0,
            "mean_iou": round(iou_total / n_match, 3) if n_match else 0.0,
            "n_pred": n_pred,
            "n_gt": n_gt,
        }

    by_category = {}
    for cat in _SCORED_CATEGORIES:
        c_pred = [p for p in preds if p["category"] == cat]
        c_gt = [g for g in gts if g["category"] == cat]
        c_match = sum(
            1 for gi, g in enumerate(gts)
            if gi in matched_gt and g["category"] == cat
        )
        c_iou = 0.0  # per-category IoU omitted; overall mean_iou is the headline
        by_category[cat] = _metrics(c_match, len(c_pred), len(c_gt), c_iou)

    return {
        "overall": _metrics(len(matched_gt), len(preds), len(gts), iou_sum),
        "by_category": by_category,
    }


def main() -> None:
    import argparse
    from dotenv import load_dotenv

    from .costs import summarize
    from .pipeline import run_pipeline

    load_dotenv()
    parser = argparse.ArgumentParser(description="pitchme — ground-truth scoring + cost")
    parser.add_argument("video", help="Path to input video (MP4)")
    parser.add_argument("ground_truth", help="Path to ground_truth_<video>.json")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--keyframes", type=int, default=8)
    parser.add_argument("--no-vlm", action="store_true")
    args = parser.parse_args()

    gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
    report, costs = run_pipeline(
        args.video, fps=args.fps, keyframe_budget=args.keyframes, vlm=not args.no_vlm,
    )
    print(json.dumps(score(report, gt), indent=2))
    print(summarize(costs))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_eval.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/eval.py tests/test_eval.py
git commit -m "feat: ground-truth scoring (recall/precision/IoU) + eval CLI with cost line"
```

---

## Task 17: Ground-truth annotation fixture

**Files:**
- Create: `tests/fixtures/ground_truth_template.json`

- [ ] **Step 1: Create the annotation template**

```json
{
  "_howto": "Watch the video with a scrubber. For each clearly observable moment, add an event with its real start/end in seconds, the matching schema category, and a short description. Categories: postureAndBodyChanges, facialExpression, handGestures, headDirectionAndMovements, eyeMovements. Save a copy as ground_truth_<videoname>.json next to this file.",
  "video": "WIN_20260512_14_55_26_Pro.mp4",
  "events": [
    {"category": "handGestures", "startSec": 6.5, "endSec": 9.0, "description": "raises right hand to emphasize a point"},
    {"category": "headDirectionAndMovements", "startSec": 12.0, "endSec": 13.5, "description": "turns head to the left"},
    {"category": "facialExpression", "startSec": 20.0, "endSec": 22.0, "description": "smiles while making a point"},
    {"category": "eyeMovements", "startSec": 31.0, "endSec": 33.0, "description": "looks down, away from camera"}
  ]
}
```

- [ ] **Step 2: Commit**

```bash
git add tests/fixtures/ground_truth_template.json
git commit -m "docs: ground-truth annotation template incl. facial/gaze rows"
```

---

## Task 18: End-to-end integration test + smoke instructions

**Files:**
- Create: `tests/test_pipeline_integration.py`

- [ ] **Step 1: Write the test** — create `tests/test_pipeline_integration.py`:

```python
import json

from src.detect import detect_candidates
from src.features import compute_signals
from src.llm_analyze import analyze_movement
from src.prompt import SCHEMA_KEYS


def _frame(t, wrist_y):
    lm = {
        "nose": (0.0, -0.4, 0, 1), "left_eye": (-0.1, -0.5, 0, 1), "right_eye": (0.1, -0.5, 0, 1),
        "left_ear": (-0.2, -0.45, 0, 1), "right_ear": (0.2, -0.45, 0, 1),
        "mouth_left": (-0.1, 0.0, 0, 1), "mouth_right": (0.1, 0.0, 0, 1),
        "left_shoulder": (-0.5, 0.0, 0, 1), "right_shoulder": (0.5, 0.0, 0, 1),
        "left_elbow": (-0.6, 0.5, 0, 1), "right_elbow": (0.6, 0.5, 0, 1),
        "left_wrist": (-0.7, wrist_y, 0, 1), "right_wrist": (0.7, wrist_y, 0, 1),
    }
    return {"t": t, "landmarks": lm, "global": None}


class _Client:
    def __init__(self, content):
        self._c = content
        self.chat = self
        self.completions = self

    def create(self, **kw):
        class R:
            pass
        r = R()
        r.choices = [type("C", (), {"message": type("M", (), {"content": self._c})()})()]
        r.usage = type("U", (), {"prompt_tokens": 10, "completion_tokens": 10})()
        return r


def test_candidates_drive_a_grounded_report():
    # Real wrist raise → real candidates → fake LLM narrates exactly those →
    # report is well-formed and grounded.
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3), _frame(0.4, -0.3)]
    cands = detect_candidates(compute_signals(frames))
    assert cands, "expected at least one detected candidate (wrist zone change)"

    hand = [c for c in cands if c["category"] == "handGestures"][0]
    llm_json = json.dumps({
        "postureAndBodyChanges": [], "facialExpression": [],
        "handGestures": [{
            "startSec": hand["start"], "endSec": hand["end"],
            "label": "raises hands above shoulders to emphasise a point",
            "evidence": f"{hand['signal']} {hand['direction']}",
        }],
        "headDirectionAndMovements": [], "eyeMovements": [],
        "audioEvents": [], "otherEventsInVideo": [], "transcription": "",
    })
    report, usage = analyze_movement(frames, cands, client=_Client(llm_json))

    for key in SCHEMA_KEYS:
        assert key in report
    ev = report["handGestures"][0]
    assert ev["startTime"] and ev["evidence"] and "startSec" in ev
    assert report["audioEvents"] == [] and report["eyeMovements"] == []
    assert usage is not None
```

- [ ] **Step 2: Run the full suite**

Run: `pytest tests/ -v --tb=short`
Expected: PASS — all unit + integration tests, no network required.

- [ ] **Step 3: Manual smoke test (real APIs, real video)** — run if `OPENAI_API_KEY` is set in `.env`:

```powershell
.venv\Scripts\Activate.ps1
python -m src.main "WIN_20260512_14_55_26_Pro.mp4" --debug
# Inspect outputs/analysis.json — movement events should be specific and time-tight with
# "evidence"; facialExpression/eyeMovements should reflect the keyframes; check the
# cost line and outputs/costs.json.
# Then annotate the video (copy tests/fixtures/ground_truth_template.json) and run:
python -m src.eval "WIN_20260512_14_55_26_Pro.mp4" tests/fixtures/ground_truth_WIN_20260512_14_55_26_Pro.json
```

- [ ] **Step 4: Commit**

```bash
git add tests/test_pipeline_integration.py
git commit -m "test: end-to-end grounded-report integration test"
```

---

## Self-Review (completed by plan author)

**Spec coverage:**
- §2 decisions (trim list, scoring+cost, 8 keyframes/5s gap, nano default, face+gaze only, parallel sidecar) → Tasks 4/7/8 (trims), 16 (scoring), 10 (keyframes), 9/13 (nano defaults via env), 12 (vocab scope), 14 (parallel merge). ✓
- §3 architecture + degrade principle → Task 14 orchestration; Task 13 retry-once + degrade. ✓
- §4 module table → every row maps to a task (extract=1, features=2–3, detect=4–6, encoders=7, prompt=8, llm_analyze=9, keyframes=10, costs=11, vlm_analyze=12–13, pipeline=14, main=15, eval=16, fixtures=17, integration=18). ✓
- §5 selection algorithm (score, greedy, fill, edges) → Task 10 code + tests mirror each rule. ✓
- §6 vision call (512px JPEG, detail:low, vocab prompt, 0.1s rounding, ±1s clamped spans, parse-time grounding) → Tasks 12–13. ✓
- §7 firewall (movement candidate match; face handled in vlm_analyze; always-empty keys) → Task 9 `_postprocess` + Task 12 `frames_to_events` + Task 14 merge. ✓
- §8 costs (dated PRICES, usage→usd, costs.json + console line, not in analysis.json) → Tasks 11, 14, 15. ✓
- §9 eval (eyeMovements scored, CLI prints score+cost) → Task 16; template → Task 17. ✓
- §10 error handling table → Task 13 (retry/degrade/skip-frame), Task 14 (`--no-vlm`/budget 0), Task 15 (narration hard error via sys.exit). ✓
- §11 testing matrix → unit Tasks 1–13, 16; integration Tasks 14, 18; smoke Task 18. ✓
- §12 constraints: 8 keys preserved (Tasks 8, 9, 14); `pathlib`/`str(Path)` (Tasks 13, 14, 15); env-config models (Tasks 9, 13). ✓

**Placeholder scan:** No TBD/TODO/"handle edge cases"/"similar to Task N" — every code step has complete code. ✓

**Type consistency:** candidate dict keys (`category, signal, start, end, peak_value, peak_time, direction`) produced in Task 6, consumed in Tasks 7 (encode), 9 (`_postprocess`), 10 (`_score`/`peak_time`). Frame shape (`t, landmarks, global`) consistent across Tasks 1, 3, 9, 14, 18. `analyze_movement(frames, candidates, model, temperature, client, debug_dir) -> (report, usage)` defined in Task 9, called in Tasks 14, 18 with matching args. `analyze_keyframes(video_path, times, duration_s, model, client, debug_dir) -> (events, usage)` defined in Task 13, called in Task 14. `select_keyframes(candidates, duration_s, budget, min_gap)` defined in Task 10, called in Task 14 with `budget=keyframe_budget`. `call_cost(call, model, usage)` defined in Task 11, called in Task 14. `run_pipeline(...) -> (report, costs)` defined in Task 14, called in Tasks 15, 16. Fixed base-plan latent bugs: prompt test now matches the literal "EXACTLY ONE event" wording; `_COMMON_RULES` uses single braces since it is never `.format()`-ed. ✓

---

## Execution Handoff

Plan complete. Execute task-by-task with superpowers:subagent-driven-development (recommended) or superpowers:executing-plans.
