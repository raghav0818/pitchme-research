# MediaPipe Pipeline Detail & Grounding — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the "raw coordinates → LLM guesses" pipeline with "code detects motion events → LLM narrates them," at finer time resolution, with cited evidence and a ground-truth A/B scoring harness.

**Architecture:** `extract_landmarks` emits normalized + coarse-global per-frame data → `features.py` computes per-frame signals → `detect.py` finds candidate events via thresholds+hysteresis → a swappable `Encoder` turns frames/candidates into prompt text → `llm_analyze` has the LLM narrate each candidate into the fixed JSON schema (additive `startSec`/`endSec`/`evidence` fields), dropping any event that doesn't map to a detected candidate → `eval.py` scores output against a manually annotated ground-truth file and compares the two encoders.

**Tech Stack:** Python 3.11, MediaPipe Tasks, OpenCV, OpenAI SDK (`gpt-4.1-nano`), pytest. All work is under `Third Trial/`; run commands from that directory with the venv active.

**Spec:** `docs/superpowers/specs/2026-06-04-mediapipe-pipeline-grounding-design.md`

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `src/extract_landmarks.py` | modify | Add `compute_global()`; emit `"global"` per frame; default fps 5. |
| `src/features.py` | create | Pure geometry/motion helpers + `compute_signals()`. |
| `src/detect.py` | create | `THRESHOLDS` table, `detect_events()`, `detect_transitions()`, `detect_candidates()`. |
| `src/encoders.py` | create | `fixed_windows()`, `RawEncoder`, `FeatureEncoder`. |
| `src/prompt.py` | modify | `build_system_prompt(duration, input_format_doc, mode)`; narration rules; `{body}` template. |
| `src/llm_analyze.py` | modify | `analyze(..., encoder, client)`; `_postprocess()` grounding + MM:SS fill. |
| `src/main.py` | modify | `build_parser()` with `--encoder/--window/--fps`. |
| `src/eval.py` | create | `score()`, `format_comparison()`, `run_pipeline()`, `compare()`, CLI. |
| `tests/test_features.py` | create | Unit tests for `features.py`. |
| `tests/test_detect.py` | create | Unit tests for `detect.py`. |
| `tests/test_encoders.py` | create | Unit tests for `encoders.py`. |
| `tests/test_prompt.py` | create | Substring tests for the prompt builder. |
| `tests/test_llm_analyze.py` | create | Mocked-LLM tests incl. grounding invariant. |
| `tests/test_eval.py` | create | Scoring + comparison-formatter tests. |
| `tests/test_main.py` | create | Argparse defaults. |
| `tests/fixtures/ground_truth_template.json` | create | Annotation skeleton + how-to. |

**Build order rationale:** pure math first (Tasks 1–3), detection (Task 4–6), encoding (Task 7–8), prompt+LLM (Task 9–10), CLI (Task 11), scoring (Task 12–13), fixtures + end-to-end (Task 14–15). Each task is independently testable and committed.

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

- [ ] **Step 3: Add `compute_global` and wire it into the frame loop** — in `src/extract_landmarks.py`, add this function after `normalize_frame`:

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
Expected: PASS (all, including the 5 existing tests — `normalize_frame` is untouched)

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
    """Distance between mouth corners."""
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
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]  # both wrists rise chest→above_shoulder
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

## Task 4: `detect_events` core + `THRESHOLDS`

**Files:**
- Create: `src/detect.py`
- Test: `tests/test_detect.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_detect.py`:

```python
from src.detect import detect_events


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_detect.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.detect'`

- [ ] **Step 3: Create `src/detect.py` with the threshold table and core detector**

```python
import statistics

# Detection thresholds. One row per signal. Tunable against ground truth (eval.py --tune).
#   threshold        : how far from baseline counts as "notable"
#   min_duration     : seconds the deviation must persist
#   baseline_window  : samples for the rolling-median baseline (0 = absolute, baseline 0)
#   category         : which output-schema key this signal maps to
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
    "mouth_width":       {"threshold": 0.05, "min_duration": 0.4, "baseline_window": 9, "category": "facialExpression"},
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
git commit -m "feat: add threshold/hysteresis event detector and THRESHOLDS table"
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

## Task 7: `encoders.py` — interface + `FeatureEncoder`

**Files:**
- Create: `src/encoders.py`
- Test: `tests/test_encoders.py`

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
    body = enc.encode(frames=[], windows=[], candidates=candidates)
    parsed = json.loads(body)
    assert len(parsed) == 1
    assert parsed[0]["category"] == "headDirectionAndMovements"
    assert parsed[0]["startSec"] == 0.4
    assert parsed[0]["endSec"] == 0.8
    assert "FORMAT" in enc.input_format_doc().upper()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_encoders.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.encoders'`

- [ ] **Step 3: Create `src/encoders.py` with `FeatureEncoder`**

```python
import json


class FeatureEncoder:
    """Approach A: encode code-detected candidate events for the LLM to narrate."""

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

    def encode(self, frames, windows, candidates) -> str:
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

## Task 8: `RawEncoder` (baseline B) + `fixed_windows`

**Files:**
- Modify: `src/encoders.py`
- Test: `tests/test_encoders.py` (append)

- [ ] **Step 1: Write the failing tests** — append to `tests/test_encoders.py`:

```python
from src.encoders import RawEncoder, fixed_windows


def test_fixed_windows_covers_duration():
    assert fixed_windows(12.0, window_s=5.0) == [(0.0, 5.0), (5.0, 10.0), (10.0, 12.0)]
    assert fixed_windows(0.0) == []


def test_raw_encoder_emits_one_line_per_frame():
    enc = RawEncoder()
    assert enc.name == "raw"
    frames = [
        {"t": 0.0, "landmarks": {"nose": [0.0, -0.4, 0.0, 1.0]}, "global": None},
        {"t": 0.2, "landmarks": None, "global": None},
    ]
    body = enc.encode(frames=frames, windows=[], candidates=[])
    parsed = json.loads(body)
    assert len(parsed) == 2
    assert parsed[0]["t"] == 0.0
    assert parsed[1]["landmarks"] is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_encoders.py::test_fixed_windows_covers_duration -v`
Expected: FAIL with `ImportError: cannot import name 'RawEncoder'`

- [ ] **Step 3: Add `fixed_windows` and `RawEncoder` to `src/encoders.py`**

```python
def fixed_windows(duration_s: float, window_s: float = 5.0) -> list[tuple[float, float]]:
    """Fixed-size windows covering [0, duration_s]. Final window may be shorter."""
    if duration_s <= 0:
        return []
    windows = []
    start = 0.0
    while start < duration_s - 1e-6:
        end = round(min(start + window_s, duration_s), 2)
        windows.append((round(start, 2), end))
        start = end
    return windows


class RawEncoder:
    """Approach B (baseline): the raw normalized coordinate timeline, one frame per line."""

    name = "raw"

    def input_format_doc(self) -> str:
        return (
            "INPUT FORMAT\n"
            "A JSON array, ONE FRAME PER LINE:\n"
            '  {"t": <seconds>, "landmarks": {<name>: [x, y, z, visibility]} | null}\n'
            "Coordinates are body-relative: origin = shoulder midpoint, unit = shoulder width,\n"
            "+x = speaker's right, +y = down, +z = away from camera. null = speaker not detected."
        )

    def encode(self, frames, windows, candidates) -> str:
        lines = [
            json.dumps({"t": f["t"], "landmarks": f.get("landmarks")}, separators=(",", ":"))
            for f in frames
        ]
        return "[\n" + ",\n".join(lines) + "\n]"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_encoders.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/encoders.py tests/test_encoders.py
git commit -m "feat: add RawEncoder baseline and fixed_windows helper"
```

---

## Task 9: Rework `prompt.py` for narration

**Files:**
- Modify: `src/prompt.py`
- Test: `tests/test_prompt.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_prompt.py`:

```python
from src.prompt import build_system_prompt, SCHEMA_KEYS


def test_features_prompt_demands_one_event_per_candidate():
    p = build_system_prompt(60.0, "INPUT FORMAT\n(events here)", mode="features")
    assert "exactly one event" in p.lower()
    assert "evidence" in p.lower()
    assert "INPUT FORMAT" in p
    for key in SCHEMA_KEYS:
        assert key in p


def test_raw_prompt_mentions_fixed_windows():
    p = build_system_prompt(60.0, "INPUT FORMAT\n(frames here)", mode="raw")
    assert "window" in p.lower()
    assert "evidence" in p.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_prompt.py -v`
Expected: FAIL — `build_system_prompt` currently takes only `duration_s` (TypeError on `mode=`)

- [ ] **Step 3: Replace the body of `src/prompt.py`**

Keep `SCHEMA_KEYS` and `_to_mmss` exactly as they are. Replace `_PROMPT_STATIC`, `USER_PROMPT_TEMPLATE`, `_compute_segments`, and `build_system_prompt` with:

```python
USER_PROMPT_TEMPLATE = (
    "Here is the input. Produce only the JSON object described in the system prompt.\n\n{body}"
)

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
  {{"startTime": "MM:SS", "endTime": "MM:SS",
    "startSec": <float>, "endSec": <float>,
    "label": "<observation + implication>", "evidence": "<cited numbers>"}}

  "audioEvents": []          (you have no audio)
  "transcription": ""        (you have no audio)
  "eyeMovements": []         (you have no iris data)
Do not omit any of the 8 keys: postureAndBodyChanges, facialExpression,
handGestures, headDirectionAndMovements, eyeMovements, audioEvents,
otherEventsInVideo, transcription.
"""

_FEATURES_TASK = """\
You are an expert public-speaking coach. You are given a list of body-language
events that have ALREADY been DETECTED from a speaker's body-landmark motion.
The video runs from t=0.0 to t={duration:.1f} seconds.

{input_format_doc}

YOUR TASK
Narrate the detected events. For EACH input event produce EXACTLY ONE output
event, placed under the JSON key named by its "category", reusing its startSec
and endSec unchanged. Do NOT invent, merge, split, drop, or re-time events.
If the input list is empty, every category is an empty list.
"""

_RAW_TASK = """\
You are an expert public-speaking coach analysing a speaker using ONLY their body
landmark positions over time. The video runs from t=0.0 to t={duration:.1f} seconds.

{input_format_doc}

YOUR TASK
Divide the video into fixed {window:.0f}-second windows (0-{window:.0f}s, {window:.0f}-{window2:.0f}s, ...).
Report an event ONLY where the coordinates show a notable change, using the
window's boundaries as startSec/endSec. Windows with no notable change produce
no event. Do not force an event into every window.
"""


def build_system_prompt(duration_s: float, input_format_doc: str, mode: str, window_s: float = 5.0) -> str:
    """
    Build the system prompt.
    mode="features": narrate pre-detected candidate events (Approach A).
    mode="raw":      describe fixed time windows from raw coordinates (Approach B).
    """
    if mode == "features":
        task = _FEATURES_TASK.format(duration=duration_s, input_format_doc=input_format_doc)
    elif mode == "raw":
        task = _RAW_TASK.format(
            duration=duration_s, input_format_doc=input_format_doc,
            window=window_s, window2=window_s * 2,
        )
    else:
        raise ValueError(f"unknown prompt mode: {mode}")
    return task + "\n" + _COMMON_RULES
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_prompt.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/prompt.py tests/test_prompt.py
git commit -m "refactor: narration-style prompt with features/raw modes"
```

---

## Task 10: Rework `llm_analyze.py` — encoder wiring + grounding post-process

**Files:**
- Modify: `src/llm_analyze.py`
- Test: `tests/test_llm_analyze.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_llm_analyze.py`:

```python
import json
from src.llm_analyze import analyze
from src.encoders import FeatureEncoder


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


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


def test_analyze_fills_mmss_and_keeps_all_keys():
    # A candidate the LLM correctly narrates: a wrist zone change at 0.0->0.2.
    llm_json = json.dumps({
        "postureAndBodyChanges": [],
        "facialExpression": [],
        "handGestures": [
            {"startSec": 0.0, "endSec": 0.2, "label": "raises hands", "evidence": "zone chest->above_shoulder"}
        ],
        "headDirectionAndMovements": [],
        "eyeMovements": [],
        "audioEvents": [],
        "otherEventsInVideo": [],
        "transcription": "",
    })
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]  # wrists rise: chest -> above_shoulder
    client = _FakeClient(llm_json)
    result = analyze(frames, encoder=FeatureEncoder(), client=client)

    assert set(result.keys()) >= {
        "postureAndBodyChanges", "facialExpression", "handGestures",
        "headDirectionAndMovements", "eyeMovements", "audioEvents",
        "otherEventsInVideo", "transcription",
    }
    assert len(result["handGestures"]) == 1
    ev = result["handGestures"][0]
    assert ev["startTime"] == "00:00"   # filled from startSec
    assert ev["endTime"] == "00:00"
    assert ev["evidence"]               # preserved
    assert result["audioEvents"] == [] and result["transcription"] == ""


def test_analyze_drops_invented_events():
    # The LLM invents a head event at 9.9->10.0 that matches NO detected candidate.
    llm_json = json.dumps({
        "postureAndBodyChanges": [],
        "facialExpression": [],
        "handGestures": [],
        "headDirectionAndMovements": [
            {"startSec": 9.9, "endSec": 10.0, "label": "turns head", "evidence": "made up"}
        ],
        "eyeMovements": [],
        "audioEvents": [],
        "otherEventsInVideo": [],
        "transcription": "",
    })
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]
    result = analyze(frames, encoder=FeatureEncoder(), client=_FakeClient(llm_json))
    assert result["headDirectionAndMovements"] == []   # invented event dropped
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_llm_analyze.py -v`
Expected: FAIL — `analyze` does not yet accept `encoder`/`client` and has no grounding filter

- [ ] **Step 3: Replace `src/llm_analyze.py`**

```python
import json
import os
from pathlib import Path

from openai import OpenAI

from .prompt import SCHEMA_KEYS, USER_PROMPT_TEMPLATE, build_system_prompt, _to_mmss
from .features import compute_signals
from .detect import detect_candidates
from .encoders import FeatureEncoder, fixed_windows

REQUIRED_KEYS = set(SCHEMA_KEYS)
_ALWAYS_EMPTY = {"audioEvents", "transcription", "eyeMovements"}


def _video_duration(frames: list[dict]) -> float:
    if not frames:
        return 0.0
    return float(frames[-1].get("t", 0.0))


def _postprocess(parsed: dict, candidates: list[dict], mode: str) -> dict:
    """
    Enforce the grounding invariant and fill MM:SS.
    In features mode every kept event must map to a detected candidate by
    (category, startSec, endSec); unmatched events are dropped.
    """
    cand_keys = {(c["category"], round(c["start"], 2), round(c["end"], 2)) for c in candidates}

    for key in SCHEMA_KEYS:
        if key in _ALWAYS_EMPTY or key == "transcription":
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
            if mode == "features" and (key, round(ss, 2), round(es, 2)) not in cand_keys:
                continue
            ev["startTime"] = _to_mmss(ss)
            ev["endTime"] = _to_mmss(es)
            ev.setdefault("label", "")
            ev.setdefault("evidence", "")
            kept.append(ev)
        parsed[key] = kept

    parsed["audioEvents"] = []
    parsed["transcription"] = ""
    parsed["eyeMovements"] = []
    return parsed


def analyze(
    frames: list[dict],
    encoder=None,
    model: str | None = None,
    temperature: float | None = None,
    debug_dir: str | None = None,
    client=None,
) -> dict:
    """
    Run the detection + narration pipeline and return a vision_analysis_output dict.
    Raises ValueError if the LLM response is missing required schema keys.
    """
    encoder = encoder or FeatureEncoder()
    model = model or os.getenv("LLM_MODEL", "gpt-4.1-nano")
    temperature = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.0"))
    client = client or OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    duration_s = _video_duration(frames)
    windows = fixed_windows(duration_s)
    candidates = detect_candidates(compute_signals(frames)) if encoder.name == "features" else []

    system_prompt = build_system_prompt(duration_s, encoder.input_format_doc(), mode=encoder.name)
    body = encoder.encode(frames, windows, candidates)
    user_content = USER_PROMPT_TEMPLATE.format(body=body)

    if debug_dir:
        dbg = Path(debug_dir)
        dbg.mkdir(exist_ok=True)
        (dbg / "debug_prompt.txt").write_text(
            "=== SYSTEM PROMPT ===\n" + system_prompt
            + "\n\n=== USER PROMPT ===\n" + user_content
            + f"\n\n=== ENCODER ===\n{encoder.name}\n=== CANDIDATES ===\n{len(candidates)}\n",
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

    return _postprocess(parsed, candidates, encoder.name)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_llm_analyze.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/llm_analyze.py tests/test_llm_analyze.py
git commit -m "feat: encoder-driven analyze with grounding invariant + MM:SS fill"
```

---

## Task 11: CLI flags in `main.py`

**Files:**
- Modify: `src/main.py`
- Test: `tests/test_main.py`

- [ ] **Step 1: Write the failing test** — create `tests/test_main.py`:

```python
from src.main import build_parser


def test_parser_defaults():
    args = build_parser().parse_args(["video.mp4"])
    assert args.fps == 5.0
    assert args.encoder == "features"
    assert args.window == 5.0


def test_parser_accepts_raw_encoder():
    args = build_parser().parse_args(["video.mp4", "--encoder", "raw"])
    assert args.encoder == "raw"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_main.py -v`
Expected: FAIL with `ImportError: cannot import name 'build_parser'`

- [ ] **Step 3: Refactor `src/main.py`** — extract a `build_parser()` and select the encoder. Replace the `argparse` block and the LLM-call section:

Add this function above `main()`:

```python
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="pitchme — MediaPipe + LLM analysis pipeline")
    parser.add_argument("video", help="Path to input video (MP4)")
    parser.add_argument("--fps", type=float, default=5.0, help="Landmark sampling rate (default: 5.0)")
    parser.add_argument("--window", type=float, default=5.0, help="Fixed window size in seconds (default: 5.0)")
    parser.add_argument("--encoder", choices=["features", "raw"], default="features",
                        help="features = detector-driven (A); raw = baseline (B)")
    parser.add_argument("--outdir", default="outputs", help="Directory for output files (default: outputs)")
    parser.add_argument("--skip-llm", action="store_true", help="Extract landmarks only, skip the LLM call")
    parser.add_argument("--debug", action="store_true", help="Save the exact prompt + raw response into <outdir>")
    return parser
```

In `main()`, replace the old `parser = argparse.ArgumentParser(...)` ... `args = parser.parse_args()` block with:

```python
    args = build_parser().parse_args()
```

And replace the `result = analyze(frames, debug_dir=debug_dir)` call with:

```python
        from .encoders import FeatureEncoder, RawEncoder
        encoder = RawEncoder() if args.encoder == "raw" else FeatureEncoder()
        result = analyze(frames, encoder=encoder, debug_dir=debug_dir)
```

Finally, update the `extract_landmarks` call's fps to use the parsed value (it already passes `target_fps=args.fps`; confirm it reads `args.fps`). No other change needed.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_main.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/main.py tests/test_main.py
git commit -m "feat: add --encoder/--window/--fps CLI flags"
```

---

## Task 12: `eval.py` — ground-truth scoring

**Files:**
- Create: `src/eval.py`
- Test: `tests/test_eval.py`

- [ ] **Step 1: Write the failing tests** — create `tests/test_eval.py`:

```python
from src.eval import score, format_comparison


def test_score_perfect_match():
    analysis = {
        "handGestures": [{"startSec": 6.5, "endSec": 9.0, "label": "x", "evidence": "y"}],
        "headDirectionAndMovements": [], "postureAndBodyChanges": [],
        "facialExpression": [], "eyeMovements": [], "audioEvents": [],
        "otherEventsInVideo": [], "transcription": "",
    }
    gt = {"events": [{"category": "handGestures", "startSec": 6.5, "endSec": 9.0, "description": "raises hand"}]}
    s = score(analysis, gt)
    assert s["overall"]["recall"] == 1.0
    assert s["overall"]["precision"] == 1.0
    assert s["overall"]["mean_iou"] > 0.99


def test_score_spurious_lowers_precision():
    analysis = {
        "handGestures": [
            {"startSec": 6.5, "endSec": 9.0},
            {"startSec": 30.0, "endSec": 31.0},  # spurious — no GT match
        ],
        "headDirectionAndMovements": [], "postureAndBodyChanges": [],
        "facialExpression": [], "eyeMovements": [], "audioEvents": [],
        "otherEventsInVideo": [], "transcription": "",
    }
    gt = {"events": [{"category": "handGestures", "startSec": 6.5, "endSec": 9.0, "description": "raises hand"}]}
    s = score(analysis, gt)
    assert s["overall"]["recall"] == 1.0
    assert s["overall"]["precision"] == 0.5


def test_format_comparison_has_both_labels():
    a = {"overall": {"recall": 0.8, "precision": 0.7, "mean_iou": 0.6, "n_pred": 5, "n_gt": 5}}
    b = {"overall": {"recall": 0.4, "precision": 0.9, "mean_iou": 0.5, "n_pred": 3, "n_gt": 5}}
    table = format_comparison(a, b)
    assert "features" in table and "raw" in table
    assert "recall" in table.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_eval.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.eval'`

- [ ] **Step 3: Create `src/eval.py` with `score` and `format_comparison`**

```python
import json
from pathlib import Path

from .prompt import SCHEMA_KEYS

_SCORED_CATEGORIES = [
    "postureAndBodyChanges", "facialExpression", "handGestures",
    "headDirectionAndMovements", "otherEventsInVideo",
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
        c_iou = 0.0  # per-category IoU omitted for brevity; overall mean_iou is the headline
        by_category[cat] = _metrics(c_match, len(c_pred), len(c_gt), c_iou)

    return {
        "overall": _metrics(len(matched_gt), len(preds), len(gts), iou_sum),
        "by_category": by_category,
    }


def format_comparison(score_features: dict, score_raw: dict) -> str:
    f = score_features["overall"]
    r = score_raw["overall"]
    header = f"{'metric':<12}{'features (A)':>14}{'raw (B)':>12}"
    rows = [
        header,
        "-" * len(header),
        f"{'recall':<12}{f['recall']:>14}{r['recall']:>12}",
        f"{'precision':<12}{f['precision']:>14}{r['precision']:>12}",
        f"{'mean_iou':<12}{f['mean_iou']:>14}{r['mean_iou']:>12}",
        f"{'n_events':<12}{f['n_pred']:>14}{r['n_pred']:>12}",
    ]
    return "\n".join(rows)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_eval.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/eval.py tests/test_eval.py
git commit -m "feat: ground-truth scoring (recall/precision/IoU) + comparison formatter"
```

---

## Task 13: `eval.py` CLI — run pipeline + `--compare`

**Files:**
- Modify: `src/eval.py`
- Test: manual (requires real video + LLM)

- [ ] **Step 1: Add `run_pipeline`, `compare`, and a CLI to `src/eval.py`**

```python
def run_pipeline(video_path: str, encoder_name: str, fps: float = 5.0) -> dict:
    """Extract landmarks and analyze with the named encoder. Requires OPENAI_API_KEY."""
    from .extract_landmarks import extract_landmarks
    from .llm_analyze import analyze
    from .encoders import FeatureEncoder, RawEncoder

    frames = extract_landmarks(str(Path(video_path)), target_fps=fps)
    encoder = RawEncoder() if encoder_name == "raw" else FeatureEncoder()
    return analyze(frames, encoder=encoder)


def compare(video_path: str, ground_truth_path: str, fps: float = 5.0) -> str:
    gt = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    analysis_a = run_pipeline(video_path, "features", fps)
    analysis_b = run_pipeline(video_path, "raw", fps)
    return format_comparison(score(analysis_a, gt), score(analysis_b, gt))


def main() -> None:
    import argparse
    import sys
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description="pitchme — ground-truth scoring")
    parser.add_argument("video", help="Path to input video (MP4)")
    parser.add_argument("ground_truth", help="Path to ground_truth_<video>.json")
    parser.add_argument("--compare", action="store_true", help="Run both encoders and print an A/B table")
    parser.add_argument("--fps", type=float, default=5.0)
    args = parser.parse_args()

    if args.compare:
        print(compare(args.video, args.ground_truth, args.fps))
    else:
        gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
        analysis = run_pipeline(args.video, "features", args.fps)
        print(json.dumps(score(analysis, gt), indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify imports and existing tests still pass**

Run: `pytest tests/test_eval.py -v`
Expected: PASS (the new functions don't break the scoring tests)

- [ ] **Step 3: Commit**

```bash
git add src/eval.py
git commit -m "feat: eval CLI with --compare A/B table"
```

---

## Task 14: Ground-truth annotation fixture + how-to

**Files:**
- Create: `tests/fixtures/ground_truth_template.json`

- [ ] **Step 1: Create the annotation template**

```json
{
  "_howto": "Watch the video with a scrubber. For each clearly observable body-language moment, add an event with its real start/end in seconds, the matching schema category, and a short description. Categories: postureAndBodyChanges, facialExpression, handGestures, headDirectionAndMovements, otherEventsInVideo. Save a copy as ground_truth_<videoname>.json next to this file.",
  "video": "WIN_20260512_14_55_26_Pro.mp4",
  "events": [
    {"category": "handGestures", "startSec": 6.5, "endSec": 9.0, "description": "raises right hand to emphasize a point"},
    {"category": "headDirectionAndMovements", "startSec": 12.0, "endSec": 13.5, "description": "turns head to the left"}
  ]
}
```

- [ ] **Step 2: Commit**

```bash
git add tests/fixtures/ground_truth_template.json
git commit -m "docs: add ground-truth annotation template + how-to"
```

---

## Task 15: End-to-end integration test (mocked LLM) + smoke instructions

**Files:**
- Create: `tests/test_pipeline_integration.py`

- [ ] **Step 1: Write the failing test** — create `tests/test_pipeline_integration.py`:

```python
import json
from src.features import compute_signals
from src.detect import detect_candidates
from src.llm_analyze import analyze
from src.encoders import FeatureEncoder
from src.prompt import SCHEMA_KEYS


def _frame(t, wrist_y, yaw_nose_x=0.0):
    lm = {
        "nose": (yaw_nose_x, -0.4, 0, 1), "left_eye": (-0.1, -0.5, 0, 1), "right_eye": (0.1, -0.5, 0, 1),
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
        return r


def test_candidates_drive_a_grounded_report():
    # Build a clip with a real wrist raise; detect candidates; have the fake LLM
    # narrate exactly those candidates back; assert the report is well-formed.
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
    result = analyze(frames, encoder=FeatureEncoder(), client=_Client(llm_json))

    for key in SCHEMA_KEYS:
        assert key in result
    ev = result["handGestures"][0]
    assert ev["startTime"] and ev["evidence"] and "startSec" in ev
    assert result["audioEvents"] == [] and result["eyeMovements"] == []
```

- [ ] **Step 2: Run test to verify it fails, then passes**

Run: `pytest tests/test_pipeline_integration.py -v`
Expected: FAIL only if an earlier task is incomplete; with Tasks 1–10 done, it PASSES.

- [ ] **Step 3: Run the full suite**

Run: `pytest tests/ -v --tb=short`
Expected: PASS — all unit + integration tests, no network required.

- [ ] **Step 4: Manual smoke test (real LLM, real video)** — document the command; run it if `OPENAI_API_KEY` is set:

```powershell
.venv\Scripts\Activate.ps1
python -m src.main "WIN_20260512_14_55_26_Pro.mp4" --encoder features --debug
# Inspect outputs/analysis.json — events should be specific, time-tight, and each carry "evidence".
# Then annotate the video (copy tests/fixtures/ground_truth_template.json) and run:
python -m src.eval "WIN_20260512_14_55_26_Pro.mp4" tests/fixtures/ground_truth_WIN_20260512_14_55_26_Pro.json --compare
```

- [ ] **Step 5: Commit**

```bash
git add tests/test_pipeline_integration.py
git commit -m "test: end-to-end grounded-report integration test"
```

---

## Self-Review (completed by plan author)

**Spec coverage:**
- §3 module architecture → Tasks 1–13 create/modify every listed file. ✓
- §4 windowing/fps/coverage → Task 1 (5 fps), Task 8 (`fixed_windows`), Task 9 (forced-coverage removed; events only on notable change). ✓
- §5 features incl. global signal → Tasks 1, 2, 3. ✓
- §6 detect.py + THRESHOLDS + hysteresis → Tasks 4–6. ✓
- §7 prompt rework + additive `startSec`/`endSec`/`evidence` → Tasks 9, 10. ✓
- §8 grounding harness (annotation, score, A/B compare) → Tasks 12, 13, 14. ✓
- §9 swappable encoder seam → Tasks 7, 8 (third encoder drops in beside these). ✓
- §10 testing → unit (Tasks 2–8, 12), mocked integration (Tasks 10, 15), smoke (Task 15). ✓
- §11 constraints: 8 keys never removed (only additive fields); `pathlib.Path`/`str(Path)` in `run_pipeline`; PRD "no heuristics" supersession noted in spec. ✓

**Placeholder scan:** No "TBD"/"handle edge cases"/"similar to" — every code step has complete code. ✓

**Type consistency:** candidate dict keys (`category, signal, start, end, peak_value, peak_time, direction`) are produced in `detect_candidates` (Task 6), consumed in `FeatureEncoder.encode` (Task 7) and `_postprocess` (Task 10) using the same names. Frame shape (`t, landmarks, global`) consistent across Tasks 1, 3, 8. `build_system_prompt(duration_s, input_format_doc, mode, window_s)` defined in Task 9 and called with matching args in Task 10. `score()`/`format_comparison()` signatures match between Tasks 12 and 13. ✓

---

## Execution Handoff

Plan complete. Choose an execution approach when ready (subagent-driven per-task with review between tasks, or inline batch execution with checkpoints).
