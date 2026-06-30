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

    return [e for e in events if (e["end"] - e["start"]) >= min_duration - 1e-9]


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
