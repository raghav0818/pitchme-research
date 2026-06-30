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


def test_detect_keeps_span_at_exact_min_duration():
    # Regression: a span whose TRUE duration equals min_duration must be KEPT.
    # start=0.2, end=0.6 → 0.6 - 0.2 == 0.39999999999999997 in float, which
    # naively underflows past min_duration=0.4 and was silently dropped.
    times = [0.0, 0.2, 0.4, 0.6, 0.8]
    values = [0.0, 1.0, 1.2, 1.1, 0.0]  # above-threshold from t=0.2 to t=0.6
    ev = detect_events(times, values, threshold=0.5, min_duration=0.4)
    assert len(ev) == 1
    assert ev[0]["start"] == 0.2
    assert ev[0]["end"] == 0.6


def test_detect_still_drops_span_below_min_duration():
    # A genuinely shorter span (0.2s span, < 0.4s min_duration) is still dropped.
    times = [0.0, 0.2, 0.4, 0.6, 0.8]
    values = [0.0, 1.0, 1.1, 0.0, 0.0]  # above-threshold only t=0.2 to t=0.4
    assert detect_events(times, values, threshold=0.5, min_duration=0.4) == []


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
