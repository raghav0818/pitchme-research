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
