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
