import math
import pytest
from src.extract_landmarks import normalize_frame


def _make_raw(ls, rs, extra=None):
    """Build a minimal raw landmark dict with left/right shoulder + optional extras."""
    base = {
        "left_shoulder": ls,
        "right_shoulder": rs,
        "nose": (0.5, 0.3, 0.0, 1.0),
        "left_eye": (0.48, 0.28, 0.0, 1.0),
        "right_eye": (0.52, 0.28, 0.0, 1.0),
        "left_ear": (0.45, 0.3, 0.0, 1.0),
        "right_ear": (0.55, 0.3, 0.0, 1.0),
        "mouth_left": (0.47, 0.35, 0.0, 1.0),
        "mouth_right": (0.53, 0.35, 0.0, 1.0),
        "left_elbow": (0.35, 0.6, 0.0, 1.0),
        "right_elbow": (0.65, 0.6, 0.0, 1.0),
        "left_wrist": (0.3, 0.7, 0.0, 1.0),
        "right_wrist": (0.7, 0.7, 0.0, 1.0),
    }
    if extra:
        base.update(extra)
    return base


def test_shoulders_map_to_symmetric_x():
    """After normalization, left_shoulder.x ≈ -0.5 and right_shoulder.x ≈ +0.5."""
    raw = _make_raw(ls=(0.3, 0.5, 0.0, 1.0), rs=(0.7, 0.5, 0.0, 1.0))
    result = normalize_frame(raw)
    assert result is not None
    assert abs(result["left_shoulder"][0] - (-0.5)) < 1e-3
    assert abs(result["right_shoulder"][0] - 0.5) < 1e-3


def test_shoulder_midpoint_maps_to_origin():
    """The midpoint between the shoulders normalizes to (0, 0)."""
    raw = _make_raw(ls=(0.3, 0.5, 0.0, 1.0), rs=(0.7, 0.5, 0.0, 1.0))
    result = normalize_frame(raw)
    lx, ly = result["left_shoulder"][:2]
    rx, ry = result["right_shoulder"][:2]
    assert abs((lx + rx) / 2) < 1e-3, "midpoint x should be 0"
    assert abs((ly + ry) / 2) < 1e-3, "midpoint y should be 0"


def test_scale_invariant():
    """A landmark one shoulder-width to the right normalizes to x ≈ 1.0 regardless of image scale."""
    for shoulder_width in (0.1, 0.4, 0.8):
        ls_x = 0.5 - shoulder_width / 2
        rs_x = 0.5 + shoulder_width / 2
        # put right_wrist exactly one shoulder-width right of shoulder midpoint
        wrist_x = 0.5 + shoulder_width
        raw = _make_raw(
            ls=(ls_x, 0.5, 0.0, 1.0),
            rs=(rs_x, 0.5, 0.0, 1.0),
            extra={"right_wrist": (wrist_x, 0.5, 0.0, 1.0)},
        )
        result = normalize_frame(raw)
        assert result is not None
        assert abs(result["right_wrist"][0] - 1.0) < 1e-2, (
            f"Expected right_wrist.x ≈ 1.0 with shoulder_width={shoulder_width}, "
            f"got {result['right_wrist'][0]}"
        )


def test_returns_none_when_shoulders_coincide():
    """If both shoulders are at the same position, normalization should return None."""
    raw = _make_raw(ls=(0.5, 0.5, 0.0, 1.0), rs=(0.5, 0.5, 0.0, 1.0))
    assert normalize_frame(raw) is None


def test_visibility_preserved():
    """Visibility values should be passed through rounded to 3 decimals."""
    raw = _make_raw(ls=(0.3, 0.5, 0.0, 0.9876), rs=(0.7, 0.5, 0.0, 0.1234))
    result = normalize_frame(raw)
    assert result is not None
    assert result["left_shoulder"][3] == round(0.9876, 3)
    assert result["right_shoulder"][3] == round(0.1234, 3)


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
