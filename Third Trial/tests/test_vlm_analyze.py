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
