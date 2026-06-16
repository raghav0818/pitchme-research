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
