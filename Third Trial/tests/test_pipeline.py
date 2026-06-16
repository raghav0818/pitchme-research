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
