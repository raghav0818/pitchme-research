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
