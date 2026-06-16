import json

from src.detect import detect_candidates
from src.features import compute_signals
from src.llm_analyze import analyze_movement


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeUsage:
    prompt_tokens = 1000
    completion_tokens = 200


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage()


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


def _llm_json(hand_events, head_events):
    return json.dumps({
        "postureAndBodyChanges": [],
        "facialExpression": [{"startSec": 0.0, "endSec": 0.2, "label": "smiles", "evidence": "made up"}],
        "handGestures": hand_events,
        "headDirectionAndMovements": head_events,
        "eyeMovements": [],
        "audioEvents": [{"startSec": 1.0, "endSec": 2.0, "label": "noise"}],
        "otherEventsInVideo": [],
        "transcription": "hello world",
    })


def test_analyze_movement_fills_mmss_and_forces_non_movement_empty():
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]  # wrists rise: waist_down -> above_shoulder
    candidates = detect_candidates(compute_signals(frames))
    assert candidates, "expected zone-transition candidates"
    hand = [c for c in candidates if c["signal"] == "right_wrist_zone"][0]

    llm = _llm_json(
        [{"startSec": hand["start"], "endSec": hand["end"],
          "label": "raises hands", "evidence": f"zone {hand['direction']}"}],
        [],
    )
    report, usage = analyze_movement(frames, candidates, client=_FakeClient(llm))

    assert set(report.keys()) >= {
        "postureAndBodyChanges", "facialExpression", "handGestures",
        "headDirectionAndMovements", "eyeMovements", "audioEvents",
        "otherEventsInVideo", "transcription",
    }
    ev = report["handGestures"][0]
    assert ev["startTime"] == "00:00"          # filled from startSec
    assert ev["evidence"]                      # preserved
    # everything non-movement is forced empty, whatever the LLM said:
    assert report["facialExpression"] == []
    assert report["audioEvents"] == []
    assert report["eyeMovements"] == []
    assert report["transcription"] == ""
    assert usage.prompt_tokens == 1000         # usage passed through for cost tracking


def test_analyze_movement_drops_invented_events():
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]
    candidates = detect_candidates(compute_signals(frames))
    llm = _llm_json([], [{"startSec": 9.9, "endSec": 10.0, "label": "turns head", "evidence": "made up"}])
    report, _ = analyze_movement(frames, candidates, client=_FakeClient(llm))
    assert report["headDirectionAndMovements"] == []   # no matching candidate → dropped


def test_analyze_movement_tolerates_omitted_empty_category():
    # Models legitimately omit an empty category (e.g. no head movements). The run
    # must NOT abort — _postprocess fills every key, so the missing one becomes [].
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]
    candidates = detect_candidates(compute_signals(frames))
    partial = json.dumps({
        "postureAndBodyChanges": [],
        "handGestures": [],
        # "headDirectionAndMovements" intentionally OMITTED
        "facialExpression": [], "eyeMovements": [], "audioEvents": [],
        "otherEventsInVideo": [], "transcription": "",
    })
    report, _ = analyze_movement(frames, candidates, client=_FakeClient(partial))
    assert report["headDirectionAndMovements"] == []     # filled, not crashed
    assert set(report.keys()) >= {
        "postureAndBodyChanges", "facialExpression", "handGestures",
        "headDirectionAndMovements", "eyeMovements", "audioEvents",
        "otherEventsInVideo", "transcription",
    }


def test_analyze_movement_rejects_non_object_response():
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]
    candidates = detect_candidates(compute_signals(frames))
    import pytest
    with pytest.raises(ValueError):
        analyze_movement(frames, candidates, client=_FakeClient("[1, 2, 3]"))
