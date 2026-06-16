from src.eval import score


def _empty_analysis(**overrides):
    base = {
        "postureAndBodyChanges": [], "facialExpression": [], "handGestures": [],
        "headDirectionAndMovements": [], "eyeMovements": [], "audioEvents": [],
        "otherEventsInVideo": [], "transcription": "",
    }
    base.update(overrides)
    return base


def test_score_perfect_match():
    analysis = _empty_analysis(
        handGestures=[{"startSec": 6.5, "endSec": 9.0, "label": "x", "evidence": "y"}],
    )
    gt = {"events": [{"category": "handGestures", "startSec": 6.5, "endSec": 9.0, "description": "raises hand"}]}
    s = score(analysis, gt)
    assert s["overall"]["recall"] == 1.0
    assert s["overall"]["precision"] == 1.0
    assert s["overall"]["mean_iou"] > 0.99


def test_score_spurious_lowers_precision():
    analysis = _empty_analysis(
        handGestures=[
            {"startSec": 6.5, "endSec": 9.0},
            {"startSec": 30.0, "endSec": 31.0},  # spurious — no GT match
        ],
    )
    gt = {"events": [{"category": "handGestures", "startSec": 6.5, "endSec": 9.0, "description": "raises hand"}]}
    s = score(analysis, gt)
    assert s["overall"]["recall"] == 1.0
    assert s["overall"]["precision"] == 0.5


def test_eye_movements_are_scored():
    analysis = _empty_analysis(
        eyeMovements=[{"startSec": 11.0, "endSec": 13.0, "label": "looks down"}],
    )
    gt = {"events": [{"category": "eyeMovements", "startSec": 11.5, "endSec": 13.5, "description": "looks down"}]}
    s = score(analysis, gt)
    assert s["by_category"]["eyeMovements"]["recall"] == 1.0
