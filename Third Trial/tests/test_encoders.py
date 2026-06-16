import json
from src.encoders import FeatureEncoder


def test_feature_encoder_emits_one_line_per_candidate():
    enc = FeatureEncoder()
    assert enc.name == "features"
    candidates = [
        {"category": "headDirectionAndMovements", "signal": "head_yaw",
         "start": 0.4, "end": 0.8, "peak_value": 0.31, "peak_time": 0.6, "direction": "increase"},
    ]
    body = enc.encode(candidates)
    parsed = json.loads(body)
    assert len(parsed) == 1
    assert parsed[0]["category"] == "headDirectionAndMovements"
    assert parsed[0]["startSec"] == 0.4
    assert parsed[0]["endSec"] == 0.8
    assert "FORMAT" in enc.input_format_doc().upper()


def test_feature_encoder_empty_candidates_is_valid_json():
    assert json.loads(FeatureEncoder().encode([])) == []
