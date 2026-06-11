from src.features import (
    angle_deg,
    wrist_zone,
    head_yaw,
    head_pitch,
    head_roll,
    shoulder_roll,
    torso_twist,
    mouth_width,
    compute_signals,
)


def test_angle_straight_is_180():
    # a, b, c colinear with b in the middle → 180 degrees
    assert abs(angle_deg((-1, 0), (0, 0), (1, 0)) - 180.0) < 1e-6


def test_angle_right_is_90():
    assert abs(angle_deg((0, -1), (0, 0), (1, 0)) - 90.0) < 1e-6


def test_wrist_zone_boundaries():
    assert wrist_zone(-0.8) == "above_head"
    assert wrist_zone(-0.3) == "above_shoulder"
    assert wrist_zone(0.2) == "chest"
    assert wrist_zone(0.9) == "waist_down"


def test_head_yaw_positive_when_nose_right_of_ears():
    lm = {"nose": (0.4, 0, 0, 1), "left_ear": (0.0, 0, 0, 1), "right_ear": (0.0, 0, 0, 1)}
    assert head_yaw(lm) == 0.4


def test_head_roll_sign_follows_eye_tilt():
    lm = {"left_eye": (0, 0.2, 0, 1), "right_eye": (0, -0.1, 0, 1)}
    assert head_roll(lm) == round(0.2 - (-0.1), 3)


def test_shoulder_and_torso_and_pitch_and_mouth():
    lm = {
        "left_shoulder": (-0.5, 0.1, 0.3, 1), "right_shoulder": (0.5, -0.1, 0.0, 1),
        "nose": (0.0, -0.4, 0, 1), "left_eye": (-0.1, -0.5, 0, 1), "right_eye": (0.1, -0.5, 0, 1),
        "mouth_left": (-0.1, 0.0, 0, 1), "mouth_right": (0.1, 0.0, 0, 1),
    }
    assert shoulder_roll(lm) == round(0.1 - (-0.1), 3)
    assert torso_twist(lm) == round(0.3 - 0.0, 3)
    assert head_pitch(lm) == round(-0.4 - (-0.5), 3)
    assert mouth_width(lm) == 0.2


def _frame(t, wrist_y, global_=None):
    lm = {
        "nose": (0.0, -0.4, 0, 1), "left_eye": (-0.1, -0.5, 0, 1), "right_eye": (0.1, -0.5, 0, 1),
        "left_ear": (-0.2, -0.45, 0, 1), "right_ear": (0.2, -0.45, 0, 1),
        "mouth_left": (-0.1, 0.0, 0, 1), "mouth_right": (0.1, 0.0, 0, 1),
        "left_shoulder": (-0.5, 0.0, 0, 1), "right_shoulder": (0.5, 0.0, 0, 1),
        "left_elbow": (-0.6, 0.5, 0, 1), "right_elbow": (0.6, 0.5, 0, 1),
        "left_wrist": (-0.7, wrist_y, 0, 1), "right_wrist": (0.7, wrist_y, 0, 1),
    }
    return {"t": t, "landmarks": lm, "global": global_}


def test_compute_signals_shape_and_speed():
    frames = [_frame(0.0, 0.7), _frame(0.2, -0.3)]  # both wrists rise
    sig = compute_signals(frames)
    assert len(sig) == 2
    assert sig[0]["signals"]["right_wrist_speed"] == 0.0          # no previous frame
    assert sig[1]["signals"]["right_wrist_zone"] == "above_shoulder"
    assert sig[1]["signals"]["right_wrist_speed"] > 0.0           # moved 1.0 over 0.2s


def test_compute_signals_handles_none_landmarks():
    frames = [{"t": 0.0, "landmarks": None, "global": None}, _frame(0.2, 0.2)]
    sig = compute_signals(frames)
    assert sig[0]["signals"] is None
    assert sig[1]["signals"]["right_wrist_speed"] == 0.0          # previous frame was None → no speed


def test_compute_signals_passes_global_through():
    frames = [_frame(0.0, 0.2, global_={"mid_x": 0.5, "mid_y": 0.4, "shoulder_w": 0.3})]
    s = compute_signals(frames)[0]["signals"]
    assert s["sway_x"] == 0.5 and s["bob_y"] == 0.4 and s["approach"] == 0.3
