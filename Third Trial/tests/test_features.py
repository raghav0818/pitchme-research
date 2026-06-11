from src.features import (
    angle_deg,
    wrist_zone,
    head_yaw,
    head_pitch,
    head_roll,
    shoulder_roll,
    torso_twist,
    mouth_width,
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
