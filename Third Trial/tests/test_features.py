from src.detect import detect_candidates
from src.features import (
    angle_deg,
    wrist_zone,
    head_yaw,
    head_pitch,
    head_roll,
    shoulder_roll,
    torso_twist,
    mouth_width,
    head_visibility,
    compute_signals,
    MIN_HEAD_VISIBILITY,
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


def _frame(t, wrist_y, global_=None, head_vis=1.0, nose_x=0.0):
    lm = {
        "nose": (nose_x, -0.4, 0, head_vis),
        "left_eye": (-0.1, -0.5, 0, head_vis), "right_eye": (0.1, -0.5, 0, head_vis),
        "left_ear": (-0.2, -0.45, 0, head_vis), "right_ear": (0.2, -0.45, 0, head_vis),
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


# --- Visibility gating of head signals ---------------------------------------

def test_head_visibility_is_min_over_face_landmarks():
    lm = {
        "nose": (0, 0, 0, 1.0), "left_eye": (0, 0, 0, 0.3), "right_eye": (0, 0, 0, 0.9),
        "left_ear": (0, 0, 0, 1.0), "right_ear": (0, 0, 0, 1.0),
    }
    assert head_visibility(lm) == 0.3


def test_high_visibility_frame_emits_head_signals():
    s = compute_signals([_frame(0.0, 0.2, head_vis=1.0)])[0]["signals"]
    assert "head_yaw" in s and "head_pitch" in s and "head_roll" in s


def test_low_visibility_frame_omits_head_signals_but_keeps_body():
    vis = MIN_HEAD_VISIBILITY - 0.1
    s = compute_signals([_frame(0.0, 0.2, head_vis=vis)])[0]["signals"]
    # Head keys are OMITTED (not None) so detect._series() simply skips them.
    assert "head_yaw" not in s
    assert "head_pitch" not in s
    assert "head_roll" not in s
    # Non-head signals are unaffected.
    assert "left_wrist_zone" in s and "shoulder_roll" in s


def test_low_visibility_head_produces_no_spurious_head_span():
    # A neutral baseline followed by a sustained head_yaw excursion (nose swings
    # to x=0.6 well above the 0.15 threshold for >0.4 s). head_yaw == nose_x here
    # because the ear midpoint is 0. This WOULD fire a head span.
    def _yaw_run(head_vis):
        # Neutral baseline, then a 4-sample (~0.6 s) pulse turned to yaw 0.6,
        # then neutral again. The rolling-median baseline stays ~0 through the
        # short pulse, so the deviation clears the 0.15 threshold for >0.4 s.
        xs = [0.0] * 6 + [0.6] * 4 + [0.0] * 6
        return [
            _frame(round(i * 0.2, 1), 0.2, head_vis=head_vis, nose_x=xs[i])
            for i in range(len(xs))
        ]

    # Low visibility: head_* keys omitted -> no head candidate at all.
    cands = detect_candidates(compute_signals(_yaw_run(0.2), fps=5.0))
    assert not any(c["category"] == "headDirectionAndMovements" for c in cands)

    # Sanity: SAME geometry at full visibility DOES produce a head_yaw span,
    # proving the suppression above is the visibility gate, not absent motion.
    cands_vis = detect_candidates(compute_signals(_yaw_run(1.0), fps=5.0))
    assert any(c["signal"] == "head_yaw" for c in cands_vis)


# --- wrist_speed dt uses true frame spacing, not rounded timestamps ----------

def test_wrist_speed_uses_true_dt_not_rounded_timestamps():
    # Real spacing is 0.2 s (5 fps), but upstream rounds t to 1 dp, so the second
    # timestamp lands on 0.1 (0.2 -> stored as the next 0.1 bucket). With the OLD
    # code dt = 0.1 (rounded), inflating speed ~2x. With fps the true dt is 0.2.
    moved = 1.0  # right wrist x: 0.7 -> stays; use wrist_y change for distance
    f0 = _frame(0.0, 0.7)
    f1 = _frame(0.1, -0.3)  # stored t shows 0.1 s gap; real gap is 0.2 s @ 5 fps
    # distance moved by right wrist = |0.7 - (-0.3)| = 1.0 in y
    sig = compute_signals([f0, f1], fps=5.0)
    speed = sig[1]["signals"]["right_wrist_speed"]
    assert abs(speed - (moved / 0.2)) < 1e-6  # 5.0, NOT 10.0 from rounded dt


def test_wrist_speed_constant_velocity_is_constant_regardless_of_rounding():
    # Constant velocity sampled at 5 fps. Stored timestamps round unevenly
    # (0.0, 0.2, 0.4, 0.6 -> 0.0, 0.2, 0.4, 0.6 here are already clean, so force
    # rounding noise via 0.1-bucket jitter), yet true-dt speed stays constant.
    ys = [0.6, 0.4, 0.2, 0.0]          # moves 0.2 per real 0.2 s -> speed 1.0
    ts = [0.0, 0.2, 0.3, 0.5]          # jittered/rounded stored timestamps
    frames = [_frame(ts[i], ys[i]) for i in range(4)]
    sig = compute_signals(frames, fps=5.0)
    speeds = [sig[i]["signals"]["right_wrist_speed"] for i in range(1, 4)]
    # Each true dt = 1 sample * 0.2 s; each step moves 0.2 -> speed 1.0 constant.
    assert all(abs(sp - 1.0) < 1e-6 for sp in speeds)


def test_wrist_speed_without_fps_falls_back_to_timestamp_delta():
    # Backward compatible: no fps -> old behavior (dt from stored timestamps).
    sig = compute_signals([_frame(0.0, 0.7), _frame(0.2, -0.3)])
    # distance 1.0 over stored dt 0.2 -> 5.0
    assert abs(sig[1]["signals"]["right_wrist_speed"] - 5.0) < 1e-6
