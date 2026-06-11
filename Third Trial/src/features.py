import math

# y is down-positive; the shoulder line sits at y = 0.
_ZONE_ABOVE_HEAD = -0.6
_ZONE_ABOVE_SHOULDER = -0.1
_ZONE_CHEST = 0.4


def angle_deg(a, b, c) -> float:
    """Angle at vertex b formed by a-b-c, in degrees [0, 180]. Uses x, y only."""
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    na = math.hypot(bax, bay)
    nc = math.hypot(bcx, bcy)
    if na < 1e-9 or nc < 1e-9:
        return 0.0
    cos = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / (na * nc)))
    return round(math.degrees(math.acos(cos)), 1)


def wrist_zone(wrist_y: float) -> str:
    """Classify wrist height by normalized y."""
    if wrist_y < _ZONE_ABOVE_HEAD:
        return "above_head"
    if wrist_y < _ZONE_ABOVE_SHOULDER:
        return "above_shoulder"
    if wrist_y < _ZONE_CHEST:
        return "chest"
    return "waist_down"


def head_yaw(lm: dict) -> float:
    """Nose x relative to the ear midpoint. Sign indicates turn direction."""
    ear_mid_x = (lm["left_ear"][0] + lm["right_ear"][0]) / 2
    return round(lm["nose"][0] - ear_mid_x, 3)


def head_pitch(lm: dict) -> float:
    """Nose y relative to the eye-line midpoint. Sign indicates up/down."""
    eye_mid_y = (lm["left_eye"][1] + lm["right_eye"][1]) / 2
    return round(lm["nose"][1] - eye_mid_y, 3)


def head_roll(lm: dict) -> float:
    """Eye-line tilt (left_eye.y - right_eye.y)."""
    return round(lm["left_eye"][1] - lm["right_eye"][1], 3)


def shoulder_roll(lm: dict) -> float:
    """Shoulder-line tilt (left_shoulder.y - right_shoulder.y)."""
    return round(lm["left_shoulder"][1] - lm["right_shoulder"][1], 3)


def torso_twist(lm: dict) -> float:
    """Depth difference between shoulders (left.z - right.z) → torso rotation."""
    return round(lm["left_shoulder"][2] - lm["right_shoulder"][2], 3)


def mouth_width(lm: dict) -> float:
    """Distance between mouth corners. Computed for completeness/tuning; no
    detector consumes it — facial expression comes from the VLM sidecar."""
    return round(
        math.hypot(
            lm["mouth_left"][0] - lm["mouth_right"][0],
            lm["mouth_left"][1] - lm["mouth_right"][1],
        ),
        3,
    )


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def compute_signals(frames: list[dict]) -> list[dict]:
    """
    Per-frame derived signals aligned 1:1 with frames.
    Each entry: {"t": float, "signals": {...} | None}.
    signals is None when the frame has no landmarks. Speed is computed against
    the previous valid frame and is 0.0 after a gap or at the start.
    """
    out: list[dict] = []
    prev_lm = None
    prev_t = None
    for f in frames:
        lm = f.get("landmarks")
        t = f["t"]
        if lm is None:
            out.append({"t": t, "signals": None})
            prev_lm, prev_t = None, None
            continue

        sig = {
            "left_wrist_zone": wrist_zone(lm["left_wrist"][1]),
            "right_wrist_zone": wrist_zone(lm["right_wrist"][1]),
            "left_elbow_angle": angle_deg(lm["left_shoulder"], lm["left_elbow"], lm["left_wrist"]),
            "right_elbow_angle": angle_deg(lm["right_shoulder"], lm["right_elbow"], lm["right_wrist"]),
            "wrist_distance": round(_dist(lm["left_wrist"], lm["right_wrist"]), 3),
            "head_yaw": head_yaw(lm),
            "head_pitch": head_pitch(lm),
            "head_roll": head_roll(lm),
            "shoulder_roll": shoulder_roll(lm),
            "torso_twist": torso_twist(lm),
            "mouth_width": mouth_width(lm),
        }

        if prev_lm is not None and prev_t is not None and t > prev_t:
            dt = t - prev_t
            sig["left_wrist_speed"] = round(_dist(lm["left_wrist"], prev_lm["left_wrist"]) / dt, 3)
            sig["right_wrist_speed"] = round(_dist(lm["right_wrist"], prev_lm["right_wrist"]) / dt, 3)
        else:
            sig["left_wrist_speed"] = 0.0
            sig["right_wrist_speed"] = 0.0

        g = f.get("global")
        if g:
            sig["sway_x"] = g["mid_x"]
            sig["bob_y"] = g["mid_y"]
            sig["approach"] = g["shoulder_w"]

        out.append({"t": t, "signals": sig})
        prev_lm, prev_t = lm, t
    return out
