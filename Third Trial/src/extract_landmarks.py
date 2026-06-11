import json
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

# Model file — auto-downloaded on first run (pose_landmarker_lite ~5 MB)
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
_MODEL_PATH = Path(__file__).parent.parent / "pose_landmarker_lite.task"

#this is  mapping each body part to a number for the llm to identify and generate accurate output
# MediaPipe Tasks API landmark indices.
# Hip/knee landmarks dropped — video is waist-up so they have visibility < 0.2
# (pure noise that wastes ~24% of per-frame tokens).
KEEP = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}


def _ensure_model() -> str:
    if not _MODEL_PATH.exists():
        print(f"Downloading pose landmarker model to {_MODEL_PATH} …")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("Download complete.")
    return str(_MODEL_PATH)


def normalize_frame(raw: dict) -> dict | None:
    """
    Convert image-relative [0,1] coords to body-relative coords.
    Origin = shoulder midpoint. Unit = shoulder width.
    Returns None if shoulders are coincident (speaker not visible).
    """
    ls = raw["left_shoulder"]
    rs = raw["right_shoulder"]
    mx = (ls[0] + rs[0]) / 2
    my = (ls[1] + rs[1]) / 2
    w = ((ls[0] - rs[0]) ** 2 + (ls[1] - rs[1]) ** 2) ** 0.5
    if w < 1e-6:
        return None
    return {
        name: [
            round((vals[0] - mx) / w, 3),
            round((vals[1] - my) / w, 3),
            round(vals[2] / w, 3),
            round(vals[3], 3),
        ]
        for name, vals in raw.items()
    }


def compute_global(raw: dict) -> dict | None:
    """
    Coarse un-normalized signal from image-space shoulders.
    Normalization re-centers every frame on the shoulder midpoint, which erases
    whole-body sway/bob/approach. This recovers it in raw image coords [0,1].
    Returns None if the shoulders coincide.
    """
    ls = raw["left_shoulder"]
    rs = raw["right_shoulder"]
    w = ((ls[0] - rs[0]) ** 2 + (ls[1] - rs[1]) ** 2) ** 0.5
    if w < 1e-6:
        return None
    return {
        "mid_x": round((ls[0] + rs[0]) / 2, 4),
        "mid_y": round((ls[1] + rs[1]) / 2, 4),
        "shoulder_w": round(w, 4),
    }


def extract_landmarks(video_path: str, target_fps: float = 5.0) -> list[dict]:
    """
    Sample video at target_fps, run MediaPipe Pose on each sampled frame,
    normalize coordinates, and return a timeline list.

    Each entry: {"t": <float seconds>, "landmarks": {name: [x,y,z,vis]} | None,
                 "global": {"mid_x", "mid_y", "shoulder_w"} | None}
    None landmarks means MediaPipe lost tracking on that frame.
    """
    model_path = _ensure_model()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0:
        native_fps = 30.0

    step = max(1, round(native_fps / target_fps))
    frames = []

    base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )

    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                timestamp_s = frame_idx / native_fps
                timestamp_ms = int(timestamp_s * 1000)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                t = round(timestamp_s, 1)
                if not result.pose_landmarks:
                    frames.append({"t": t, "landmarks": None, "global": None})
                else:
                    lm = result.pose_landmarks[0]  # first (and usually only) person
                    raw = {
                        name: (lm[idx].x, lm[idx].y, lm[idx].z, lm[idx].visibility)
                        for name, idx in KEEP.items()
                    }
                    normalized = normalize_frame(raw)
                    frames.append({"t": t, "landmarks": normalized, "global": compute_global(raw)})

            frame_idx += 1

    cap.release()
    return frames


def save_landmarks(frames: list[dict], out_path: str) -> None:
    lines = [json.dumps(f, separators=(",", ":")) for f in frames]
    Path(out_path).write_text("[\n" + ",\n".join(lines) + "\n]", encoding="utf-8")
