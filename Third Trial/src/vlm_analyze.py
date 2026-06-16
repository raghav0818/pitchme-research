import base64
import json
import os
import sys
from pathlib import Path

import cv2
from openai import OpenAI

from .prompt import _to_mmss

EXPRESSIONS = {"neutral", "smile", "frown", "tense", "surprised", "other"}
GAZES = {"camera", "left", "right", "up", "down"}

VLM_SYSTEM_PROMPT = """\
You are a public-speaking coach examining still frames of a speaker, captured
at the timestamps given with each image.

For EACH frame report ONLY:
  "expression": one of "neutral", "smile", "frown", "tense", "surprised", "other"
  "gaze": where the speaker is looking — one of "camera", "left", "right", "up", "down"
  "note": ONE short sentence — the observation plus its public-speaking
          implication, about the face or gaze only.

Return ONLY this JSON object, one entry per frame, using the exact timestamps
you were given:
  {"frames": [{"t": <timestamp>, "expression": "...", "gaze": "...", "note": "..."}]}

Do NOT comment on movement, posture, hands, environment, clothing, identity,
or anything outside the face and gaze. If unsure, use "neutral" / "camera".
"""


def frames_to_events(parsed: dict, sent_times: list[float], duration_s: float) -> dict:
    """
    Map a VLM response to schema events, enforcing the sidecar grounding filter:
    only timestamps actually sent (after rounding to 0.1 s) and on-vocabulary
    values survive. neutral expression / camera gaze produce no events.
    """
    out = {"facialExpression": [], "eyeMovements": []}
    sent = {round(t, 1) for t in sent_times}
    entries = parsed.get("frames")
    if not isinstance(entries, list):
        return out
    for e in entries:
        if not isinstance(e, dict):
            continue
        try:
            t = round(float(e.get("t")), 1)
        except (TypeError, ValueError):
            continue
        if t not in sent:
            continue
        expression = e.get("expression")
        gaze = e.get("gaze")
        note = str(e.get("note") or "").strip()
        start = round(max(0.0, t - 1.0), 2)
        end = round(min(duration_s, t + 1.0), 2) if duration_s > 0 else round(t + 1.0, 2)
        evidence = f"keyframe at {_to_mmss(t)}: expression={expression}, gaze={gaze}"
        base = {
            "startTime": _to_mmss(start),
            "endTime": _to_mmss(end),
            "startSec": start,
            "endSec": end,
            "evidence": evidence,
        }
        if expression in EXPRESSIONS and expression != "neutral":
            out["facialExpression"].append({**base, "label": note or f"facial expression: {expression}"})
        if gaze in GAZES and gaze != "camera":
            out["eyeMovements"].append({**base, "label": note or f"gaze directed {gaze}, away from the camera"})
    return out


def grab_frames(video_path: str, times: list[float], max_side: int = 512, jpeg_quality: int = 80) -> list[dict]:
    """
    Seek to each timestamp and return [{"t": float, "b64": str}] of JPEG frames,
    downscaled so the long side is <= max_side. Unreadable timestamps are skipped.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    out = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ret, frame = cap.read()
            if not ret:
                continue
            h, w = frame.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            if not ok:
                continue
            out.append({"t": round(t, 1), "b64": base64.b64encode(buf.tobytes()).decode("ascii")})
    finally:
        cap.release()
    return out


def analyze_keyframes(
    video_path: str,
    times: list[float],
    duration_s: float,
    model: str | None = None,
    client=None,
    debug_dir: str | None = None,
):
    """
    The vision sidecar. Returns ({"facialExpression": [...], "eyeMovements": [...]}, usage).
    Never raises on API/JSON failure: retries once, then degrades to empty
    categories with a stderr warning (the movement report must still ship).
    """
    empty = {"facialExpression": [], "eyeMovements": []}
    if not times:
        return empty, None

    grabbed = grab_frames(video_path, times)
    if not grabbed:
        return empty, None

    model = model or os.getenv("VLM_MODEL", "gpt-4.1-nano")
    client = client or OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    content = []
    for g in grabbed:
        content.append({"type": "text", "text": f'Frame at t={g["t"]}s'})
        content.append({
            "type": "image_url",
            "image_url": {"url": f'data:image/jpeg;base64,{g["b64"]}', "detail": "low"},
        })
    sent_times = [g["t"] for g in grabbed]

    if debug_dir:
        dbg = Path(debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        (dbg / "debug_vlm_prompt.txt").write_text(
            "=== VLM SYSTEM PROMPT ===\n" + VLM_SYSTEM_PROMPT
            + f"\n=== KEYFRAMES SENT ===\n{sent_times}\n=== MODEL ===\n{model}\n",
            encoding="utf-8",
        )

    last_err = None
    for _attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": VLM_SYSTEM_PROMPT},
                    {"role": "user", "content": content},
                ],
            )
            raw = response.choices[0].message.content
            if debug_dir:
                (Path(debug_dir) / "debug_vlm_response.txt").write_text(raw, encoding="utf-8")
            parsed = json.loads(raw)
            return frames_to_events(parsed, sent_times, duration_s), getattr(response, "usage", None)
        except Exception as exc:  # noqa: BLE001 — sidecar must never kill the run
            last_err = exc

    print(f"WARNING: VLM sidecar failed twice ({last_err}); face/gaze categories will be empty",
          file=sys.stderr)
    return empty, None
