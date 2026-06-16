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
