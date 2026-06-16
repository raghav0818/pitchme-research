import json
import os
from pathlib import Path

from openai import OpenAI

from .encoders import FeatureEncoder
from .prompt import SCHEMA_KEYS, USER_PROMPT_TEMPLATE, build_system_prompt, _to_mmss

MOVEMENT_CATEGORIES = ("postureAndBodyChanges", "handGestures", "headDirectionAndMovements")


def video_duration(frames: list[dict]) -> float:
    """Duration from the last frame's timestamp. 0.0 if empty."""
    if not frames:
        return 0.0
    return float(frames[-1].get("t", 0.0))


def _postprocess(parsed: dict, candidates: list[dict]) -> dict:
    """
    Movement grounding + MM:SS fill. Every kept movement event must map to a
    detected candidate by (category, startSec, endSec); unmatched events are
    dropped. All non-movement keys are forced empty — face/gaze are merged in
    later by the pipeline from the VLM sidecar.
    """
    cand_keys = {(c["category"], round(c["start"], 2), round(c["end"], 2)) for c in candidates}

    for key in SCHEMA_KEYS:
        if key == "transcription":
            parsed[key] = ""
            continue
        if key not in MOVEMENT_CATEGORIES:
            parsed[key] = []
            continue
        events = parsed.get(key)
        if not isinstance(events, list):
            parsed[key] = []
            continue
        kept = []
        for ev in events:
            ss, es = ev.get("startSec"), ev.get("endSec")
            if ss is None or es is None:
                continue
            ss, es = float(ss), float(es)
            if (key, round(ss, 2), round(es, 2)) not in cand_keys:
                continue
            ev["startTime"] = _to_mmss(ss)
            ev["endTime"] = _to_mmss(es)
            ev.setdefault("label", "")
            ev.setdefault("evidence", "")
            kept.append(ev)
        parsed[key] = kept
    return parsed


def analyze_movement(
    frames: list[dict],
    candidates: list[dict],
    model: str | None = None,
    temperature: float | None = None,
    client=None,
    debug_dir: str | None = None,
):
    """
    Narrate detected movement candidates with the text LLM.
    Returns (report, usage): report has all 8 schema keys with only movement
    categories populated; usage is the OpenAI usage object (or None) for cost
    tracking. Raises ValueError only if the response is not a JSON object;
    omitted keys are tolerated and normalized to empty by _postprocess.
    """
    model = model or os.getenv("LLM_MODEL", "gpt-4.1-nano")
    temperature = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.0"))
    client = client or OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    encoder = FeatureEncoder()
    duration_s = video_duration(frames)
    system_prompt = build_system_prompt(duration_s, encoder.input_format_doc())
    user_content = USER_PROMPT_TEMPLATE.format(body=encoder.encode(candidates))

    if debug_dir:
        dbg = Path(debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        (dbg / "debug_prompt.txt").write_text(
            "=== SYSTEM PROMPT ===\n" + system_prompt
            + "\n\n=== USER PROMPT ===\n" + user_content
            + f"\n\n=== MODEL ===\n{model}\n=== CANDIDATES ===\n{len(candidates)}\n",
            encoding="utf-8",
        )

    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        seed=42,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    raw = response.choices[0].message.content

    if debug_dir:
        (Path(debug_dir) / "debug_response.txt").write_text(raw, encoding="utf-8")

    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"LLM response was not a JSON object.\nRaw response:\n{raw}")

    # Missing keys are tolerated: _postprocess normalizes all 8 schema keys (an
    # omitted/empty movement category becomes []), so the movement report is never
    # hostage to the model dropping a category it had nothing to put in.
    return _postprocess(parsed, candidates), getattr(response, "usage", None)
