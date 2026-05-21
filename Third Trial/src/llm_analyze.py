import json
import os
from pathlib import Path

from openai import OpenAI

from .prompt import SCHEMA_KEYS, USER_PROMPT_TEMPLATE, build_system_prompt

REQUIRED_KEYS = set(SCHEMA_KEYS)


def _format_timeline(frames: list[dict]) -> str:
    """One frame per line — same format as save_landmarks() writes to disk."""
    lines = [json.dumps(f, separators=(",", ":")) for f in frames]
    return "[\n" + ",\n".join(lines) + "\n]"


def _video_duration(frames: list[dict]) -> float:
    """Extract video duration from the last frame's timestamp. Falls back to 0.0 if empty."""
    if not frames:
        return 0.0
    return float(frames[-1].get("t", 0.0))


def analyze(
    frames: list[dict],
    model: str | None = None,
    temperature: float | None = None,
    debug_dir: str | None = None,
) -> dict:
    """
    Send the landmark timeline to the LLM and return a vision_analysis_output dict.
    Raises ValueError if the response is missing required schema keys.

    If debug_dir is provided, writes the exact prompt sent and the raw response
    to that directory for inspection.
    """
    model = model or os.getenv("LLM_MODEL", "gpt-4.1-nano")
    temperature = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.0"))

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    duration_s = _video_duration(frames)
    system_prompt = build_system_prompt(duration_s)
    timeline_json = _format_timeline(frames)
    user_content = USER_PROMPT_TEMPLATE.format(timeline_json=timeline_json)

    if debug_dir:
        dbg = Path(debug_dir)
        dbg.mkdir(exist_ok=True)
        (dbg / "debug_prompt.txt").write_text(
            "=== SYSTEM PROMPT ===\n"
            + system_prompt
            + "\n\n=== USER PROMPT ===\n"
            + user_content
            + f"\n\n=== MODEL ===\n{model}\n=== TEMPERATURE ===\n{temperature}\n"
            + f"=== VIDEO DURATION ===\n{duration_s:.1f}s\n",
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

    missing = REQUIRED_KEYS - parsed.keys()
    if missing:
        raise ValueError(f"LLM response missing required keys: {missing}\nRaw response:\n{raw}")

    # Enforce the two always-empty fields regardless of what the LLM returned
    parsed["audioEvents"] = []
    parsed["transcription"] = ""

    return parsed
