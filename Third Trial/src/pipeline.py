import os
from pathlib import Path

from .costs import call_cost
from .detect import detect_candidates
from .extract_landmarks import extract_landmarks, save_landmarks
from .features import compute_signals
from .keyframes import select_keyframes
from .llm_analyze import analyze_movement, video_duration
from .vlm_analyze import analyze_keyframes


def run_pipeline(
    video_path: str,
    fps: float = 5.0,
    keyframe_budget: int = 8,
    vlm: bool = True,
    llm_model: str | None = None,
    vlm_model: str | None = None,
    outdir: str | None = None,
    debug_dir: str | None = None,
    llm_client=None,
    vlm_client=None,
    frames: list[dict] | None = None,
) -> tuple[dict, list[dict]]:
    """
    Full hybrid analysis: extraction → detection → narration call + vision
    sidecar → merged 8-key report. Returns (report, costs).
    `frames` may be supplied to skip re-extraction (tests / eval reuse).
    """
    if frames is None:
        frames = extract_landmarks(str(Path(video_path)), target_fps=fps)
    if outdir:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        save_landmarks(frames, str(out / "landmarks.json"))

    duration_s = video_duration(frames)
    candidates = detect_candidates(compute_signals(frames, fps=fps))

    costs: list[dict] = []

    report, usage = analyze_movement(
        frames, candidates, model=llm_model, client=llm_client, debug_dir=debug_dir,
    )
    costs.append(call_cost("narration", llm_model or os.getenv("LLM_MODEL", "gpt-4.1-nano"), usage))

    if vlm and keyframe_budget > 0:
        times = select_keyframes(candidates, duration_s, budget=keyframe_budget)
        face, vlm_usage = analyze_keyframes(
            video_path, times, duration_s, model=vlm_model, client=vlm_client, debug_dir=debug_dir,
        )
        report["facialExpression"] = face["facialExpression"]
        report["eyeMovements"] = face["eyeMovements"]
        costs.append(call_cost("vlm", vlm_model or os.getenv("VLM_MODEL", "gpt-4.1-nano"), vlm_usage))

    return report, costs
