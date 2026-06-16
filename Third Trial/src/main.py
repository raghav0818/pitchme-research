"""
CLI runner: hybrid MediaPipe + LLM/VLM analysis pipeline.

Usage:
    python -m src.main <video_path> [--fps 5.0] [--keyframes 8] [--no-vlm]
                       [--vlm-model gpt-4.1-mini] [--outdir outputs]
                       [--skip-llm] [--debug]

Outputs:
    outputs/landmarks.json   — normalized landmark timeline
    outputs/analysis.json    — coaching report (vision_analysis_output schema)
    outputs/costs.json       — per-call API cost breakdown
"""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="pitchme — hybrid MediaPipe + LLM/VLM analysis pipeline")
    parser.add_argument("video", help="Path to input video (MP4)")
    parser.add_argument("--fps", type=float, default=5.0, help="Landmark sampling rate (default: 5.0)")
    parser.add_argument("--keyframes", type=int, default=8, help="VLM keyframe budget (default: 8)")
    parser.add_argument("--no-vlm", action="store_true", help="Skip the vision sidecar (face/gaze empty, zero vision cost)")
    parser.add_argument("--vlm-model", default=None, help="Vision model override (default: $VLM_MODEL or gpt-4.1-nano)")
    parser.add_argument("--outdir", default="outputs", help="Directory for output files (default: outputs)")
    parser.add_argument("--skip-llm", action="store_true", help="Extract landmarks only, no API calls")
    parser.add_argument("--debug", action="store_true", help="Save prompts + raw responses into <outdir>")
    return parser


def main() -> None:
    # Make stdout/stderr UTF-8 so arrow/Unicode chars don't crash Windows cp1252
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    load_dotenv()
    args = build_parser().parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"ERROR: video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    if args.skip_llm:
        from .extract_landmarks import extract_landmarks, save_landmarks
        print(f"[1/1] Extracting landmarks @ {args.fps} fps from: {video_path.name}", file=sys.stderr)
        frames = extract_landmarks(str(video_path), target_fps=args.fps)
        save_landmarks(frames, str(outdir / "landmarks.json"))
        valid = sum(1 for f in frames if f["landmarks"] is not None)
        print(f"      {len(frames)} frames, {valid} with valid pose. --skip-llm set, stopping here.",
              file=sys.stderr)
        return

    from .costs import summarize
    from .pipeline import run_pipeline

    debug_dir = str(outdir) if args.debug else None
    print(f"[1/2] Extracting + detecting; [2/2] narration + VLM sidecar …", file=sys.stderr)
    try:
        report, costs = run_pipeline(
            str(video_path),
            fps=args.fps,
            keyframe_budget=args.keyframes,
            vlm=not args.no_vlm,
            vlm_model=args.vlm_model,
            outdir=str(outdir),
            debug_dir=debug_dir,
        )
    except Exception as exc:
        print(f"ERROR during analysis: {exc}", file=sys.stderr)
        sys.exit(1)

    (outdir / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (outdir / "costs.json").write_text(json.dumps(costs, indent=2), encoding="utf-8")
    print(f"      Saved → {outdir / 'analysis.json'}", file=sys.stderr)

    total_events = sum(len(v) for v in report.values() if isinstance(v, list))
    print(f"\n=== Analysis complete: {total_events} events ===")
    for key, events in report.items():
        if isinstance(events, list) and events:
            print(f"\n{key}:")
            for ev in events:
                print(f"  [{ev.get('startTime', '?')} → {ev.get('endTime', '?')}] {ev.get('label', '')}")
    print("\n" + summarize(costs))


if __name__ == "__main__":
    main()
