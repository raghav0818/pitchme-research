"""
CLI runner: extract MediaPipe landmarks from a video, then call gpt-4.1-nano
to produce a vision_analysis_output coaching report.

Usage:
    python -m src.main <video_path> [--fps 3.0] [--outdir outputs] [--skip-llm]

Outputs:
    outputs/landmarks.json   — normalized landmark timeline
    outputs/analysis.json    — coaching report (vision_analysis_output schema)
"""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from .extract_landmarks import extract_landmarks, save_landmarks
from .llm_analyze import analyze


def main() -> None:
    # Make stdout/stderr UTF-8 so arrow/Unicode chars don't crash Windows cp1252
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    load_dotenv()

    parser = argparse.ArgumentParser(description="pitchme — MediaPipe + LLM analysis pipeline")
    parser.add_argument("video", help="Path to input video (MP4)")
    parser.add_argument("--fps", type=float, default=3.0, help="Landmark sampling rate (default: 3.0)")
    parser.add_argument("--outdir", default="outputs", help="Directory for output files (default: outputs)")
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Extract landmarks only, skip the LLM call (fast iteration on the extractor)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save the exact prompt sent and raw LLM response into <outdir> for inspection",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"ERROR: video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    # ── Step 1: Extract landmarks ──────────────────────────────────────────
    print(f"[1/2] Extracting landmarks @ {args.fps} fps from: {video_path.name}", file=sys.stderr)
    frames = extract_landmarks(str(video_path), target_fps=args.fps)

    landmarks_path = outdir / "landmarks.json"
    save_landmarks(frames, str(landmarks_path))

    valid_frames = sum(1 for f in frames if f["landmarks"] is not None)
    print(
        f"      {len(frames)} frames sampled, {valid_frames} with valid pose ({len(frames) - valid_frames} lost tracking)",
        file=sys.stderr,
    )
    print(f"      Saved → {landmarks_path}", file=sys.stderr)

    if args.skip_llm:
        print("      --skip-llm set, stopping here.", file=sys.stderr)
        return

    # ── Step 2: LLM analysis ───────────────────────────────────────────────
    print("[2/2] Calling LLM for coaching analysis …", file=sys.stderr)
    debug_dir = str(outdir) if args.debug else None
    if args.debug:
        print(f"      --debug set; writing prompt + raw response into {outdir}", file=sys.stderr)
    try:
        result = analyze(frames, debug_dir=debug_dir)
    except Exception as exc:
        print(f"ERROR during LLM call: {exc}", file=sys.stderr)
        sys.exit(1)

    analysis_path = outdir / "analysis.json"
    analysis_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"      Saved → {analysis_path}", file=sys.stderr)

    # ── Quick summary to stdout ────────────────────────────────────────────
    total_events = sum(
        len(v) for k, v in result.items() if isinstance(v, list)
    )
    print(f"\n=== Analysis complete: {total_events} events detected ===")
    for key, events in result.items():
        if isinstance(events, list) and events:
            print(f"\n{key}:")
            for ev in events:
                print(f"  [{ev.get('startTime', '?')} → {ev.get('endTime', '?')}] {ev.get('label', '')}")


if __name__ == "__main__":
    main()
