import json
from pathlib import Path

_SCORED_CATEGORIES = [
    "postureAndBodyChanges", "facialExpression", "handGestures",
    "headDirectionAndMovements", "eyeMovements",
]


def _iou(a_start, a_end, b_start, b_end) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def _predicted_events(analysis: dict) -> list[dict]:
    out = []
    for cat in _SCORED_CATEGORIES:
        events = analysis.get(cat)
        if not isinstance(events, list):
            continue
        for ev in events:
            if ev.get("startSec") is None or ev.get("endSec") is None:
                continue
            out.append({"category": cat, "start": float(ev["startSec"]), "end": float(ev["endSec"])})
    return out


def score(analysis: dict, ground_truth: dict, iou_threshold: float = 0.3) -> dict:
    """
    Greedy match predicted events to ground-truth events by category + best IoU.
    Returns {"overall": {...}, "by_category": {cat: {...}}}.
    """
    preds = _predicted_events(analysis)
    gts = [{"category": g["category"], "start": float(g["startSec"]), "end": float(g["endSec"])}
           for g in ground_truth["events"]]

    matched_pred = set()
    matched_gt = set()
    iou_sum = 0.0
    for gi, g in enumerate(gts):
        best_pi, best_iou = None, iou_threshold
        for pi, p in enumerate(preds):
            if pi in matched_pred or p["category"] != g["category"]:
                continue
            iou = _iou(p["start"], p["end"], g["start"], g["end"])
            if iou >= best_iou:
                best_pi, best_iou = pi, iou
        if best_pi is not None:
            matched_pred.add(best_pi)
            matched_gt.add(gi)
            iou_sum += best_iou

    def _metrics(n_match, n_pred, n_gt, iou_total):
        return {
            "recall": round(n_match / n_gt, 3) if n_gt else 0.0,
            "precision": round(n_match / n_pred, 3) if n_pred else 0.0,
            "mean_iou": round(iou_total / n_match, 3) if n_match else 0.0,
            "n_pred": n_pred,
            "n_gt": n_gt,
        }

    by_category = {}
    for cat in _SCORED_CATEGORIES:
        c_pred = [p for p in preds if p["category"] == cat]
        c_gt = [g for g in gts if g["category"] == cat]
        c_match = sum(
            1 for gi, g in enumerate(gts)
            if gi in matched_gt and g["category"] == cat
        )
        c_iou = 0.0  # per-category IoU omitted; overall mean_iou is the headline
        by_category[cat] = _metrics(c_match, len(c_pred), len(c_gt), c_iou)

    return {
        "overall": _metrics(len(matched_gt), len(preds), len(gts), iou_sum),
        "by_category": by_category,
    }


def main() -> None:
    import argparse
    from dotenv import load_dotenv

    from .costs import summarize
    from .pipeline import run_pipeline

    load_dotenv()
    parser = argparse.ArgumentParser(description="pitchme — ground-truth scoring + cost")
    parser.add_argument("video", help="Path to input video (MP4)")
    parser.add_argument("ground_truth", help="Path to ground_truth_<video>.json")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--keyframes", type=int, default=8)
    parser.add_argument("--no-vlm", action="store_true")
    args = parser.parse_args()

    gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
    report, costs = run_pipeline(
        args.video, fps=args.fps, keyframe_budget=args.keyframes, vlm=not args.no_vlm,
    )
    print(json.dumps(score(report, gt), indent=2))
    print(summarize(costs))


if __name__ == "__main__":
    main()
