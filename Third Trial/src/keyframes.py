from .detect import THRESHOLDS


def _score(candidate: dict) -> float:
    """Comparable importance across signals: |peak| as a multiple of that
    signal's detection threshold. Zone transitions (no peak) score 1.0."""
    pv = candidate.get("peak_value")
    if pv is None:
        return 1.0
    thr = THRESHOLDS.get(candidate.get("signal"), {}).get("threshold")
    if not thr:
        return 1.0
    return abs(pv) / thr


def select_keyframes(
    candidates: list[dict],
    duration_s: float,
    budget: int = 8,
    min_gap: float = 5.0,
) -> list[float]:
    """
    Pick up to `budget` timestamps to send to the VLM: strongest detected-event
    peaks first, then a uniform grid to fill remaining slots, never placing two
    keyframes within `min_gap` seconds. Returns sorted times rounded to 0.1 s.
    """
    if budget <= 0 or duration_s <= 0:
        return []
    if duration_s <= min_gap:
        return [round(duration_s / 2, 1)]

    picked: list[float] = []

    def _ok(t: float) -> bool:
        return all(abs(t - p) >= min_gap for p in picked)

    for cand in sorted(candidates, key=_score, reverse=True):
        if len(picked) >= budget:
            break
        t = round(cand["peak_time"], 1)
        if 0.0 <= t <= duration_s and _ok(t):
            picked.append(t)

    for i in range(budget):
        if len(picked) >= budget:
            break
        t = round(duration_s * (i + 0.5) / budget, 1)
        if _ok(t):
            picked.append(t)

    return sorted(picked)
