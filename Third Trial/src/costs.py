# USD per 1M tokens (input, output). Prices checked June 2026 — update when models change.
PRICES = {
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
}


def _get(usage, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get(key, 0) or 0)
    return int(getattr(usage, key, 0) or 0)


def call_cost(call: str, model: str, usage) -> dict:
    """One cost record per API call. usd is None for unknown models (never a crash)."""
    tokens_in = _get(usage, "prompt_tokens")
    tokens_out = _get(usage, "completion_tokens")
    price = PRICES.get(model)
    usd = None
    if price is not None:
        usd = round((tokens_in * price[0] + tokens_out * price[1]) / 1_000_000, 6)
    return {"call": call, "model": model, "tokens_in": tokens_in, "tokens_out": tokens_out, "usd": usd}


def summarize(costs: list[dict]) -> str:
    """One console line: per-call cost + total."""
    if not costs:
        return "Cost: no API calls"
    parts = []
    total = 0.0
    any_priced = False
    for c in costs:
        usd = c.get("usd")
        if usd is None:
            parts.append(f'{c["call"]} $? ({c["tokens_in"]:,} in / {c["tokens_out"]:,} out)')
        else:
            any_priced = True
            total += usd
            parts.append(f'{c["call"]} ${usd:.5f} ({c["tokens_in"]:,} in / {c["tokens_out"]:,} out)')
    tail = f" = ${total:.5f} total" if any_priced else ""
    return "Cost: " + " + ".join(parts) + tail
