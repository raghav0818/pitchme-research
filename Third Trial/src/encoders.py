import json


class FeatureEncoder:
    """Encode code-detected candidate events as text for the LLM to narrate.
    Kept behind a tiny class so an alternative representation can drop in later."""

    name = "features"

    def input_format_doc(self) -> str:
        return (
            "INPUT FORMAT\n"
            "A JSON array of DETECTED body-language events, one per line. Each event:\n"
            '  {"category": <schema category>, "signal": <which measurement fired>,\n'
            '   "startSec": <float>, "endSec": <float>, "peak": <value or null>,\n'
            '   "peakSec": <float>, "direction": <text, e.g. "increase" or "chest->above_shoulder">}\n'
            "These were detected from body-landmark motion; peak/direction quantify the change."
        )

    def encode(self, candidates) -> str:
        lines = []
        for c in candidates:
            lines.append(json.dumps({
                "category": c["category"],
                "signal": c["signal"],
                "startSec": c["start"],
                "endSec": c["end"],
                "peak": c["peak_value"],
                "peakSec": c["peak_time"],
                "direction": c["direction"],
            }, separators=(",", ":")))
        return "[\n" + ",\n".join(lines) + "\n]"
