SCHEMA_KEYS = [
    "postureAndBodyChanges",
    "facialExpression",
    "handGestures",
    "headDirectionAndMovements",
    "eyeMovements",
    "audioEvents",
    "otherEventsInVideo",
    "transcription",
]


def _to_mmss(t: float) -> str:
    m = int(t // 60)
    s = int(t % 60)
    return f"{m:02d}:{s:02d}"


USER_PROMPT_TEMPLATE = (
    "Here is the input. Produce only the JSON object described in the system prompt.\n\n{body}"
)

_TASK = """\
You are an expert public-speaking coach. You are given a list of body-language
events that have ALREADY been DETECTED from a speaker's body-landmark motion.
The video runs from t=0.0 to t={duration:.1f} seconds.

{input_format_doc}

YOUR TASK
Narrate the detected events. For EACH input event produce EXACTLY ONE event in
the output, placed under the JSON key named by its "category", reusing its
startSec and endSec unchanged. Do NOT invent, merge, split, drop, or re-time
events. If the input list is empty, every category is an empty list.
"""

_COMMON_RULES = """\
COACHING DETAIL
For every event, "label" must state BOTH the observation AND its public-speaking
implication (e.g. "raises right hand above the shoulder to emphasise a point —
draws attention to a key moment", not just "right hand raised").

"evidence" must cite the specific measured numbers behind the event
(e.g. "right_wrist rose to the above_shoulder zone; head_yaw peaked at 0.31").

NEVER mention anything you cannot derive from the body data: no objects, audio,
clothing, identity, environment, tables, slides, or audience.

OUTPUT SCHEMA (return exactly these 8 keys)
Each event object:
  {"startTime": "MM:SS", "endTime": "MM:SS",
   "startSec": <float>, "endSec": <float>,
   "label": "<observation + implication>", "evidence": "<cited numbers>"}

  "audioEvents": []          (you have no audio)
  "transcription": ""        (you have no audio)
  "eyeMovements": []         (analysed separately from keyframes)
  "facialExpression": []     (analysed separately from keyframes)
  "otherEventsInVideo": []   (nothing maps here)
Do not omit any of the 8 keys: postureAndBodyChanges, facialExpression,
handGestures, headDirectionAndMovements, eyeMovements, audioEvents,
otherEventsInVideo, transcription.
"""


def build_system_prompt(duration_s: float, input_format_doc: str) -> str:
    """Build the narration system prompt: narrate pre-detected candidate events."""
    return _TASK.format(duration=duration_s, input_format_doc=input_format_doc) + "\n" + _COMMON_RULES
