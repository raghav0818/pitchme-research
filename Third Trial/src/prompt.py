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

_PROMPT_STATIC = """\
You are analyzing a public speaker using only their body landmark positions over time.
You have NO access to audio or video — only a sequence of 3D coordinates.

INPUT FORMAT
The input is a JSON array, ONE FRAME PER LINE. Each entry is:
  {{"t": <seconds as float>, "landmarks": {{<name>: [x, y, z, visibility]}} | null}}

"t" is the timestamp in seconds from the start of the video.
The video runs from t≈0.0 to t≈{duration:.1f} ({duration:.0f} seconds total).
null landmarks means the speaker was not detected in that frame.

The 13 landmark names you will see:
  nose, left_eye, right_eye, left_ear, right_ear, mouth_left, mouth_right,
  left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist

COORDINATE SYSTEM (every frame uses this)
- Origin (0,0,0): midpoint between the two shoulders
- Unit of measurement: the speaker's shoulder width
- +x = speaker's RIGHT (so x = +1 means one shoulder-width to the speaker's right)
- +y = DOWNWARD (so y = -1 means one shoulder-width above the shoulder line)
- +z = AWAY from camera (depth)
- visibility: 0.0 (not visible) to 1.0 (clearly visible); values below 0.5 are unreliable

COORDINATE FACTS (true by construction in every frame — not observations)
- left_shoulder.x ≈ -0.5, right_shoulder.x ≈ +0.5 (this defines the unit)
- shoulder_midpoint is at (0, 0) by definition
- Everything ELSE in the data is information — not a baseline.

HOW TO INTERPRET THE DATA
1. For each frame, place each landmark in 3D using the coordinate system above.
2. Track how positions CHANGE across consecutive frames — that's where gestures, posture
   shifts, and head turns reveal themselves. Compare frame N to frame N-1.
3. Describe what you OBSERVE in the numbers. Do not invent patterns the data does not show.
4. If you cannot tell what is happening, omit that segment's event.

YOUR TASK
Analyse this speaker's body language and coaching-relevant patterns using the fixed
time segments defined below. Produce one event per segment per category that has
something notable. Omit segments where nothing notable happens.

RULES FOR OUTPUT
1. Only describe what the coordinate data directly supports. NO invention. In particular:
   - Do NOT mention objects you cannot see (tables, chairs, microphones, slides, audience).
   - Do NOT guess clothing, identity, or environment.
   - You have ONLY body landmark coordinates — describe only the body.

2. USE FIXED TIME WINDOWS — do not decide your own boundaries:
{segment_table}

3. COVERAGE — these THREE categories must contain ONE event per segment above,
   even if the change is small (the speaker is visible in every frame):
   - postureAndBodyChanges
   - handGestures
   - headDirectionAndMovements
   Describe whatever the coordinates show for that segment, however subtle.

4. OPTIONAL — these THREE categories may legitimately be empty; only include a segment
   if the data clearly supports an observation:
   - facialExpression  (you only have 5 face points; usually omit unless mouth/eyes/ears shift)
   - eyeMovements      (you have no iris data; usually omit)
   - otherEventsInVideo (only if a clearly notable event doesn't fit the other categories)

5. startTime and endTime MUST exactly match the segment boundaries listed above.
   Do NOT invent other timestamp values.

6. audioEvents MUST be [] — you have no audio data.
7. transcription MUST be "" — you have no audio data.
8. Do not omit any of the 8 required keys.

OUTPUT FORMAT
Return exactly this JSON shape. Use ONLY the fixed segment boundaries above as timestamps.
{{
  "postureAndBodyChanges": [
{posture_example}
  ],
  "facialExpression": [],
  "handGestures": [...],
  "headDirectionAndMovements": [...],
  "eyeMovements": [],
  "audioEvents": [],
  "otherEventsInVideo": [],
  "transcription": ""
}}
"""

USER_PROMPT_TEMPLATE = (
    "Analyse this speaker's body language segment by segment. "
    "Use only the fixed time windows listed in the system prompt. "
    "Return only the JSON object.\n\n{timeline_json}"
)


def _to_mmss(t: float) -> str:
    m = int(t // 60)
    s = int(t % 60)
    return f"{m:02d}:{s:02d}"


def _compute_segments(
    duration_s: float, target_count: int = 6, max_count: int = 7
) -> list[tuple[float, float]]:
    """
    Divide duration into ~target_count segments (capped at max_count).
    Segment size is rounded to the nearest 5 seconds, minimum 10 seconds.
    If the last segment is shorter than half a segment, it is merged into the previous one.
    """
    if duration_s <= 0:
        return []
    raw_size = duration_s / target_count
    seg_size = max(10.0, round(raw_size / 5) * 5)

    # Bump segment size up by 5s increments until we fit under the cap
    while duration_s / seg_size > max_count:
        seg_size += 5

    segments: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_s - 0.5:
        end = round(min(start + seg_size, duration_s), 1)
        segments.append((round(start, 1), end))
        start = end

    # Merge a tail shorter than half the segment size into the previous segment
    if len(segments) >= 2:
        last_start, last_end = segments[-1]
        if (last_end - last_start) < seg_size / 2:
            prev_start, _ = segments[-2]
            segments = segments[:-2] + [(prev_start, last_end)]

    return segments


def build_system_prompt(duration_s: float) -> str:
    """Build the system prompt with time segments computed from the video duration."""
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    segments = _compute_segments(duration_s)

    # Build the segment table inserted into RULES FOR OUTPUT
    table_lines = []
    for i, (start, end) in enumerate(segments):
        label = labels[i]
        st, et = _to_mmss(start), _to_mmss(end)
        table_lines.append(
            f'   Segment {label}: t = {start:.1f} → {end:.1f}   '
            f'(startTime "{st}", endTime "{et}")'
        )
    segment_table = "\n".join(table_lines)

    # Build the posture example block for OUTPUT FORMAT
    example_lines = []
    for i, (start, end) in enumerate(segments):
        label = labels[i]
        st, et = _to_mmss(start), _to_mmss(end)
        example_lines.append(
            f'    {{"startTime": "{st}", "endTime": "{et}", '
            f'"label": "<observation for segment {label}>"}}'
        )
    posture_example = ",\n".join(example_lines)

    return _PROMPT_STATIC.format(
        duration=duration_s,
        segment_table=segment_table,
        posture_example=posture_example,
    )
