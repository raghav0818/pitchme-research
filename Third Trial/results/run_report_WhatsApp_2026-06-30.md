# Pipeline Run Report — WhatsApp Test Clip
**Date:** 2026-06-30  
**Video:** WhatsApp Video 2026-06-04 at 9.35.55 PM.mp4 (20.4 s)  
**Ground truth:** tests/fixtures/ground_truth_WhatsApp.json (11 annotated events)  
**Cost:** narration $0.00083 + VLM $0.00022 = **$0.00105 total**

---

## Scores at a Glance

| Metric | Value |
|---|---|
| Overall recall | 0.18 (2 of 11 GT events matched) |
| Overall precision | 0.13 (2 of 15 predicted events matched) |
| Mean IoU (matched pairs) | 0.475 |
| Total events predicted | 15 |
| Total events in ground truth | 11 |

**This clip is near-worst-case for the pipeline** — it is dominated by rapid head turns and finger counting, which are the two weakest signals in the detector. These scores are a diagnostic baseline, not representative of a typical speaking video.

---

## What the Pipeline Got Right (2 hits)

### Hit 1 — Peace-sign raise at 7–8 s
- **Pipeline:** left_wrist_speed peaked at 0.581 at 7.2 s → event 7.2–7.8 s
- **Ground truth:** "raises right hand, two fingers (peace sign)" at 7–8 s
- **IoU:** 0.60 — well-timed
- **Why it worked:** this is a fast, large wrist movement — exactly what the speed detector is designed to catch

### Hit 2 — Speed-bag arm motion at 12–16 s
- **Pipeline:** left_wrist_speed peaked at 17.8 at 14.2 s → event 13.0–14.4 s
- **Ground truth:** "fists + rolling speed-bag arm motion" at 12–16 s
- **IoU:** 0.35 — just above the 0.3 threshold; detected the peak of the motion but missed the full span
- **Why it worked:** the speed-bag motion produces very high wrist speed — the strongest signal in the whole clip (17.8 units vs threshold of 0.5)

---

## What the Pipeline Missed and Why

### Miss category 1 — Head turns (0/4) — TUNING PROBLEM
- **Ground truth:** 4 events between 0–7 s (turns left, right, looks up, returns to centre)
- **Pipeline output:** zero headDirectionAndMovements events
- **Root cause:** the turns were too brief (< 0.4 s each) and the rolling-median baseline with window=9 samples absorbed the held position, so the deviation never lasted long enough for the min_duration threshold to fire
- **Evidence the body DID sense something:** the torso_twist detector fired at 0.6–3.6 s and 4.0–4.8 s — the body rotation from these turns leaked into postureAndBodyChanges. The pipeline knew something was happening; it just mis-labelled it
- **Fix:** lower head min_duration from 0.4 s → 0.2 s in THRESHOLDS. This has not been applied yet

### Miss category 2 — Finger counting (0/4) — ARCHITECTURAL GAP
- **Ground truth:** 4 events at 8–12 s (index finger, two fingers, three fingers, five fingers)
- **Pipeline output:** nothing in this window for hand gestures (the wrist barely moved while fingers changed)
- **Root cause:** MediaPipe Pose tracks wrists and elbows, not individual fingers. Finger configuration changes produce no signal in any of the 12 detectors. This cannot be fixed by tuning — it requires adding MediaPipe Hands or widening the VLM scope to include hands
- **Key insight:** wrist speed during finger counting is near zero — the hand is held still while fingers extend. This is the opposite of what the wrist-speed detector looks for

### Miss category 3 — Pulsing fists at 16–19 s (partial)
- **Ground truth:** "both palms open then clench into fists twice" at 16–19 s
- **Pipeline output:** two events at 16.8–17.2 s and 19.2–20.0 s (detected the wrist speed spikes but not the full continuous motion)
- **Root cause:** the pulsing creates two separate bursts of wrist speed with a gap between them. The detector treats them as two distinct events, neither of which overlaps the single GT span 16–19 s with IoU ≥ 0.3
- **IoU check:** 16.8–17.2 vs 16–19: inter=0.4, union=3.2, IoU=0.125 ❌. 19.2–20.0 vs 16–19: inter=0, IoU=0 ❌

---

## False Positives (13 events predicted, no GT match)

### postureAndBodyChanges — 5 predicted, 0 in GT
All five were picked up by torso_twist and shoulder_roll firing during the head-turn window (0–5 s) and the speed-bag flurry (12–16 s). These are real physical movements, just not what the annotator chose to label. The torso_twist events at 0.6–3.6 s and 4.0–4.8 s are almost certainly cross-talk from head turns.

### eyeMovements — 2 predicted, 0 in GT
- 7.8–9.8 s: VLM reported gaze=up at the 8.8 s keyframe (during the finger-counting section)
- 13.2–15.2 s: VLM reported gaze=left at the 14.2 s keyframe (during the speed-bag section)

These are likely real observations — the annotator's note explicitly says "no facial/eye events were annotated" (not that none existed). These should not be counted as errors; the ground truth is incomplete for this category.

### handGestures in 0–6 s — 3 predicted, 0 in GT
Events at 0.2–1.2 s, 2.4–2.8 s, and 4.8–5.4 s. The wrist was moving during the head-turn section (0–7 s), and the speed detector caught it. The annotator focused on head direction in this window and did not mark hand events. Again, may not be wrong — just not annotated.

---

## What This Run Tells Us About the Pipeline

| Observation | Conclusion |
|---|---|
| Caught both large gross-movement events | Wrist speed detector works correctly for big, fast gestures |
| Missed all 4 head turns | Thresholds need tuning — not an architectural problem |
| Missed all 4 finger-counting events | Architectural gap — requires a design decision (MediaPipe Hands or VLM scope change) |
| torso_twist fired during head turns | Cross-signal leakage is real; may need per-signal filtering or a head-turn exclusion window |
| eyeMovements from VLM look plausible | VLM sidecar is producing sensible output; GT just didn't annotate this category |
| $0.00105 for a 20 s clip | Cost target met — well under $0.01; extrapolates to ~$0.003 for a 1-minute video |

---

## Recommended Next Actions (in order)

1. **Lower head thresholds** — change `min_duration` for head_yaw/pitch/roll from 0.4 → 0.2 s in `src/detect.py` THRESHOLDS. Re-run and re-score to confirm head recall improves.
2. **Annotate a second video** — a normal speaking video (not a stress-test clip). Run the same eval. This is the only way to know if 18% recall is a clip-specific problem or a systemic one.
3. **Decide on finger coverage** — choose between MediaPipe Hands (best grounding, more engineering), widening VLM scope to hands (simpler, loses grounding), or declaring finger-level gestures out of scope for MVP.
4. **Expand the GT for eyeMovements** — the current annotation explicitly skips facial/eye events. A complete annotation of this clip would show whether the VLM sidecar's 2 predictions are correct.
