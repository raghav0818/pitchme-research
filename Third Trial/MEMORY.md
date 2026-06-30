# Project Memory — Hybrid Pipeline Build (last updated 2026-06-16)

> 2026-06-16 session, in one line: finished the build (all 18 tasks, 58 tests green),
> fixed a git mishap + an empty-category abort bug, ran the FIRST live smoke test
> ($0.0009/video), and did the FIRST ground-truth eval — which scored low on a
> head-turn/finger-counting stress clip and exposed a real coverage gap (see
> "Evaluation findings" + "Open issues & decisions" below).

## What this project is

Research prototype for **pitchme** (AI public-speaking coaching). Goal: replace the expensive
full-video VLM with **MediaPipe pose detection + cheap text LLM**, plus a tiny vision call on a
handful of keyframes — cutting per-video API cost from ~$0.10–0.50 to under $0.01.

## Decisions made this session (with stakeholder input)

| Decision | Choice |
|---|---|
| Cost approach | **Option 2 — hybrid:** code-detected movement events narrated by `gpt-4.1-nano` + ONE vision call on ~8 keyframes for face/gaze |
| Relation to old 2026-06-04 plan | **Trimmed base + hybrid in one new plan.** RawEncoder, fixed_windows, raw prompt mode, `--encoder`, A/B `--compare` are dropped — do NOT build them |
| Validation | Scoring harness (recall/precision/IoU vs hand-annotated ground truth) + per-run cost tracking |
| Keyframes | 8 per video: detected-event peaks first, uniform fill second, 5 s min gap (configurable) |
| VLM model | `gpt-4.1-nano` default for BOTH calls (env `VLM_MODEL`/`LLM_MODEL` overridable) |
| VLM scope | facialExpression + eyeMovements ONLY, constrained vocab (expression: neutral/smile/frown/tense/surprised/other; gaze: camera/left/right/up/down) |
| Architecture | Parallel sidecar: two narrow API calls merged in code; movement report never hostage to VLM failure |
| Facial detector | No mouth_width row in THRESHOLDS — face comes from the VLM sidecar |

## Documents (committed on `main`, carried onto feature branch)

- Spec: `docs/superpowers/specs/2026-06-11-hybrid-vlm-keyframes-design.md` (commits f71f7f0, 02dbc60)
- Plan: `docs/superpowers/plans/2026-06-11-hybrid-vlm-keyframes.md` — **18 TDD tasks with complete code in every step** (commit ccc95e1)

## Execution state (branch `feature/hybrid-vlm-keyframes`)

Environment: venv is Python 3.13.7; dependencies installed (mediapipe 0.10.35 works
on 3.13 via universal wheel; pytest 9.0.3). Run tests from `Third Trial/` with
`& ".venv\Scripts\python.exe" -m pytest tests/ -v`.

Tasks 1–6 were done subagent-driven (earlier session). **Tasks 7–18 were done in-thread on
2026-06-16** (paste plan code → run tests → commit per task), NOT subagent-driven — the plan
ships complete code per step, so that was faster and avoided the earlier subagent-leak risk.

| Plan task | Status | Commits |
|---|---|---|
| 1. compute_global + 5 fps in extract_landmarks | ✅ done, reviewed | 2852ced + review fix 43d0ee9 |
| 2. features.py geometry helpers | ✅ done, reviewed clean | e3c37c7 |
| 3. compute_signals timeline | ✅ done, reviewed clean | fccb433 |
| 4. detect_events + THRESHOLDS | ✅ done, static review clean | 128475c |
| 5. detect_transitions | ✅ done, static review clean | bec8e1a |
| 6. detect_candidates | ✅ done, static review clean | 347ea95 |
| 7. FeatureEncoder (encoders.py) | ✅ done | 2d79e4c |
| 8. prompt.py narration rework | ✅ done | 4c849d9 |
| 9. llm_analyze analyze_movement | ✅ done | 4693014 |
| 10. keyframes.py selection | ✅ done | f3a8051 |
| 11. costs.py | ✅ done | 527757e |
| 12. vlm_analyze response mapping | ✅ done | 73f9336 |
| 13. grab_frames + analyze_keyframes | ✅ done | 2eb5a8f |
| 14. pipeline.py orchestration | ✅ done | 38aafeb |
| 15. main.py CLI rework | ✅ done | fcf51a3 |
| 16. eval.py scoring + CLI | ✅ done | 2896fc5 |
| 17. ground-truth template fixture | ✅ done | 5912f1a |
| 18. integration test + smoke | ✅ done | ff68d44 |

**All 18 tasks complete (2026-06-16).** Full suite green: **58 passed** via
`& ".venv\Scripts\python.exe" -m pytest tests/ -q`. **Live smoke test PASSED**
on the root WhatsApp clip (20s): 14 movement events + 2 eyeMovements from the
VLM, facialExpression empty (all keyframes neutral, by design). Total cost
**$0.00092** (narration $0.00069 + vlm $0.00023) — ~10× under the $0.01 target.
Smoke test exposed one bug, now fixed (commit a854c89): gpt-4.1-nano omits an
empty category and the old strict all-keys guard turned that into a hard abort;
now only a non-JSON-object response raises (`_postprocess` fills all 8 keys).
NOTE: commit SHAs for tasks 7–18 were rewritten once (history surgery, see
incident log) — the SHAs above are current/correct.

Test counts: **58 passing** as of 2026-06-16 (re-verified the Tasks 1–6 suite at 24/24 first,
then added 34 more across Tasks 7–18 incl. the 2 robustness tests from the smoke-test fix).
Breakdown: 7 extract_landmarks + 9 features + 8 detect + 2 encoders + 2 prompt + 4 llm_analyze
+ 5 keyframes + 6 costs + 7 vlm_analyze + 2 pipeline + 3 eval + 2 main + 1 integration.

## Evaluation findings (2026-06-16) — FIRST ground-truth scoring

Annotated the root WhatsApp clip from the user's manual breakdown →
`tests/fixtures/ground_truth_WhatsApp.json` (11 events: 4 headDirectionAndMovements head
turns/look-up/return in 0–7s, 7 handGestures = finger counting 7–12s + speed-bag 12–16s +
pulsing fists 16–19s). Scored the smoke-test `outputs/analysis.json` against it with
`src.eval.score` (IoU≥0.3, matched by category):

- **OVERALL: recall 0.18 (2/11), precision 0.14 (2/14), mean_iou 0.49.**
- handGestures: recall 2/7, precision 2/8 — caught the peace-sign raise (7–8s) and the
  speed-bag motion (12–16s), both well-timed; missed all finger-counting.
- headDirectionAndMovements: **recall 0/4** — missed every head movement.
- postureAndBodyChanges 4 FP, eyeMovements 2 FP (GT had none in those categories).

Three DISTINCT failure types (do not conflate):
1. **Head movements = TUNING miss (fixable).** Turns were too brief (<0.4s `min_duration`) and
   the rolling-median baseline (window 9) absorbs a *held* head pose. Tellingly, the FP posture
   events at 0.6–3.6s & 4.0–4.8s time-align with the head turns — the body rotation WAS sensed,
   just labeled `torso_twist` (posture) instead of head. Lever: lower head `min_duration`
   (0.4→0.2) and/or `threshold` in `src/detect.py` THRESHOLDS.
2. **Finger counting = ARCHITECTURAL gap (not fixable by tuning).** MediaPipe *Pose* tracks
   wrists/elbows, NOT fingers; the VLM is explicitly scoped to face/gaze only ("Do NOT comment
   on ... hands"). So finger configuration belongs to neither layer. Also keyframe sparsity:
   this 20s clip sent only 4 keyframes (2.6/8.8/14.2/19.8s) — only ONE lands in the 7–12s
   finger window, so even a hands-aware VLM would miss most fast finger transitions.
3. **Timing fragmentation + the float-boundary bug** (below) split/clipped the 12–19s flurry,
   dragging precision down (e.g. pulsing fists landed at 19.2–20.2s, just past the GT 19s end).

Verdict given to user: this clip is near worst-case (dominated by head movement + finger
counting, the two weak spots); 18% is not representative of a normal speaking video. Where the
pipeline CAN see (gross arm gestures) it scored well-timed hits.

## Open issues & decisions (as of 2026-06-16)

- **[BUG, unfixed] float boundary in `detect_events`.** `(end - start) >= min_duration` on
  rounded-but-float timestamps drops events sitting exactly on the duration floor (e.g. a head_yaw
  span 2.4→2.8 = 0.39999… < 0.4). Fix: round the duration or add a tiny epsilon.
- **[TUNING, pending user OK] head thresholds.** Offered to lower head `min_duration`/`threshold`
  and re-score; user has not yet said go.
- **[DESIGN DECISION, OPEN] finger-level / hand-shape coverage.** User asked why finger gestures
  weren't delegated to the VLM (the original "let the VLM do what MediaPipe can't" idea). Answer:
  VLM was deliberately scoped to face+gaze ONLY for cost. Options presented, user to choose:
  (A) widen VLM remit to hands + denser keyframes — modest $, but loses the MediaPipe grounding
  firewall for hand events; (B) add MediaPipe **Hands** model — free finger landmarks, keeps
  grounding, more engineering (most faithful to the cost-cutting philosophy); (C) declare
  finger-level out of scope (public-speaking coaching cares about gross gestures). No code written
  for this yet — needs a scope decision first.

## Incident log

- One review subagent (Tasks 4–6, first attempt) returned output from an unrelated context and
  created a foreign `Third Trial/.claude/settings.json` (npm/Firebase allowlist rules — wrong
  project). Its output was discarded, the file deleted, repo verified clean, and the review was
  re-run with a fresh subagent, which passed everything statically.
- User's own pre-existing working-tree changes (modified `PRD.md`, untracked WhatsApp video at repo
  root) are intentionally untouched and uncommitted.
- (2026-06-16) The Task 7 commit accidentally swept the user's three pre-STAGED files
  (`Third Trial/MEMORY.md`, `Third Trial/PRD.md` edit, root WhatsApp video) into it — cause was
  `git add <task files> && git commit` with a bare `git commit` committing the whole pre-staged
  index. Fixed with `git filter-branch` over `347ea95..HEAD` (dropped MEMORY.md + video, reset
  PRD.md to its original blob `f1af041`); files restored from backup and re-staged byte-for-byte
  (md5-verified), `refs/original` cleaned. Tasks 7–18 commit SHAs all changed as a result.
  LESSON: when other files are already staged, commit with an explicit pathspec
  (`git commit -- <files>`), never a bare `git commit`.

## Next steps (pick up here)

Build + first smoke + first eval are DONE. Branch `feature/hybrid-vlm-keyframes` is unpushed;
not yet merged to `main`. Candidate next actions (none started):
1. Decide the finger/hand-coverage question (A/B/C above) before any new code.
2. If approved: fix the float-boundary bug + lower head thresholds, then re-run
   `python -m src.main "../WhatsApp Video 2026-06-04 at 9.35.55 PM.mp4" --debug` and re-score
   against `tests/fixtures/ground_truth_WhatsApp.json` to confirm head recall improves.
3. When stable: finish the branch (merge/PR) via superpowers:finishing-a-development-branch.

Run reference: full pipeline = `python -m src.main "<video>" --debug` (writes outputs/analysis.json
+ outputs/costs.json, ~$0.0009/20s clip). Scoring uses `src.eval.score(analysis, gt)`; the eval
CLI `python -m src.eval <video> <gt.json>` RE-RUNS the pipeline (costs API) — to score saved
output without paying again, call `score()` on `outputs/analysis.json` directly.
