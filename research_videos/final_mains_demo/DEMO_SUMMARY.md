# Final mains demonstration: summary (2026-11-26)

**Video:** `research_videos/final_mains_demo/final_mains_demo.mp4` (1920×1080, 30 fps, **3 min 05.5 s**, 5566 frames, 201 MB; full decode verified). Slide images are in `screenshots/` and the per-segment captions in `VIDEO_CAPTIONS.md`.

**Setup:** Franka Panda, Tecnifibre TF7000 (two clamps on one rail) and a racket, in MuJoCo. The string is 3.3 m long (682 × 5 mm pieces), with Setting A fingertip contact. Physics, timestep, hardware and every safety limit are unchanged throughout.

## Mains status
| Main | Status | Evidence (checkpoint) |
|---|---|---|
| M08 (centre) | **THREADED**: the division point; clamp B closed at M08 (LC), held by clamp A since the exchange; not tensioned | `step_L/after_LC`, `side_b/after_X3` |
| M07 | **THREADED, PARTIALLY SEATED**: residual loop 71.7 mm (stable); not tensioned | `nhf_takeup/after_M07_partially_seated` (TC) |
| M06 | **THREADED**: end A pushed out of M06-throat (G3); not tensioned | `m06/after_G3` |
| M05 | **NOT COMPLETED**: carried to M05-throat (G5a), but the partly inserted end springs back out when released (G5b) | `m06/after_G5a` (diagnostic) |
| M09 | **THREADED**: autonomous S9A–S9E after the assisted end-B start; head loop 1255 mm; not tensioned | `side_b_manual/after_S9E` |
| M10 | **NOT COMPLETED**: see below | diagnostic branches only |

**Threaded mains: M06, M07, M08, M09 (four). None is tensioned.**

## Manual / assisted interventions
- **One:** the end-B initialization I1 (`side_b_manual/manual_end_B_initialization.pkl`).
  - A virtual hand applied an external force (≤ 0.3 N per piece) to end B's first 5 pieces only, drawing end B from the floor into M09-head along a planner-checked path.
  - Everything else moved by physics alone.
- Every other step shown is the autonomous Panda and the TF7000 clamps.

## Clamp-role exchange (X1–X3, validated)
- Starting from `m06/after_G3`, clamp A left M06 and closed on M08, 80 mm inside the head, next to clamp B. Clamp B then opened and lowered.
- Clamp A holds the division alone; the division moved ≤ 1 mm and side A did not move.
- For M10 the roles were swapped back (T10B, validated in branch 1): clamp B to M08 30 mm in, clamp A to M10-throat. The clamps cannot pass each other on the shared rail.

## String budget and residual loops (at `after_S9E`)
- Side A 1.635 m and side B 1.665 m (division at 1.635 m from end A).
- M08–M09 head loop: 1255 mm. M10 + M11 need about 750 mm, so length is not a limit.
- Side A residual M08–M07 loop: 71.7 mm. M06 → M05 is unfinished.

## M05 and M10 limitations
**M05.** The tilted entry (8–10°) and the carry work. The end springs out of M05-throat when released partly inserted. The no-hardware variants failed (longer loop, longer grasp, clamp inside, single stroke); a passive retainer would be new hardware.

**M10, 2026-11-26.** Every listed attempt stopped safely with no robot contact.
1. **12° entry: infeasible.** It cuts the channel top, and the tip would end below clamp A's jaws.
2. **9° down / 2.5° sideways: works** (`side_b_m10/after_T10E`, diagnostic).
   - Carry, pivot aim (0.29 mm), one guarded push (tip 16.2 mm past clamp A; force ≤ 0.53 N; slip 0 mm; overlap 0.148 mm), clamp A closes before the release (28.7 N, no springback).
   - **But** the carry wrapped the M09–M10 loop round the left throat arm. Pulling across M10 then dragged it onto the TF7000 throat lip (0.639 / 0.626 mm). Unwrapping failed (up to 0.705 mm).
3. **Monitor fix.** String–frame and string–machine overlap are now checked at every physics step. Verified by replaying the recorded failure: it stops at t = 1574.5205 s instead of running on.
4. **Topology-checked carry search:** about 216 routes from `after_T10B_branch1`, none safe. The hand is hooked under the handle.
5. **Rising-pull T10A′:** tail above the handle and both arms (`side_b_m10r/after_T10A_up9`, `after_T10A_up12`, validated steps).
   - The released tail settles at about 5–6°, only 1–8 mm above the handle. No grasp at any lead from 25 to 130 mm.
   - 14° overloaded clamp B's jaw (0.632 mm).
6. **Hold-and-lift (T10K):** lift, roll 75°, release onto the lower finger, open slide.
   - Planner-feasible end to end (grasp point 46.6 mm above the handle; carry topology ≥ 6.1 mm).
   - **Physics:** the free end was pressed onto the grip during the slide (0.661 mm). The per-step monitor stopped it at t = 1466.42 s and nothing was saved.
   - Stopped as instructed (no physically equivalent reruns).

**Next options:** a regrasp that never lets the tail rest on the handle (e.g. a short-lead tilted grasp plus a multi-stroke insertion, not validated at M10); or a decision on light monitored fingertip contact or a passive guide. Then the M10 reserve transfer, M11 and tensioning.

## Sources
- `six_mains/results/six_recording_pull_through.npz`, `six_recording_transition_A11.npz`.
- `six_mains/checkpoints/`:
  - `step_L/` (K1A–LC);
  - `m07/` (M1–M4);
  - `nhf/` (Q1–T01), `nhf_transfer/` (T02–T06), `nhf_takeup/` (T07, TC);
  - `m06/` (G1–G3; G4a, G4c, G5a diagnostic);
  - `side_b/` (X1–X3);
  - `side_b_manual/` (I1, S9A–S9E, T10A/T10R/T10B_branch1);
  - `side_b_m10/` (T10M–T10E);
  - `side_b_m10r/` (T10A_up9, T10A_up12).
- Replay: `six_mains/replay_viewer.py`, groups Division, M07, NextHole, Transfer, TakeUp, SideB-*.

## Runtime
- **Physics this session:** T10K, 29 min (stopped).
- **Planners:** about 20 min.
- **Video:** about 1.5 h wall time in total, plus one part re-rendered after a caption-fit fix (logs: `render_console.txt`, `render_console_fix.txt`). It ran as one process per part, never at the same time as physics. The renderer is `make_final_demo.py`, driven by `render.sh`.
