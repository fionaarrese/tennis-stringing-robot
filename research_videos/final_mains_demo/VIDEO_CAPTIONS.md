# final_mains_demo.mp4: captions and sources

Rendered only from recorded MuJoCo states (`mj_forward` on saved joint positions). Nothing is re-simulated or animated.
- Recordings hold 30 frames per simulated second. A segment's speed-up `xN` keeps every N-th frame, and each segment ends with a 1 s hold.
- Every frame shows the segment's status badge, its source and the simulated time.
- Layout: left, a close-up of the active hole; right, the string bed from above. Clamp A is orange and clamp B green, each labelled. The string is magenta.

| # | Part | Status | Speed | Source | Caption (shortened) |
|---|---|---|---|---|---|
| 0 | Title card | INFO | — | — | Goal, setup, and the meaning of the status labels |
| 1 | Setup and first threading | VALIDATED | ×24 | `results/six_recording_pull_through.npz` (t 1.9–89.1 s) | first end threaded through M08 |
| 2 | Division: both ends threaded | VALIDATED | ×24 | `results/six_recording_transition_A11.npz` (t 89.2–225.7 s) | both ends into the head; the clamps take over |
| 2 | Division: end B released, clamp B moves | VALIDATED | ×10 | `checkpoints/step_L` K1A–K1C | — |
| 2 | Division: L2–L7 pulling strokes | VALIDATED | ×14 | `checkpoints/step_L` L2–L7 | six strokes bring the division point to M08 |
| 2 | Division: clamp B closes at M08 | VALIDATED | ×3 | `checkpoints/step_L` LC | side A 1.635 m, side B 1.665 m |
| 3 | Side A: M07 threaded | VALIDATED | ×12 | `checkpoints/m07` M1–M4 | A12–A14 |
| 3 | Side A: next hole first, into M06-head | VALIDATED | ×10 | `checkpoints/nhf` Q1–N5 | long lead, carry, clamp A to M06 |
| 3 | Side A: reserve-loop transfer | VALIDATED | ×14 / ×18 | `checkpoints/nhf` T01, `nhf_transfer` T02–T06 | old loop down to 102 mm |
| 3 | Side A: M07 take-up | VALIDATED (partially seated) | ×6 | `checkpoints/nhf_takeup` T07, TC | residual loop 71.7 mm, not tensioned |
| 3 | Side A: M06 threaded | VALIDATED | ×12 | `checkpoints/m06` G1–G3 | end A out of M06-throat |
| 3 | Side A: M05 | DIAGNOSTIC (NOT COMPLETED) | ×6 | `checkpoints/m06` G4a, G4c, G5a (branch from after_G3) | the push (G5b) failed: the end springs back |
| 4 | Clamp-role exchange | VALIDATED | ×3 | `checkpoints/side_b` X1–X3 (from after_G3) | clamp A takes the division; clamp B is free |
| 5 | End B prepared at M09 | **ASSISTED** | ×12 | `checkpoints/side_b_manual` I1 | virtual hand (≤ 0.3 N on 5 pieces), not the Panda |
| 6 | M09: grasp, clamp B, regrasp | VALIDATED | ×6 | `side_b_manual` S9A–S9C | — |
| 6 | M09 threaded | VALIDATED | ×12 | `side_b_manual` S9D, S9E | not tensioned |
| 6 | M10 preparation (branch 1) | DIAGNOSTIC | ×14 | `side_b_manual` T10A/T10R/T10B_branch1 | axis pull, 75 mm-lead grasp, reverse clamp swap |
| 6 | M10 tilted insertion and clamp-A handoff | DIAGNOSTIC | ×5 | `side_b_m10` T10M–T10E | works, but the carry wrapped the tail round the left throat arm |
| 6 | Corrected routing: rising pull | DIAGNOSTIC (M10 NOT COMPLETED) | ×16 | `side_b_m10r` T10A_up9 | tail above the handle and arms, but too low to grasp |
| 7 | Result card | INFO | — | `final_status.json` | four threaded mains, none tensioned |
| 7 | Limitations and next steps | INFO | — | `final_status.json` | M05, M10, tensioning |

**Branches.** Side B starts from `m06/after_G3`, its validated starting point. The M05 attempts (G4a–G5a) and the M10 experiments are separate branches, each shown with its own source label. They are never presented as one continuous run.

**Not shown.** Failed attempts with no saved recording: T10G pulls, T10U unwrap tries, the T10A′ 9° mid-pivot and 14° tries, and the T10K hold-and-lift. Each was stopped by a monitor and saved nothing; they are listed in `DEMO_SUMMARY.md`.
