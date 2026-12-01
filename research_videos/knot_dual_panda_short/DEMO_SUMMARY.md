# Dual-Panda tennis tie-off: short free tail. **PARTIAL — NO KNOT COMPLETED**

**Video:** `dual_panda_knot_demo.mp4`
- 1920×1080, 30 fps, 2048 frames, 68.3 s; decoded completely.
- Rendered only from the recorded MuJoCo states of ONE continuous physics run (`_s1`), one state every 33.5 ms.
- Renderer: `six_mains/experimental/knot_dual_panda/kdp_demo_video.py`.
- Recording: `six_mains/checkpoints/knot_dual_panda_short/states_s1.pkl`.

## Setup
- Two Franka Pandas with the existing slim V-groove fingers. Panda 1 is the original robot; Panda 2 stands at (0.35, 0.10) m on a 0.70 m pedestal, on the +x side.
- Refined elastic-plastic string and the experimental grommet; tie-off at C15−y, outside the frame.
- Free tail 287 mm: the shortest length the push geometry allows.
- **ASSISTED INITIALIZATION:** the tail is pre-formed by the experimenter as a stress-free loop above the passage, between Panda 2's open fingers. Everything after that is robot motion under the per-physics-step safety monitor.

## Segments
| Time (approx.) | Content | Label |
|---|---|---|
| 0–6 s | title card | – |
| 6–35 s | full run at 1× | ASSISTED INITIALIZATION, then VALIDATED per stage |
| ~35 s | Panda 2 opens its guide | FAILED (safety stop), last frame frozen 3 s |
| ~38–45 s | handoff close-up, 0.5× replay (frames repeated) | REPLAY 0.5× (VALIDATED) |
| ~45–56 s | pull-through close-up, 1× replay | REPLAY 1× (VALIDATED) |
| 56–68 s | result card | – |

## Validated stages (run `_s1`)
1. Panda 2 grasps the tail: 38.5 / 39.6 N.
2. Panda 2 pushes the tip 60 mm under the anchor; string on hand 0.51 N.
3. Panda 1 grasps the emerging tip below the frame: 39.0 / 39.2 N; Panda–Panda clearance 5.5 mm.
4. Handoff: Panda 2 eases to a sliding guide only after Panda 1 holds. Tip moved 0.04 mm (no springback).
5. Guided pull-through: the strand from the grommet mouth to the passage went from 227 to 105 mm (122 mm pulled) at ≤ 6 N.
   - slip ≤ 0.033 mm;
   - frame overlap ≤ 0.29 mm;
   - string–string overlap ≤ 0.084 mm.

## Not reached
- Releasing Panda 2's guide: the strand presses the opening finger at 1.05 N, over the 1 N limit (safety stop).
- No half hitch, no Parnell or double half hitch, no tightening, no load test.

## Screenshots (`screenshots/`)
- `H0_end` … `H4_end`, each with a `_closeup` version: the end of each validated stage.
- `H5_failed_stop`: the stopped guide release.

## Checkpoints (`six_mains/checkpoints/knot_dual_panda_short/`)
- `stage_00_initial_setup_recorded_state`.
- `stage_01_grasp` through `stage_05_pull_through_partial_guided`, copies of `dual_s1_after_H0`…`H4`.
- Failed attempts are kept only as `*_at_stop` files.
