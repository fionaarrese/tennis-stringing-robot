# Experimental results

All values come from MuJoCo simulation runs validated by the per-step monitor (see `docs/methodology.md`).
"Assisted" marks an external intervention that set up a starting state.

## 1. Four-main robotic stringing

### 1.1 Validated sequence

| # | Stage | Result | Checkpoint |
|---|---|---|---|
| 1 | Initial threading from a hanging string: end A through M08, carried to M07-throat, held by clamp A; end B in M09-head | validated | `transition/after_A11` |
| 2 | String division: 965 mm through M08 in 7 planned strokes (L2–L7) | 965.0 / 965 mm; side A 1,635.4 mm (target 1,635.0), side B 1,664.6 mm; slip ≤ 0.19 mm per stroke; pull ≤ 3.01 N | `step_L/after_L7` |
| 3 | Midpoint clamping: clamp B closes on M08, Panda releases | clamp force 27.9 N; **0.00 mm** drift in 3 s | `step_L/after_LC` |
| 4 | M07 threaded with end A | validated | `m07/after_M4` |
| 5 | M07 → M06 "next hole first", reserve-loop transfer (5 strokes) and take-up | old loop reduced to 102 mm; **M07 partially seated**, residual loop 71.7 mm, stable | `nhf_takeup/after_TC` |
| 6 | M06 threaded (end A out of M06-throat) | validated | `m06/after_G3` |
| 7 | Clamp-role exchange: clamp A takes the division from clamp B | division moved ≤ 1 mm | `side_b/after_X3` |
| 8 | End-B preparation into M09-head | **assisted**: virtual hand ≤ 0.3 N on 5 pieces | `side_b_manual/after_I1` |
| 9 | M09 threaded by the Panda (S9A–S9E) | head loop 1,255 mm | `side_b_manual/after_S9E` |

Threaded mains: **M08, M07 (partially seated), M06, M09**. No main is tensioned.

### 1.2 Clamp coordination
Clamp A acts as a tip holder during feeding. Clamp B secures the division at M08 (27.9 N, no drift). A validated
clamp-role exchange transfers the division to clamp A (≤ 1 mm motion) so clamp B can serve side B. Clamp geometry and
motion are planner-checked against the racket and the live string.

### 1.3 Contact and grip
- Finger–string contact Setting A (damping ratio 2.0) reduced grip chatter from ±0.13 mm (≈250 Hz) to 0.0001 mm. On the
  same stroke, slip fell from 1.37 mm (failure) to 0.01 mm.
- Division strokes: slip ≤ 0.19 mm per stroke against the 1 mm limit.

### 1.4 Springback and workspace clearance (unresolved stages)
- **Springback, M05.** One hold can insert the end only 5–14 mm into M05-throat; clamp A needs it 38.7 mm past the entry.
  After release the partly inserted end sprang out within 0.6 s (+5.0 → −120 mm). The cause is the bending energy stored in
  the curled U loop between M06-throat and M05-throat.
- **Workspace clearance at the throat.** With the residual loop in place, the best planner gap was 3.7 mm for the M06 grasp
  (G4) and at most 8.7 mm for M05 entry poses (8–10° toward the centre), against the 10 mm planner margin. The real clearance
  was ≥ 5 mm in both cases (no actual contact).
- **M10.** A tilted insertion (9° down) and the clamp-A handoff worked in a diagnostic branch. Carrying the string across
  wrapped the loop under the throat arm; the routing fixes tried were blocked. The recordings are included in the replay as
  labelled experimental steps.

### 1.5 Not completed
M05, M10 and the remaining mains; cross strings; string tensioning.

## 2. Bimanual overhand knot (selected experiment `kbg_c3`, video 21d)

### 2.1 Motivation for a second robot
With one Panda, the tip can be pushed through a passage and regrasped, but the released tip springs back about 60 mm out of
the passage. A second Panda holds the receiving side so that neither hand has to let go of a strand under spring load.

### 2.2 Stage results (recorded chain shown in video 21d)

| Stage (run) | Result |
|---|---|
| Assisted open-loop initialization (`kbc_d1`, I0) | **assisted**: open, unthreaded 80 mm loop and open grippers placed by hand; knot determinant 1 |
| Robotic tip passage (`kbc_d1`, K1–K3) | Panda 2 pushes the tail 220 mm; tip 78 mm past the loop plane; determinant 1 → 3 |
| Correct-side handoff (`kbe_f2`, `kbe_g7`) | Panda 1 grasps piece 600 beyond threading index 581 (35 / 36 N). Panda 2 releases with 12 mm/finger opening after a 90° wrist roll of Panda 1 (open-hand peak 0.40 N); diagnostic 20 mm pull → 13.5 mm drawn **through** the loop |
| Cooperative pull-through (`kbe_g9`, `kbe_h3`) | Panda 2 pinches the crossing at the hole; ≈210 mm drawn through, the hook passes the loop; knot extent 191 → 124 mm; knot 8 mm from the hole |
| Independent standing-part grasp (`kbe_j1`, `kbe_j2`) | Panda 2 touches only standing pieces 85–88 (30.1 / 28.5 N); load / unload test slip 0.03 / 0.44 mm; knot 74 mm, 21–24 mm from the hole |
| Loop-strand knot stop (`kbg_c2`) | live tail/loop crossing at loop piece 146; Panda 2 releases the standing part (open-hand peak 0.30 N) and grasps the loop strand: finger contacts on pieces **146–150 only**, 38.6 / 39.6 N |
| Validation (`kbg_c3`, K5v) | contact check + load / unload test: slip 0.02 mm, determinant 3 |
| Active positioning (`kbg_c3`, GP 0–45 mm) | knot centre **63 → 20 mm** from the hole; nearest knot strand 24.6 → 4.6 mm; hole–core arc 28.5 → 22.5 mm; Panda 2 load 0.3 → 1.7 N; slips ≤ 0.44 / 0.02 mm |
| Pull-through near the frame (`kbg_c3`, K5 strokes 1–10) | strokes 1–6: slack take-up, centre 12.7–21 mm from the hole; strokes 7–10: knot extent 72 → 39 mm, centre 29–39 mm |
| Bimanual tightening (`kbg_c3`, K7 2 / 4 / 6 N steps) | knot extent 34.5 → 31.8 → **30.0 mm**; centre 44 → 51 → **51 mm** from the hole; hole–core arc 46.5–51 mm; actual pull Panda 1 1.43 → **2.14 N**, Panda 2 1.05 → **0.63 N**; slip ≤ 0.52 / 0.28 mm; determinant 3 |

Monitor over `kbg_c3`: Panda–Panda contact 0; racket overlap ≤ 0.565 mm; machine overlap 0.031 mm; string–string
overlap ≤ 0.161 mm. Open-gripper contact stayed within the documented experimental 1.5 N setting until the release attempt.

### 2.3 Effect of single-strand loop control
In an earlier run of the same chain, Panda 2 held the standing part below the knot. There, the crossing slid along the
loop toward the pulling robot: the string length from the hole to the knot grew from 27 to 218 mm, and the 24.5 mm knot
ended about 201 mm from the hole. Grasping the loop strand beyond the crossing kept the hole–core arc at 22.5–51 mm and the
tightest knot centre at about 51 mm from the hole.

| Measure | Standing-part grip (earlier run) | Loop-strand grip (`kbg_c3`) |
|---|---|---|
| Hole → knot-core arc | 27 → 218 mm | 28.5 → 46.5 mm |
| Knot extent at the tightest state | 24.5 mm | 30.0 mm |
| Knot-centre distance at the tightest state | 201 mm | 51 mm |
| Actual pull Panda 1 / Panda 2 | 3.44 / 3.78 N | 2.14 / 0.63 N |

### 2.4 Release (not validated)
After the 6 N step, Panda 2 was opened first. The loop strand it held sprang against its open fingers at 1.83 N, above the
experimental 1.5 N limit, and the run stopped. **Release of both robots and post-release stability were not validated**
in this experiment, and no holding-load test was performed. Video 21d ends at the validated 6 N state.

### 2.5 Checkpoints
`six_mains/checkpoints/knot_simple_overhand/`: chain inputs `kbc_d1_STOPPED_after_K2`, `kbe_K4a_loop_released`,
`kbe_f2_K4b_…`, `kbe_g7_K4_handoff_done`, `kbe_g9_K5a_both_holding`, `kbe_h3_K5_stroke09_validated`,
`kbe_j1_STOPPED_after_…`, `kbe_j2_K5s_independent_standing_grasp`, `kbg_c2_STOPPED_after_…`; selected run
`kbg_c3_GC_loop_stop_validated`, `kbg_c3_GP_05mm … _45mm`, `kbg_c3_K5_stroke01 … 09_validated`, `kbg_c3_K5_pulled_through`,
`kbg_c3_K7_2N / 4N / 6N`; recordings `states_*.pkl`. The `STOPPED_after_…` names come from the runner and mark the end state
of a run. In this chain they are resume points, not safety stops.
