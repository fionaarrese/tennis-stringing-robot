# Project Presentation Summary: Robotic Tennis-Racket Stringing (Simulation)

## 1. Research objective
Can a Franka Panda robot, working with a real stringing machine's clamps, string a tennis racket with **one continuous flexible string**, as a human stringer does? And can two Pandas tie the tennis **tie-off knot** (half hitch / Parnell) at the end?

The whole study is in MuJoCo simulation, with physics-validated steps and per-step safety monitoring.

## 2. System architecture (one slide)
- **Scene.**
  - Franka Panda (MuJoCo Menagerie) with project-designed slim V-groove fingertips.
  - Reconstructed 16×19 racket (70 holes, generated hole axes and collision pieces).
  - Simplified Tecnifibre TF7000 with two clamps on independent rails.
  - 3.3 m string of 682 capsules.
- **Pipeline per step:**
  1. plan on the live state (IK, collisions with racket, machine and clamps, the string as an obstacle);
  2. execute in physics at 0.5 ms;
  3. monitor every step (overlap ≤ 0.625 mm, slip ≤ 1 mm, robot on loose string ≤ 1 N, no robot–solid contact);
  4. validate the step (`validation.py`);
  5. save a checkpoint and 30 fps frames;
  6. resume the next step from the checkpoint.
- **Replay:** `replay_viewer.py` and the video renderers only re-pose recorded states (`mj_forward`). Nothing is re-simulated for presentation.

## 3. Main technical contributions
1. **Robot + machine clamp coordination.** Clamp A as a "tip holder" while the robot feeds; clamp B secures the string division; a validated **clamp-role exchange** frees a clamp for the second side.
2. **Continuous-string division.** 965 mm fed through one hole in 7 planned strokes, landing the division point within 0.4 mm of target.
3. **String-aware grasping.** String-tracking grasp (V-grooves aligned to the measured string direction), adaptive sideways pull lines, planner-checked wide release, reach-based settling, and pre-settling of long loops.
4. **Contact stabilization (Setting A).** Finger–string damping ratio 2.0 removed grip chatter (±0.13 mm at about 250 Hz → 0.0001 mm). On the same stroke, slip fell from 1.37 mm (failed) to 0.01 mm.
5. **Single moving reserve loop.** Spare string is transferred from main to main ("next hole first" plus a reserve-loop transfer).
6. **Knot-scale physics.** Elastic–perfectly-plastic string hinges, 1.5 mm pieces and an experimental grommet. **Dual-Panda handoff** without springback.

## 4. Validated vertical-stringing results

| Result | Value |
|---|---|
| String division (step L) | **965.0 / 965 mm**, 7 strokes, slip ≤ 0.19 mm per stroke, max pull ≤ 3.01 N |
| Side A / side B | **1,635.4 mm / 1,664.6 mm** (target 1,635.0 mm) |
| Clamp B holding the division | 27.9 N, **0.00 mm** drift in 3 s |
| M07 | threaded, **partially seated** (residual loop 71.7 mm, stable) |
| Reserve-loop transfer | old loop reduced to 102 mm in 5 validated strokes |
| M06 | threaded (end A out of M06-throat) |
| Clamp-role exchange | division moved ≤ 1 mm |
| End-B preparation | **human-assisted** (virtual hand ≤ 0.3 N on 5 pieces) |
| M09 | threaded autonomously after the assisted start; head loop 1,255 mm |
| **Threaded mains** | **M08, M07 (partial), M06, M09: none tensioned** |
| Not completed | M05 (end springs back), M10 (loop wraps the throat arm), remaining mains, crosses, tensioning |

## 5. Knot research results

| Experiment | Result | Who formed the knot |
|---|---|---|
| Single Panda, push + regrasp | reachable, but the released tip **springs back ≈ 60 mm** | – (failed) |
| Refined physics + grommet: half hitch, double half hitch, Parnell | all **retained 20 N** | **placed by hand** (physics validation) |
| Dual-Panda push + handoff | handoff with tip motion **0.04 mm**; guided pull **122 mm** at ≤ 6 N | robots (crossing only, no knot) |
| **Assisted Parnell at official 5H** | Panda 2 tightened **2 → 4 → 6 N** (slip ≤ 0.27 mm), released, **stable**; **5 N held (1.34 mm), 10 N held (1.58 mm), 20 N FAILED (41 mm slip)** | **loose knot placed by hand, tightened by robot** |
| Autonomous half hitch (ongoing) | robots form the under-anchor crossing; pull-through best S **216 mm** (target ≤ 50); tray lowered → one clean feed cycle, no springback | not achieved |

**Say clearly:** no knot has been *formed* by the robots yet. The tightened Parnell was initialized by hand.

## 6. Important quantitative measurements (quick reference)
- Simulation: 0.5 ms timestep; 682 × 5 mm string pieces; 2,961 position coordinates (nq) in the main scene.
- Safety limits:
  - overlap 0.625 mm;
  - slip 1 mm;
  - pull 4 N (stringing);
  - robot on loose string 1 N;
  - clamp tip motion 1.5 mm.
- Division accuracy: +0.4 mm on 1,635 mm. Clamp-B drift: 0.00 mm.
- Setting A: chatter amplitude reduced by more than 1,000×.
- Knot: plastic moment M_p 0.0358 N·m (estimate); grommet bore Ø2.2 mm (estimate).
- Assisted Parnell: 6 N robot tightening; holds 10 N; fails at 20 N.

## 7. Challenges and limitations
- **Long free loops.** They swing for a long time (mass-scaled string) and need settling waits and pre-settling.
- **Springback.** A partly inserted or released string end recoils. This blocks M05 and the single-Panda knot.
- **Workspace.** One Panda plus the machine posts, pads and clamps leave little room at the throat (M10) and at the tie-off. The second Panda solves the handoff, but the loop near the frame wall is still hard to grasp.
- **Estimated parameters.** Grommet, edge rounding, plastic bending and contact tuning are estimates. The racket is a reconstruction. Everything is simulation only, with no hardware.
- **Not done.** Tensioning, cross strings and the remaining mains.

## 8. Future work
1. Autonomous knot: a wall-strand grasp primitive, a shorter tail, then the tuck and a robot-formed Parnell.
2. M05 and M10, then the outer mains.
3. Cross-string weaving (turntable and gripper studies exist, planner only).
4. String tensioning (tension head plus clamp sequence).
5. Measured string and grommet properties; real-time inertia; hardware experiments.

## 9. Recommended videos and screenshots

| Video | Exact path | Duration | Shows | Use in talk? |
|---|---|---|---|---|
| `final_mains_demo.mp4` | `research_videos/final_mains_demo/final_mains_demo.mp4` | **3:05.5** (1920×1080, 193 MB) | Whole main-stringing story: first threading, division, clamp B, M07, reserve transfer, M06, clamp exchange, assisted end B, M09, M05/M10 diagnostics, status labels on every segment | **Yes, main demo.** Play 0:00–2:20 or pick segments |
| `parnell_final_demo.mp4` | `research_videos/knot_final_assisted/parnell_final_demo.mp4` | **0:57.5** (1920×1080, 11 MB) | Hand-placed loose Parnell (labelled HUMAN-ASSISTED), Panda 2 tightening, release, 5/10/20 N diagnostic loads | **Yes, knot result** (state the human initialization) |
| `dual_panda_knot_demo.mp4` | `research_videos/knot_dual_panda_short/dual_panda_knot_demo.mp4` | **1:08.3** (1920×1080, 19 MB) | Dual-Panda push, handoff without springback, guided pull-through; ends in a safety stop; no knot | **Yes, short** (handoff segment ≈ 0:38–0:56) |
| `dual_handoff_diagnostic.mp4` | `research_videos/knot_dual_panda/dual_handoff_diagnostic.mp4` | **0:38.1** (1280×480, 3 MB) | Diagnostic split view of the first validated handoff (H0–H6) | Backup / Q&A only |

**Screenshots** (in the repository):
- `research_videos/final_mains_demo/screenshots/shot_1_division_clamp_B_closed.png`
- `research_videos/final_mains_demo/screenshots/shot_2_M07_reserve_transfer.png`
- `research_videos/final_mains_demo/screenshots/shot_3_M06_threaded.png`
- `research_videos/final_mains_demo/screenshots/shot_4_clamp_role_exchange.png`
- `research_videos/final_mains_demo/screenshots/shot_5_assisted_end_B_init.png`
- `research_videos/final_mains_demo/screenshots/shot_6_M09_threaded.png`
- `research_videos/knot_final_assisted/screenshots/R2_end.png` (tightening)
- `research_videos/knot_final_assisted/screenshots/R4_end.png` (released, stable)
- `research_videos/knot_final_assisted/screenshots/V_end.png` (load test)

## 10. Suggested demonstration order (≈ 15 min)
1. Problem and objective (1 min): photo-style screenshot of the scene.
2. System architecture (2 min): the pipeline slide (§2).
3. **Live or recorded replay:** `.venv\Scripts\python.exe six_mains\replay_viewer.py --step L6` (division stroke), then Page Down to LC (clamp B closes). About 1 min. This shows the results are recorded physics states.
4. **`final_mains_demo.mp4`** (2–3 min) with the results table (§4).
5. Contributions and quantitative results (2 min): Setting A chatter, division accuracy, clamp exchange.
6. Knot research (3 min): the springback problem, then the two-Panda handoff (`dual_panda_knot_demo.mp4`, handoff segment), then **`parnell_final_demo.mp4`**, stating that it was human-initialized and robot-tightened, holds 10 N and fails at 20 N.
7. Limitations and future work (2 min): §7 and §8. Be explicit that no tensioning was done, the racket is not fully strung, and no robot-formed knot exists yet.
8. Q&A backup: `dual_handoff_diagnostic.mp4`, `HANGING_START_RESULTS.md`, `PROJECT_FILE_AUDIT.md`.

## 11. Source files to understand before presenting

| File | What to be able to explain |
|---|---|
| `six_mains/step_L_test.py` | The string division: stroke planning, string-tracking grasp, release, settling, clamp B closing (LC) |
| `six_mains/validation.py` | Task-based validation rules and reach-based settling |
| `four_mains/fc_run.py` | The physics runner: per-step monitor, save/load checkpoints, recordings, grasp/release primitives |
| `four_mains/scene_fc.py` | How the scene is assembled: racket, TF7000, Panda, string, hole frames |
| `main_string/ms_core.py` | Damped-least-squares IK and the collision-aware planner |
| `two_mains/string_model.py` | The capsule-chain string: stiffness EI/l, damping, sub-chain welds |
| `stringing_machine/tf7000_two_rails.py` | The TF7000 clamps on two rails and how they are actuated |
| `six_mains/reserve_loop.py`, `nhf_test.py` | Next-hole-first and the reserve-loop transfer |
| `six_mains/side_b_run.py` | Clamp-role exchange |
| `six_mains/replay_viewer.py` | How recorded states are replayed without simulation |
| `six_mains/experimental/knot_physics_refined/kpr_model.py` | Plastic-hinge string model for knots |
| `six_mains/experimental/knot_dual_panda/kdp_core.py` | Dual-Panda scene, planner and per-step monitor (Panda–Panda contact stop) |
| `six_mains/experimental/knot_final_assisted/kfa_robot.py` | Robot tightening, release and diagnostic load test of the assisted Parnell |
