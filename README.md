# Robotic Tennis-Racket Stringing in Simulation

Research on autonomous tennis-racket stringing with Franka Emika Panda robots in **MuJoCo**. The scene is a reconstructed 16×19 racket mounted on a simulated **Tecnifibre TF7000** stringing machine. A single continuous, flexible string is threaded through the racket's main (vertical) holes. The TF7000's two clamps are coordinated with the robot. A second research line studies **tie-off knots** with two Pandas.

> **Status (December 2026).** This is ongoing simulation research.
> - Four main strings are threaded: **M08, M07, M06 and M09**. M07 is only partially seated.
> - **No string has been tensioned, and the racket is not fully strung.**
> - The only knot that holds was **placed by a human** and **tightened by a robot**.
> - The autonomous knot experiments have not yet formed a knot.
>
> Everything is simulated; there has been no hardware validation.

<p align="center">
  <img src="research_videos/final_mains_demo/screenshots/shot_1_division_clamp_B_closed.png" width="48%">
  <img src="research_videos/final_mains_demo/screenshots/shot_6_M09_threaded.png" width="48%">
</p>

### Who did what

| Label | Meaning | Items |
|---|---|---|
| **AUTONOMOUS, validated** | Robot and machine clamps only, physics-validated with the per-step safety monitor | Initial threading; string division; clamp B securing the division; M07 (partially seated); reserve-loop transfer; M06; clamp-role exchange; M09 |
| **ASSISTED INITIALIZATION** | A documented external intervention set up the starting state | End B drawn into M09-head by a virtual hand (step I1, ≤ 0.3 N on 5 pieces); the loose Parnell crossings placed by hand |
| **ROBOTIC KNOT TIGHTENING** | Robot acts on a human-initialized knot | Panda 2 tightens the hand-placed Parnell to 6 N and releases it. It holds 5 N and 10 N test loads and fails at 20 N. |
| **UNFINISHED: autonomous knot formation** | Robots must form every crossing | Robots form the under-anchor crossing, the handoff and one feed cycle. No half hitch or Parnell has been formed yet. |
| **NOT DONE** | | M05, M10, remaining mains, cross strings, **string tensioning** |

### Quick start
```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# download + unzip the Release data (docs/DATA.md), then:
.venv\Scripts\python.exe demo.py status     # what is validated / assisted / unfinished
.venv\Scripts\python.exe demo.py replay     # MuJoCo replay of the validated main stringing
.venv\Scripts\python.exe demo.py check      # lightweight verification (no physics)
```

---

## Contents
1. [System overview](#1-system-overview)
2. [System architecture](#2-system-architecture)
3. [Main-stringing results](#3-main-stringing-results)
4. [Knot-tying research](#4-knot-tying-research)
5. [Results and limitations](#5-results-and-limitations)
6. [Installation](#6-installation)
7. [Running the project](#7-running-the-project)
8. [Repository layout](#8-repository-layout)
9. [Future work](#9-future-work)
10. [Assets, licences and data](#10-assets-licences-and-data)

---

## 1. System overview

| Component | Model in this project |
|---|---|
| Robot | Franka Emika Panda (MuJoCo Menagerie model, Apache-2.0) with project-designed **slim steel fingertips with 90° V-groove pads** (`main_string/slim_gripper.py`) |
| Racket | 16×19 head reconstructed from public stringing documents and product photos (`racket_v3/generate_racket_v3.py`). It has 70 holes; the hole axes and the collision pieces are generated. |
| Stringing machine | Simplified but mechanically meaningful **Tecnifibre TF7000**: turntable, racket supports, and **two independent clamps on separate rails** (`stringing_machine/tf7000.py`, `tf7000_two_rails.py`) |
| String | One continuous 3.3 m string: **682 capsule pieces** (5 mm, 2.5 mm near the ends) on ball joints. Radius 0.625 mm, E = 4 GPa, friction 0.25. It is mass-scaled for numerical stability (`two_mains/string_model.py`, configured in `six_mains/six_run.py`). |
| Simulator | MuJoCo 3.15, Newton solver, **0.5 ms** timestep, 10 noslip iterations |

## 2. System architecture

```
 racket_v3 ──► racket/ (mesh, collision pieces, hole data)
 mujoco_menagerie/franka_emika_panda ─┐
 main_string/slim_gripper.py ─────────┼─► scene builders ──► stringing_machine/ (TF7000, two rails)
 two_mains/string_model.py ───────────┘                         │
                                                                ▼
            four_mains/scene_fc.py + fc_run.py   (scene, IK/planner hooks, save/load, recording)
                                                                │  (run classes inherit step by step)
            six_mains/six_run.py → … → tip_holder_test*.py → transition_test.py → step_L_test.py
                                                                │
              m07_test.py · nhf_test.py (+ reserve_loop.py) · m06_test.py · side_b_run.py
              experimental/side_b_manual/side_b_mains.py (M09)          validation.py (rules)
                                                                │
            checkpoints/*.pkl (state)  +  frames_after_*.npz (30 fps)  ──►  replay_viewer.py, video renderers
```

- **Robot control.** Joint-position actuators for the arm, plus a tendon-coupled gripper.
  - Motions are executed as planned joint paths or short Cartesian segments.
  - Grasps close to a force target; release opens to a planner-checked width.
  - Code: `main_string/ms_core.py`, `four_mains/fc_run.py`.
- **Inverse kinematics.** Damped least-squares IK for the 7-DoF arm.
  - It enforces continuity, so that IK along a path does not jump between configurations.
  - Code: `main_string/ms_core.py`; the dual-arm variant is in `six_mains/experimental/knot_dual_panda/kdp_core.py`.
- **Motion planning.** Before any physics step, each motion is checked on the current state:
  - candidate grasp poses and approach / pull / retreat lines;
  - joint paths, checked for collisions against the racket, the TF7000, the clamps and the floor;
  - the **live string treated as an obstacle**.

  Adaptive variants re-plan from the string's current shape, for example the sideways pull lines and the string-tracking grasp that aligns the V-grooves with the measured string direction.
- **String modelling.** Capsule chain with ball joints whose stiffness is EI/l and a material damping time constant.
  - Sub-chains are welded for numerical efficiency.
  - Finger–string contact "Setting A" (damping ratio 2.0) removes grip chatter.
  - The knot work adds a refined elastic–perfectly-plastic string, with 1.5 mm pieces at the knot (Section 4).
- **Collision detection.** MuJoCo contacts, plus explicit distance checks in the planner.
  - Racket collision uses convex pieces generated from the frame cross-section.
  - String–frame and string–machine overlap is measured every physics step.
- **Grasping and regrasping.** V-groove pads.
  - The grasp point and roll are chosen on the live string.
  - Reach-based settling waits until string near the next grasp moves < 5 mm/s.
  - Released string is checked for springback before the next action.
- **TF7000 clamp coordination.** The robot and the two clamps work in sequence:
  - clamp A holds the free end's tip ("tip holder") while the Panda feeds;
  - clamp B secures the string division at M08;
  - the clamps later swap roles (clamp-role exchange) to free clamp B for side B.

  Clamps move on their rails and close to a force; their geometry is planner-checked against the racket and the string.
- **Safety monitoring.** Checked at **every physics step**; any breach stops the run and saves `*_at_stop`.
  - string–solid overlap ≤ 0.625 mm;
  - grip slip ≤ 1 mm;
  - pull and crush force limits;
  - robot on loose string ≤ 1 N;
  - no robot–solid contact;
  - open clamp on string ≤ 2 N;
  - the clamped tip moves ≤ 1.5 mm.

  Task-level validation rules are in `six_mains/validation.py`.
- **Checkpoints and replay.**
  - Every validated step saves `after_<STEP>.pkl` (full MuJoCo integration state plus runner state) and `frames_after_<STEP>.npz` (joint positions at 30 frames per simulated second).
  - Runs resume from the last validated checkpoint.
  - Videos and the replay viewer only call `mj_forward` on recorded states; nothing is re-simulated.

## 3. Main-stringing results

One Panda strings the centre mains with a single 3.3 m string, divided into side A (end A) and side B (end B). The validated chain is below. Each step resumes from the previous step's checkpoint in `six_mains/checkpoints/`.

| # | Stage | Result | Checkpoint |
|---|---|---|---|
| 1 | **Initial threading** from a hanging-string start: end A through M08, carried round the frame to M07-throat, held by clamp A; end B in M09-head | Validated | `transition/after_A11` |
| 2 | **String division**: feed 965 mm through M08 in 7 planned strokes (L2–L7) until the point 1,635 mm from end A sits at M08-head | Validated. 965.0 / 965 mm; side A 1,635.4 mm, side B 1,664.6 mm; slip ≤ 0.19 mm per stroke | `step_L/after_L7` |
| 3 | **Central clamp**: clamp B closes on M08 while the Panda holds, then holds alone | Validated. Clamp force 27.9 N; **0.00 mm** drift in 3 s | `step_L/after_LC` |
| 4 | **M07** threaded with end A | Validated | `m07/after_M4` |
| 5 | **M07 → M06** "next hole first", reserve-loop transfer and take-up | Validated. **M07 partially seated**: residual loop 71.7 mm, stable | `nhf_takeup/after_TC` |
| 6 | **M06** threaded (end A out of M06-throat) | Validated | `m06/after_G3` |
| 7 | **Clamp-role exchange**: clamp A takes over the division from clamp B | Validated. Division moved ≤ 1 mm | `side_b/after_X3` |
| 8 | **Assisted end-B preparation**: a virtual hand (≤ 0.3 N on 5 pieces) draws end B from the floor into M09-head | **Human-assisted** (documented, user-approved) | `side_b_manual/after_I1` |
| 9 | **M09** threaded by the Panda (S9A–S9E) | Validated. Head loop 1,255 mm | `side_b_manual/after_S9E` |

**Threaded mains: M08, M07 (partially seated), M06, M09.** None is tensioned.

**Not completed:**
- **M05:** the partly inserted end springs out of M05-throat when released.
- **M10:** tilted insertion and the clamp-A handoff worked in a diagnostic branch. The carry wrapped the loop round the throat arm, and every routing fix tried was blocked.

Details: `research_videos/final_mains_demo/DEMO_SUMMARY.md`, and the full log in `six_mains/results/HANGING_START_RESULTS.md`.

## 4. Knot-tying research

All knot work is **experimental**. It lives in isolated folders under `six_mains/experimental/knot_*`, and each folder documents its scope. The validated main-stringing files are never modified (687 protected files are SHA-256 verified).

| Topic | Result |
|---|---|
| Single Panda (short tail, tip recovery, anchor pinch) | Push-through and regrasp are reachable. **The released string springs back** out of the passage (≈ 60 mm), and a second hand is needed. A single-Panda Parnell had no feasible sequence. |
| Refined string physics (`knot_physics_refined`) | **Elastic–perfectly-plastic hinges** (M_p = 0.0358 N·m, an estimate) and **1.5 mm pieces** in the knot region. Same time step, monitor and limits. |
| Experimental tie-off **grommet** | Bore Ø2.2 mm, wall 0.9 mm, rounded head and exit (estimated dimensions). Replaces the sharp bare-hole edge. |
| Hand-placed knots (physics validation only) | Half hitch, double half hitch and Parnell were all **retained under 20 N** on the standing part. **Placed by hand; no robot involved.** |
| Dual-Panda handoff (`knot_dual_panda`) | Panda 2 pushes the tip 60 mm under the anchor and Panda 1 receives it below. Handoff **without springback** (tip moved 0.04 mm). Guided pull-through 122 mm at ≤ 6 N. |
| Official 5H tie-off, both Pandas repositioned (`knot_dual_panda_official`) | Push, receive, handoff and guide release validated. Coordinated loop feed was planned and executed in part. |
| **Human-initialized Parnell + robot tightening** (`knot_final_assisted`) | A loose Parnell is **placed by the experimenter**. **Panda 2 tightens it to 6 N** (2 → 4 → 6 N, slip ≤ 0.27 mm), eases, releases and retreats. The knot is **stable after release**. Test loads (diagnostic actuator): **5 N held (1.34 mm draw-in), 10 N held (1.58 mm), 20 N FAILED (slipped 41 mm).** |
| Autonomous knot formation (`knot_autonomous_final`) | **Not achieved (ongoing).** The robots form the first under-anchor crossing themselves. The first pull-through stalls at a mouth-to-passage strand length S ≈ 195–216 mm, against the ≤ 50 mm needed. Lowering the string tray let a full Panda-2 feed cycle complete without springback (S 290 → 216 mm). The next grasp is blocked because the loop lies within 8 mm of the frame wall. |

**Manual vs robot.** The only robot-*tightened* knot was *initialized by hand*. No knot has been *formed* by the robots.

## 5. Results and limitations

| Category | Items |
|---|---|
| **Fully validated** (physics, per-step monitor, from checkpoints) | Initial threading; string division (965 mm, 7 strokes); clamp B securing the division; M07, M06, M09 threading; reserve-loop transfer; clamp-role exchange; dual-Panda push, handoff and guide release; robot tightening and release of a hand-placed Parnell |
| **Partially validated** | M07 (partially seated, 71.7 mm residual loop); hand-placed Parnell holds 10 N but **fails at 20 N**; dual-Panda pull-through (one feed cycle; S 216 mm reached, ≤ 50 needed) |
| **Human-assisted** | End-B preparation into M09-head (virtual hand, I1); every knot used for physics validation and the tightened Parnell (crossings placed by hand) |
| **Planner-only** | Reachability of all 70 holes / 16 mains; turntable cross-string study; gripper study for cross C10; knot placement and feed planning |
| **Not completed** | M05, M10 and the remaining mains; cross strings; **string tensioning**; autonomous knot formation; full racket |

Other limitations:
- The string has a scaled inertia (free motion about 14× slower than reality).
- The contact parameters are tuned in simulation.
- The grommet, edge-rounding and plastic-bending parameters are estimates.
- The racket is a reconstruction.

## 6. Installation

Tested on **Windows 11** with **Python 3.13.0**. Other platforms should work wherever MuJoCo 3.15 wheels exist, but have not been tested.

```powershell
git clone https://github.com/fionaarrese/tennis-stringing-robot.git
cd tennis-stringing-robot
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

- MuJoCo is installed from pip (`mujoco==3.15.0`); no separate MuJoCo installation or licence is needed.
- The Franka Panda model is in `mujoco_menagerie/franka_emika_panda/` (Apache-2.0, DeepMind MuJoCo Menagerie commit `0059d43`).
- **Data and videos are not stored in git.** They are GitHub Release assets: `mains-replay-data.zip`, `knot-data.zip` and four MP4s. Download them and restore them into the repository root with the commands in [`docs/DATA.md`](docs/DATA.md). Then check:
  ```powershell
  .venv\Scripts\python.exe demo.py check
  ```
  The expected result is 4 × PASS: imports, replay data, main checkpoints, knot checkpoints.
- **VS Code:** open the folder. `.vscode/settings.json` selects `.venv`. The Run and Debug panel has ready-made "Demo: …" launch entries.

## 7. Running the project

All commands are run from the repository root (PowerShell shown).

**Presentation entry point** `demo.py` wraps the scripts below; nothing is re-simulated:
```powershell
.venv\Scripts\python.exe demo.py status               # validated / assisted / unfinished, in one screen
.venv\Scripts\python.exe demo.py list                 # all 54 replayable steps
.venv\Scripts\python.exe demo.py replay               # MuJoCo replay viewer, starts at L2 (string division)
.venv\Scripts\python.exe demo.py replay --step LC     # clamp B closes on the division
.venv\Scripts\python.exe demo.py replay --step S9E    # M09 threaded
.venv\Scripts\python.exe demo.py video mains          # final main-stringing video (also: parnell, dual, handoff)
.venv\Scripts\python.exe demo.py check                # lightweight verification
```

**Replay the validated sequence directly** (interactive viewer, recorded states only, no physics; needs the replay data pack):
```powershell
.venv\Scripts\python.exe six_mains\replay_viewer.py --list          # every replayable step
.venv\Scripts\python.exe six_mains\replay_viewer.py                 # starts at L2
.venv\Scripts\python.exe six_mains\replay_viewer.py --step S9E      # e.g. M09 threaded
```
Keys:
- Space: pause.
- `=` / `-`: change speed.
- Page Down / Page Up: next / previous step.
- Left / Right: jump ±2 s.
- `.` / `,`: one frame forward / back.

**Load a validated checkpoint** (builds the scene as the runs do and restores the state; no physics is stepped). The smoke test `tests/smoke_load_checkpoint.py` does exactly this:
```python
import sys; sys.path.insert(0, "six_mains")
import step_L_test as SL
run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_inspect")    # builds the model, writes nothing
run.S.load("six_mains/checkpoints/side_b_manual/after_S9E.pkl")   # M09 threaded
```

**Re-run validated stages** from a checkpoint. This runs full physics and takes from tens of minutes to hours. The commands are from the scripts' own headers. Each starts from a checkpoint contained in `mains-replay-data.zip`:
```powershell
.venv\Scripts\python.exe six_mains\step_L_test.py --tag _new         # K1A..L2 from transition/after_A11
.venv\Scripts\python.exe six_mains\m07_test.py --tag _new            # M0..M7 from step_L/after_LC
.venv\Scripts\python.exe six_mains\nhf_test.py --from P1 --to N8 --load-dir six_mains\checkpoints\m07 --tag _new   # from m07/after_M4
.venv\Scripts\python.exe six_mains\m06_test.py --plan-only           # planner only (no physics), from nhf_takeup/after_TC
.venv\Scripts\python.exe six_mains\side_b_run.py --from X1 --to X3 --tag _new   # clamp-role exchange from m06/after_G3
```
New runs write their own checkpoints. Always use a new `--tag`, so the validated checkpoints are never overwritten. These physics runs were **not** re-executed for this release; the checkpoint loading they start from is verified by `tests/smoke_load_checkpoint.py`.

**Verification** (no physics):
- `tests/check_imports.py`: 31 entry scripts import cleanly.
- `tests/check_replay_data.py`: 54 replay steps readable, 89/89 data files present.
- `tests/smoke_load_checkpoint.py`: validated scene builds and `after_LC`, `after_X3`, `after_S9E` restore.
- `tests/smoke_knot_checkpoint.py`: knot scene builds, the robot-tightened Parnell restores with 10 core crossings, and the autonomous resume point is present.

**Knot experiments** (experimental; see each folder's docstrings):
```powershell
.venv\Scripts\python.exe six_mains\experimental\knot_final_assisted\kfa_run.py _1     # I0/I1: hand-placed loose Parnell + settle
.venv\Scripts\python.exe six_mains\experimental\knot_final_assisted\kfa_robot.py _1   # R1-R4 robot tightening, V test loads
```

**Videos** (pre-rendered, Release assets):

| Video | Path | Length |
|---|---|---|
| Final main-stringing demo | `research_videos/final_mains_demo/final_mains_demo.mp4` | 3:05 |
| Dual-Panda handoff (diagnostic) | `research_videos/knot_dual_panda/dual_handoff_diagnostic.mp4` | 0:38 |
| Dual-Panda tie-off, short tail (no knot) | `research_videos/knot_dual_panda_short/dual_panda_knot_demo.mp4` | 1:08 |
| Hand-initialized Parnell, robot-tightened | `research_videos/knot_final_assisted/parnell_final_demo.mp4` | 0:57 |

## 8. Repository layout

The folders follow the research chronology. The validated code **imports across folders by path**, for example `six_mains` → `four_mains` → `two_mains` → `main_string`. Files are therefore kept in place rather than moved into a new package layout. See `PROPOSED_REPOSITORY_STRUCTURE.md`.

| Folder | Role |
|---|---|
| `racket_v3/`, `racket/` | Racket reconstruction (generator) and the active racket data |
| `stringing_machine/` | TF7000 model (one-rail and two-rail variants) |
| `main_string/` | Milestone 1: slim gripper, IK and planning core, first main (M08) |
| `two_mains/` | Milestone 2: string model, two consecutive mains |
| `tf7000_mains/` | Milestone 2 repeated on the TF7000 |
| `four_mains/` | Four-mains scene (`scene_fc.py`) and runner (`fc_run.py`) used by all later work |
| `six_mains/` | The validated main-stringing chain, validation rules, replay viewer, results log, `experimental/` (side B, knots) and `diagnostics/` |
| `reachability/`, `turntable/`, `strings/`, `gripper_study/`, `sixteen_mains/` | Planner and feasibility studies |
| `research_videos/` | Video renderers and summaries; MP4s are Release assets |
| `docs/` | Presentation summary, data instructions, audit (`docs/audit/`: inventory, data-pack lists, list of excluded files) |
| `tests/` | Lightweight verification (no physics) |
| `demo.py`, `.vscode/` | Presentation entry point; VS Code interpreter and launch configurations |

This is a **curated copy** of the research folder. Failed and superseded experiments, diagnostics data, run logs, caches and unused robot models were left out; each excluded file and the reason are listed in `docs/audit/EXCLUDED_FROM_CLEAN_COPY.csv`. All import paths are unchanged.
- **Knot research:** the five current folders are kept (`knot_physics_refined`, `knot_dual_panda`, `knot_dual_panda_official`, `knot_final_assisted`, `knot_autonomous_final`).
- **One extra file:** `knot_anchor_pinch/kap_model.py` is also kept, because `kdp_core.py` imports it.

**Key source files:**
- `six_mains/step_L_test.py`: string division.
- `six_mains/validation.py`: validation rules.
- `six_mains/reserve_loop.py`: reserve-loop transfer.
- `six_mains/side_b_run.py`: clamp-role exchange.
- `four_mains/fc_run.py` and `scene_fc.py`: runner and scene.
- `main_string/ms_core.py`: IK and planning core.
- `stringing_machine/tf7000_two_rails.py`: TF7000 two-rail model.
- `two_mains/string_model.py`: string model.
- `six_mains/replay_viewer.py`: replay viewer.
- `six_mains/experimental/knot_final_assisted/kfa_robot.py`: robot knot tightening.

## 9. Future work
- **Autonomous knot formation:** a grasp primitive for a strand lying against a wall, and a shorter initial tail with fewer feed cycles. Then the tuck, tightening and a robot-formed Parnell.
- **Remaining mains:** M05 (end springback at the throat) and M10 (loop routing round the throat arm), then the outer mains.
- **Cross strings:** horizontal weaving. The turntable and gripper studies exist as planner-only work.
- **String tensioning:** a tension head model and a tension-and-clamp sequence.
- **Modelling:** measured string, grommet and contact parameters; a better grommet and frame-edge geometry; real-time-scale string inertia.

## 10. Assets, licences and data
- `mujoco_menagerie/franka_emika_panda/`: © DeepMind / Franka Emika, **Apache-2.0** (licence file included).
- Racket and machine models are project-made approximations, for research only. They are not affiliated with or endorsed by Wilson or Tecnifibre. Trademarks belong to their owners. The racket reference documents and photos used for the reconstruction are **not** redistributed (`racket_v3/reference/` is excluded).
- Large data (checkpoints, recordings, videos): GitHub Release assets; see `docs/DATA.md`.
- Full licence review: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Project licence: *to be chosen by the author* (no licence file yet).
