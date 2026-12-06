# Robotic Tennis Racket Stringing in MuJoCo

Physics-based simulation study of **robotic tennis-racket stringing** with Franka Emika Panda arms, a reconstructed
Wilson Blade 98 (16×19) racket and a simplified Tecnifibre TF7000 stringing machine. One continuous, deformable string is
handled throughout. The repository contains two contributions:

1. **Four-main robotic stringing.** One Panda, coordinated with the TF7000's two clamps, threads and divides a 3.3 m string
   and strings the four centre mains **M08, M07, M06 and M09**.
2. **Bimanual overhand knot on one main.** Two Pandas pass the string tip through a loop, hand it over, pull it through
   cooperatively, position the knot toward the exterior grommet and tighten it together (selected experiment `kbg_c3`).

> **Scope.** Everything is MuJoCo simulation; there is no hardware validation. The racket is **not** fully strung, **no
> string is tensioned**, M07 is only partially seated, and the knot was **not** closed compactly or released. The project
> does not claim autonomous racket stringing or a validated tennis tie-off. Assisted steps are labelled throughout.

<p align="center">
  <img src="docs/media/09_final_four_mains.png" width="49%" alt="Four mains threaded">
  <img src="docs/media/22d_bimanual_overhand_near_frame_progress.png" width="49%" alt="Bimanual overhand knot near the grommet">
</p>

## Contents
1. [Motivation and objectives](#1-motivation-and-objectives)
2. [Simulation environment](#2-simulation-environment) (incl. [racket CAD model](#racket-cad-model))
3. [Four-main stringing](#3-four-main-stringing)
4. [Bimanual knot manipulation](#4-bimanual-knot-manipulation)
5. [Results summary](#5-results-summary)
6. [Installation](#6-installation)
7. [Replay and verification](#7-replay-and-verification)
8. [Demonstration videos](#8-demonstration-videos)
9. [Repository structure](#9-repository-structure)
10. [Limitations and future work](#10-limitations-and-future-work)
11. [Licences and attribution](#11-licences-and-attribution)

Detailed documents: [methodology](docs/methodology.md) · [experimental results](docs/experimental_results.md) ·
[limitations](docs/limitations.md) · [reproducibility](docs/reproducibility.md) · [data download](docs/DATA.md).

## 1. Motivation and objectives
Racket stringing is a skilled, repetitive manual task. It combines long-reach manipulation of a flexible string, threading
through millimetre-scale holes, and close coordination with machine clamps. It ends with a tie-off knot tied against the
frame. These features make it a demanding benchmark for deformable-object manipulation.

Objectives:
- build a physically meaningful simulation of racket, machine, robot and one continuous string;
- show that a robot, together with the machine clamps, can thread and route mains with a single string;
- study whether two robots can form and tighten a knot in the same string, near the racket frame;
- report validated, assisted and unachieved steps separately and quantitatively.

## 2. Simulation environment

| Component | Model |
|---|---|
| Simulator | MuJoCo 3.15 (Python), Newton solver, 0.5 ms time step |
| Racket | 16×19 head reconstructed from Wilson's public Blade 98 stringing instructions and product photos (`racket_v3/`); 70 holes with generated hole axes and convex collision pieces |
| Stringing machine | Simplified **Tecnifibre TF7000**: turntable, racket supports and two clamps on independent rails (`stringing_machine/`) |
| Robot | **Franka Emika Panda** (MuJoCo Menagerie model, Apache-2.0) with project-designed **slim tapered fingertips with 90° V-groove pads** (`main_string/slim_gripper.py`) |
| String (stringing) | One continuous 3.3 m string: 682 capsule pieces on ball joints (bending stiffness EI/l, Kelvin–Voigt damping), r = 0.625 mm, E = 4 GPa, friction 0.25, mass-scaled for stability (`two_mains/string_model.py`) |
| String (knot) | Same string with **elastic–perfectly-plastic** bending hinges (M_p = 0.0358 N·m) and 1.5 mm pieces in the knot region (`six_mains/experimental/knot_physics_refined/`) |

<p align="center">
  <img src="docs/media/01_racket_model.png" width="32%" alt="Racket model">
  <img src="docs/media/02_franka_panda_custom_gripper.png" width="32%" alt="Franka Panda with custom fingertips">
  <img src="docs/media/03_tecnifibre_machine.png" width="32%" alt="TF7000 model">
</p>

### Racket CAD model
The racket geometry is an **unofficial research reconstruction** of a Wilson Blade 98 16×19 (v9), built from public
specifications, the 2019 Wilson stringing diagram and product photos. It is not manufacturer CAD. All 70 grommet holes are
modelled as individual 4.0 mm through-bores on their 16×19 string lines. The SolidWorks part is the CAD counterpart of the
racket used in every simulation here: its bores coincide with the 70 hole axes the simulation loads.

| File | Format |
|---|---|
| [`solidworks/v3/racket_v3_solidworks.SLDPRT`](solidworks/v3/racket_v3_solidworks.SLDPRT) | Original editable SolidWorks part (mm) |
| [`solidworks/v3/racket_v3_solidworks.STEP`](solidworks/v3/racket_v3_solidworks.STEP) | STEP AP203 export (mm) |
| [`solidworks/v3/racket_v3_solidworks_mm.STL`](solidworks/v3/racket_v3_solidworks_mm.STL) | STL export (mm) |
| [`racket/`](racket/) (`racket_visual.stl`, `racket_collision.json`, `hole_data.json`) | MuJoCo implementation (m), generated by [`racket_v3/generate_racket_v3.py`](racket_v3/generate_racket_v3.py) |

Sources, hole modelling, units, approximations and citation: [`solidworks/v3/README.md`](solidworks/v3/README.md).

Every motion is planned on the live state and checked against the racket, the machine and the string itself. It is then
executed in physics under a per-step safety monitor: string–solid overlap ≤ 0.625 mm, grip slip ≤ 1 mm, robot on loose
string ≤ 1 N, no robot–solid contact. Each validated step saves a checkpoint and 30 fps recorded states. Videos and replays
only re-pose recorded states. Details: [docs/methodology.md](docs/methodology.md).

## 3. Four-main stringing
One Panda strings the centre mains with a single 3.3 m string, divided at its midpoint into side A and side B.

<p align="center">
  <img src="docs/media/04_thread_and_divide.png" width="24%" alt="Thread and divide">
  <img src="docs/media/05_secure_midpoint.png" width="24%" alt="Secure the midpoint">
  <img src="docs/media/06_thread_side_A.png" width="24%" alt="Thread side A">
  <img src="docs/media/07_swap_clamp_roles.png" width="24%" alt="Swap clamp roles">
</p>

| Stage | Result | Status |
|---|---|---|
| Initial threading (end A through M08, clamp A as tip holder) | `transition/after_A11` | Robot, validated |
| String division: 965 mm fed through M08 in 7 planned strokes | 965.0 / 965 mm; side A 1,635.4 mm (target 1,635.0); slip ≤ 0.19 mm per stroke | Robot, validated |
| Midpoint clamping: clamp B closes on M08 | 27.9 N, 0.00 mm drift in 3 s | Robot + clamp, validated |
| Side A: M07, then "next hole first" to M06 with reserve-loop transfer | M07 **partially seated** (residual loop 71.7 mm, stable); old loop 102 mm after 5 transfer strokes; M06 threaded | Robot, validated |
| Clamp-role exchange (clamp A takes the division) | division moved ≤ 1 mm | Robot + clamps, validated |
| End-B preparation into M09-head | virtual hand ≤ 0.3 N on 5 pieces | **Assisted** |
| Side B: M09 threaded | head loop 1,255 mm | Robot, validated |

**Threaded mains: M08, M07 (partially seated), M06, M09. None is tensioned.**

## 4. Bimanual knot manipulation
A single Panda can push the string tip under a strand, but the released tip springs back about 60 mm out of the passage.
A second Panda was therefore introduced. The selected experiment ties a simple **overhand stopper knot** on one main at the
exterior 5H grommet.

| Stage | Result | Status |
|---|---|---|
| Open-loop initialization | an open, **unthreaded** 80 mm loop and open grippers placed by hand | **Assisted** |
| Tip passage | Panda 2 pushes the tail through the loop held by Panda 1 (tip 78 mm past the loop plane); knot determinant 1 → 3 | Robot |
| Correct-side handoff | Panda 1 grasps the threaded end beyond the loop (material index checked); Panda 2 opens wide and leaves; diagnostic pull draws 13.5 mm through the loop | Robot |
| Cooperative pull-through | ≈210 mm drawn through, the hook passes the loop; knot extent 191 → 124 mm | Robot |
| Single-strand loop control | Panda 2 grasps **one loop strand next to the crossing** (finger contacts on loop pieces 146–150 only, 38–40 N), blocking knot migration | Robot |
| Active positioning | Panda 2 pushes the loose crossing 45 mm toward the hole: knot centre 63 → 20 mm from the hole | Robot |
| Bimanual tightening (to the 6 N step) | knot extent **≈30 mm**, knot centre **≈51 mm from the hole**; actual pull 2.14 / 0.63 N; slip ≤ 0.52 / 0.28 mm; overhand topology kept | Robot |
| Release and post-release stability | not validated in this experiment | **Not achieved** |

The loop-strand grasp reduced knot migration from about 200 mm (in a run where Panda 2 held the standing part instead) to
about 50 mm. Details: [docs/experimental_results.md](docs/experimental_results.md).

## 5. Results summary

| Category | Items |
|---|---|
| Validated in physics (robot, per-step monitor) | initial threading; string division; midpoint clamping; M07 (partially seated), reserve-loop transfer, M06; clamp-role exchange; M09; knot tip passage, correct-side handoff, cooperative pull-through, loop-strand grasp, positioning, bimanual tightening to ≈30 mm |
| Assisted | end-B preparation into M09-head (virtual hand); knot open-loop initialization (hand-placed loop and grippers) |
| Not achieved | remaining mains, cross strings, string tensioning; compact closed knot; release of both robots and stability of the knot |

## 6. Installation
Tested on Windows 11 with Python 3.13.0.
```powershell
git clone https://github.com/fionaarrese/tennis-stringing-robot.git
cd tennis-stringing-robot
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Checkpoints, recorded states and videos are **GitHub Release assets** (release `v2.0-final`), not git files. Download
and extract them into the repository root as described in [docs/DATA.md](docs/DATA.md).

## 7. Replay and verification
All commands run from the repository root. Replays only re-pose recorded states (`mj_forward`); no physics is stepped.
```powershell
.venv\Scripts\python.exe demo.py status                 # validated / assisted / not achieved
.venv\Scripts\python.exe demo.py list                   # 54 replayable four-main steps
.venv\Scripts\python.exe demo.py replay                 # four-main replay viewer, starts at L2 (string division)
.venv\Scripts\python.exe demo.py replay --step S9E      # e.g. M09 threaded
.venv\Scripts\python.exe demo.py knot-list              # 10 replayable knot segments
.venv\Scripts\python.exe demo.py replay-knot            # bimanual knot replay (the chain shown in video 21d)
.venv\Scripts\python.exe demo.py check                  # verification suite (no physics)
```
Viewer keys: Space pause, `+`/`-` speed, Page Down/Up next/previous step, Home restart (knot), arrow keys jump.

Re-running the physics stages and re-rendering the videos: [docs/reproducibility.md](docs/reproducibility.md).

## 8. Demonstration videos
Release assets of `v2.0-final` (1920×1080, H.264):

| Video | Local path after download | Length |
|---|---|---|
| Four-main stringing, presentation cut | `research_videos/presentation_assets/08_main_stringing_presentation.mp4` | 0:49 |
| Four-main stringing, full recorded demo (incl. labelled M05/M10 diagnostics) | `research_videos/final_mains_demo/final_mains_demo.mp4` | 3:05 |
| Bimanual overhand knot (selected experiment, video 21d) | `research_videos/presentation_assets/21d_bimanual_overhand_near_frame_progress.mp4` | 0:37 |

Figures for reports: `docs/media/` (racket, gripper, machine, methodology 04–07, final four mains 09, challenges 10–12,
knot 22d, and a conceptual cross-string geometry figure 23).

<p align="center">
  <img src="docs/media/10_challenge_limited_workspace.png" width="32%" alt="Limited workspace">
  <img src="docs/media/11_challenge_string_entanglement.png" width="32%" alt="String routing and entanglement">
  <img src="docs/media/12_challenge_string_springback.png" width="32%" alt="String springback">
</p>

## 9. Repository structure
Folders follow the project's development stages. Modules import each other by path (for example `six_mains` →
`four_mains` → `two_mains` → `main_string`), so the layout was kept rather than repackaged.

| Path | Content |
|---|---|
| `demo.py` | Single entry point: status, replays, verification, videos |
| `racket_v3/`, `racket/`, `solidworks/v3/` | Racket reconstruction (generator, references, validation), the active MuJoCo racket data, and the racket CAD model (SLDPRT, STEP, STL; [README](solidworks/v3/README.md)) |
| `stringing_machine/` | TF7000 model with two clamps on independent rails |
| `mujoco_menagerie/franka_emika_panda/` | Franka Panda model (Apache-2.0, unmodified) |
| `main_string/` | Slim V-groove fingertips, damped-least-squares IK and collision-aware planner, first main |
| `two_mains/`, `four_mains/`, `tf7000_mains/` | String model, four-mains scene and physics runner (monitor, checkpoints, recording) |
| `reachability/`, `turntable/` | Robot base placement and turntable set-up used by the scene builders |
| `six_mains/` | Four-main pipeline (`six_run.py` … `side_b_run.py`, `experimental/side_b_manual/side_b_mains.py`), validation rules, replay viewer, checkpoints |
| `six_mains/experimental/knot_*` | Knot work: refined string model, dual-Panda scene and monitor, and the selected overhand experiment in `knot_simple_overhand/` |
| `research_videos/` | Video renderers (four-main demo, knot video 21d) |
| `tests/` | Verification without physics |
| `docs/` | Methodology, results, limitations, reproducibility, data download, figures |

## 10. Limitations and future work
- Simulation only; the racket and machine are reconstructions; contact, grommet and plastic-bending parameters are estimates; the string inertia is scaled.
- Four mains threaded, M07 partially seated; no tensioning; no cross strings.
- The knot reached ≈30 mm extent at ≈51 mm from the hole. It was not closed compactly, seated against the grommet or released.

Future work: compact knot closure and a validated release, remaining mains (M05 springback, M10 routing), cross-string
weaving, tensioning, measured material parameters and hardware experiments. Full list:
[docs/limitations.md](docs/limitations.md).

<p align="center"><img src="docs/media/23_future_work_cross_string_geometry_concept.png" width="40%" alt="Cross-string geometry concept"><br>
<em>Future work, conceptual: cross-string paths on the racket model (geometry only, not a simulated weave).</em></p>

## 11. Licences and attribution
- Franka Emika Panda model: DeepMind MuJoCo Menagerie, **Apache-2.0**, vendored unmodified with its licence.
- MuJoCo and the Python dependencies are installed from PyPI under their own licences.
- Racket and machine models are project-made approximations for research. "Wilson", "Blade", "Tecnifibre" and "TF7000"
  are trademarks of their owners; this project is not affiliated with or endorsed by them. The racket reference
  documents and photos are not redistributed (citations in `racket_v3/reference/SOURCES.txt`).
- Full review: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No project licence has been chosen yet.
