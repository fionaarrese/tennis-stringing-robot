# Reproducibility

## 1. Environment
- Windows 11, Python 3.13.0, packages pinned in `requirements.txt` (MuJoCo 3.15.0, NumPy 2.5.3, …).
- `py -3.13 -m venv .venv` then `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- Data (checkpoints, recorded states) and videos: download and extract as in `docs/DATA.md`.

All commands below run from the repository root. Paths are resolved relative to each script; no absolute paths are used.

## 2. Verification (no physics; a few minutes)
```powershell
.venv\Scripts\python.exe demo.py check
```
Runs:

| Test | Checks |
|---|---|
| `tests/check_imports.py` | 21 entry scripts (four-main pipeline, knot runners, replay viewers, renderers) import cleanly in fresh interpreters |
| `tests/check_replay_data.py` | the 54 four-main replay steps are readable; the 89 files of `docs/data/pack_mains.txt` are present |
| `tests/smoke_load_checkpoint.py` | the stringing scene builds; `after_LC`, `after_X3`, `after_S9E` restore |
| `tests/check_knot_kbg.py` | the knot scene builds; all 32 chain / `kbg_c3` checkpoints restore with overhand topology; the K7_6N state re-measures knot extent 30.0 mm and centre 50.7 mm; 10 recordings re-pose |
| `replay_knot.py --check` | all 4,642 frames of the 21d chain re-pose (finite states) |

Expected: five PASS lines.

## 3. Replays (recorded states only)
```powershell
.venv\Scripts\python.exe demo.py replay --step L2          # four-main replay viewer (also: --step LC, S9E, …; demo.py list)
.venv\Scripts\python.exe demo.py replay-knot --seg 1       # knot replay viewer (demo.py knot-list for the 10 segments)
```

## 4. Re-rendering the videos (recorded states only)
```powershell
# four-main demo (final_mains_demo.mp4, about 3 min of video; long render)
.venv\Scripts\python.exe research_videos\final_mains_demo\make_final_demo.py
# bimanual knot video 21d (about 15 min) and its final frame 22d
.venv\Scripts\python.exe research_videos\presentation_assets\render_slide11_complete.py _c3k7 --near-partial
# fast contact sheet of key knot frames
.venv\Scripts\python.exe research_videos\presentation_assets\render_slide11_complete.py _c3k7 --near-partial --preview out.png
```
The 21d renderer writes into `research_videos/presentation_assets/` and overwrites the downloaded video there.

## 5. Re-running the physics (long; not re-executed for this release)
New runs write new checkpoints named after `--tag`. **Always use a new tag** so the published checkpoints are not
overwritten. These runs take from tens of minutes to hours.

### Four-main stages (each from the previous stage's checkpoint in the data pack)
```powershell
.venv\Scripts\python.exe six_mains\step_L_test.py --tag _new                 # division K1A..L2 from transition/after_A11
.venv\Scripts\python.exe six_mains\m07_test.py --tag _new                    # M07 from step_L/after_LC
.venv\Scripts\python.exe six_mains\nhf_test.py --from P1 --to N8 --load-dir six_mains\checkpoints\m07 --tag _new
.venv\Scripts\python.exe six_mains\m06_test.py --plan-only                   # planner only, from nhf_takeup/after_TC
.venv\Scripts\python.exe six_mains\side_b_run.py --from X1 --to X3 --tag _new   # clamp-role exchange from m06/after_G3
```

### Bimanual knot chain (commands used for the published runs)
Working directory `six_mains\experimental\knot_simple_overhand` (as in the original runs):
```powershell
..\..\..\.venv\Scripts\python.exe kbc_run.py --tag _d1                                     # assisted init I0 + tip passage K1-K3
..\..\..\.venv\Scripts\python.exe kbe_plan.py --fresh        # re-creates kbe_K4a_loop_released from kbc_d1 (OVERWRITES it)
..\..\..\.venv\Scripts\python.exe kbe_run.py --tag _f2                                     # K4b correct-side grasp
..\..\..\.venv\Scripts\python.exe kbe_run.py --tag _g7 --resume kbe_f2_K4b_P1_on_threaded_end_P2_holding --stage K4c
..\..\..\.venv\Scripts\python.exe kbe_run.py --tag _g9 --resume kbe_g7_K4_handoff_done --stage K5a --strokes 16 --stroke-mm 30
..\..\..\.venv\Scripts\python.exe kbe_run.py --tag _h3 --resume kbe_g9_K5a_both_holding --stage K5 --strokes 24 --stroke-mm 20
..\..\..\.venv\Scripts\python.exe kbe_run.py --tag _j1 --resume kbe_h3_K5_stroke09_validated --stage K5s --loose-n 1.5 --strokes 14 --stroke-mm 20
..\..\..\.venv\Scripts\python.exe kbe_run.py --tag _j2 --resume kbe_j1_STOPPED_after_kbe_h3_K5_stroke09_validated --stage K5v --loose-n 1.5 --strokes 14 --stroke-mm 20
..\..\..\.venv\Scripts\python.exe kbg_run.py --tag _c2 --resume kbe_j2_K5s_independent_standing_grasp --stage K5s --gc --gc-clear 4.0 --stop-after K5s --loose-n 1.5
..\..\..\.venv\Scripts\python.exe kbg_run.py --tag _c3 --resume kbg_c2_STOPPED_after_kbe_j2_K5s_independent_standing_grasp --stage K5v --gc --loose-n 1.5 --p1-regrasp-mm 0.85 --gpos 45 --gpos-dir=-0.6,-0.1,-0.8 --gpos-p1 0 --strokes 14 --stroke-mm 25 --targets 2,4,6 --p2-first --ease-steps 70 --lower-before-release 40
```
Replace the tags with new ones to avoid overwriting. Notes:
- `kbc_d1` stopped after K3 (the subsequent K4 stage of `kbc_run.py` was superseded by `kbe_run.py`); its end state is
  `kbc_d1_STOPPED_after_K2`. The `_j2` run was ended manually after its K5v validation checkpoint
  `kbe_j2_K5s_independent_standing_grasp` was saved.
- The `_c3` run continues past K7 into a release attempt (K8), which stopped on the open-gripper limit (see results §2.4).
- `kbe_run.py` gained additional stages and options after the early runs; all were added as new options with the previous
  defaults unchanged. The runs were not re-executed for this release. MuJoCo is deterministic for a given
  build and machine, but bit-identical replays across different hardware or library versions are not guaranteed.
- `--loose-n 1.5` is the documented experimental open-gripper setting (methodology §4); the default remains 1 N.

### Inspection tools (read-only)
```powershell
..\..\..\.venv\Scripts\python.exe kbg_probe.py kbg_c3_K7_6N         # knot geometry and grip state of a checkpoint
..\..\..\.venv\Scripts\python.exe kbg_contacts.py kbg_c3_K7_6N      # which string pieces each Panda's fingers touch
..\..\..\.venv\Scripts\python.exe kbg_reach.py kbg_c3_K7_6N         # planner reachability around the knot region
```

## 6. What was and was not re-verified for this release
- Verified on the clean repository: dependency installation in a fresh virtual environment, scene construction for both
  scenes, loading of all published checkpoints, re-posing of all replay data, video decoding, imports of all entry scripts.
- Not re-executed: the physics runs themselves (hours of computation), and the full re-rendering of the videos.
