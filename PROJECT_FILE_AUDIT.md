# Project File Audit: tennis-stringing-robot (2026-12-01)

Read-only audit of `C:\Users\farre\tennis-stringing-robot\`. Nothing was moved, deleted or modified. The only additions are the new documentation files listed in §9.

## Executive summary

**Size.** **22,557 files, 15.6 GB** (16.7 × 10⁹ bytes): 403 Python files, 816 checkpoint pickles, 574 NPZ recordings, 93 MP4s, 640 JSON results.

| Category | Files | Size | Meaning |
|---|---|---|---|
| **KEEP: FINAL PROJECT** | 228 | 72 MB | The import closure of the validated main-stringing chain, replay viewer and final video renderer (54 .py); the current knot-research code (27 .py); racket data; the Panda model; key docs; curated screenshots |
| **KEEP: RESEARCH ARCHIVE** | 2,061 | 1.4 GB | Earlier/failed experiments, feasibility and planner studies, diagnostics, run logs, figures, frozen backups/milestone copies. About 1.1 GB of that is per-step JSON physics logs |
| **KEEP: LOCAL ONLY** | 16,961 | 12.0 GB | Checkpoints, recordings, videos, the virtual environment (15,475 files, 0.5 GB), and the non-redistributable racket references |
| **SAFE TO REMOVE LATER** | 3,301 | 2.5 GB | Unused MuJoCo Menagerie robots (2.45 GB, re-downloadable), `__pycache__`, `MUJOCO_LOG.TXT`, video render intermediates (`_parts`) that are not protected |
| **UNCERTAIN** | 6 | 1.6 MB | Generated scene XMLs of early studies, not referenced by any code (§6) |

**Key findings.**
1. **Not a git repository.** There is no `.git`, no branches and no remote here, and GitHub CLI (`gh`) is not installed. Git 2.55 is available. Publishing needs the target GitHub repository (URL) from you.
2. **The validated code depends on its folder layout.** The import graph is a deep inheritance chain across 12 folders. `six_mains/replay_viewer.py` alone pulls in 42 modules from `six_mains`, `four_mains`, `two_mains`, `main_string`, `tf7000_mains`, `stringing_machine`, `racket_v3`, `reachability`, `turntable` and the root, connected by `sys.path.insert` with relative folder names. **A `src/` refactor would break imports, checkpoint unpickling and the replay system.** Keep the paths and document them (see `PROPOSED_REPOSITORY_STRUCTURE.md`).
3. **Backup and integrity.**
   - A full verified backup exists (§8).
   - **687/687 protected baseline hashes OK**, in both the original and the backup.
   - No physics, planner or render job ran during the audit.
4. **Publication blockers found:**
   - `racket_v3/reference/` holds a Wilson PDF and retailer product photos. These are **third-party copyrighted and must not be published**.
   - Absolute paths containing the Windows user name `farre` appear in 9 .py and about 218 .md/.json/.txt files. This is a minor privacy issue: no e-mail or real name was found.
   - **No credentials, API keys, `.env`, `.pem` or `.key` files were found.**
5. **Size limits.**
   - 7 files exceed GitHub's 100 MB hard limit (largest 302 MB) and 47 are between 50 and 100 MB. All are recordings or MP4s.
   - With the proposed `.gitignore`, the public repository is **about 88 MB (1,317 files)**.
   - Large reproducibility data goes to free GitHub Release assets: about 746 MB of replay/checkpoint data (89 files), 31 MB of knot data and 224 MB of videos (`docs/DATA.md`).

## 1. Method
- **Static import graph** (`docs/audit/imports.py`): every `import` and `importlib.import_module` was resolved against the project's files, using the folders named in each file's `sys.path.insert` lines.
- **Closures** were computed from these entry points:
  - main: `replay_viewer`, `make_final_demo`, `step_L_test`, `m07_test`, `nhf_test`, `m06_test`, `side_b_run`, `reserve_loop`, `hang_start_test`, `pull_through_test`, `transition_test`, `side_b_mains`, `show_six`, `build_scene`, `test_racket`, `generate_racket_v3`;
  - knot: `kfa_*`, `kat_*` / `kaf_*`, `kpr_test`, `kdp_*`, `kdo_*`.
- **Data references:** file names written as string literals in closure code (JSON, XML, STL, OBJ), the replay viewer's `frames_after_*` table, and the checkpoint sources listed in `DEMO_SUMMARY.md` / `VIDEO_CAPTIONS.md`.
- **Protected list:** files in `six_mains/experimental/knot_physics_refined/baseline_hashes.sha256` are never marked removable.
- **Classification** (`docs/audit/classify.py`) uses folder role, dependency, protection and data role, never the file name alone. Its output is the per-file inventory **`docs/audit/file_inventory.csv`** (22,557 rows), with these columns:
  - path, size;
  - category, reason;
  - main-stringing / knot-research membership;
  - required-to-run/replay;
  - number of importers;
  - protected flag;
  - failed/stopped flag.
- **Limits of the analysis:**
  - Imports through computed paths (for example `HERE.parent / name` with a variable) may be missed. To be safe, the whole `six_mains/experimental/` code tree is kept in the public repository.
  - Checkpoint pickles also depend on code: they reference runner attributes, not classes. Restoring them was verified directly (§7).

## 2. Folder inventory

Sizes are on disk. "Main" = part of the validated main-stringing system; "Knot" = knot research; "Run" = required to execute or replay.

| Path | Size | Purpose | Main | Knot | Run | Validated / failed content | Recommended action |
|---|---|---|---|---|---|---|---|
| `racket_v3/` | 12 MB | Racket reconstruction generator, validation, outputs | ✓ (generator) | ✓ | regen only | validated geometry | **Final**, except `reference/`, which is **local only** (copyrighted) |
| `racket/` | 8.8 MB | Active racket data (`racket_visual.stl`, `racket_collision.json`, `hole_data.json`) read by every scene | ✓ | ✓ | **yes** | – | **Final** |
| `mujoco_menagerie/` | 2.5 GB | DeepMind model zoo (git clone @0059d43); only `franka_emika_panda/` (36 MB, Apache-2.0) is referenced | ✓ | ✓ | **yes** (Panda) | – | Vendor `franka_emika_panda/` + LICENSE; the rest is **safe to remove later** / re-clone |
| `stringing_machine/` | 7.4 MB | TF7000 model (`tf7000.py`, `tf7000_two_rails.py`), access/validation studies | ✓ | ✓ | **yes** | validated | **Final** code; media archive |
| `main_string/` | 19 MB | Milestone 1: slim gripper, IK/planning core (`ms_core.py`), first main | ✓ | ✓ | **yes** | validated | **Final** code; recordings local only |
| `two_mains/` | 396 MB | Milestone 2: `string_model.py`, `tm_core.py`, two mains | ✓ | ✓ | **yes** | validated | **Final** code; 389 MB checkpoints/recordings local only |
| `tf7000_mains/` | 197 MB | Milestone 2 on the TF7000 | ✓ | | **yes** (imported) | validated | **Final** code; 195 MB data local only |
| `four_mains/` | 773 MB | `scene_fc.py` / `fc_run.py`: scene and runner base of all later work; four-mains attempt | ✓ | ✓ | **yes** | the four-mains run itself was superseded | **Final** code; 765 MB data local only |
| `six_mains/*.py` (43) | 1.4 MB | Validated chain (hang start → transition → step L → M07 → NHF/reserve loop → M06 → side B), `validation.py`, `replay_viewer.py` and earlier test scripts it inherits from | ✓ | | **yes** | validated + superseded tests (still imported) | **Final** (all imported scripts must stay) |
| `six_mains/checkpoints/` | 1.7 GB | 58 run folders of `after_*.pkl` + `frames_after_*.npz` | ✓ | ✓ | **yes** (replay set ≈ 746 MB) | validated chains + failed/stopped runs (`*_at_stop`, `run*_fail`, `old_run1_A5fail`) | **Local only**; replay/validated subset → Release asset |
| `six_mains/results/` | 6.9 GB | `HANGING_START_RESULTS.md` (main research log, 333 KB), 170 per-step JSON logs (1.1 GB), NPZ recordings (≈ 5.7 GB) | ✓ | ✓ | 2 recordings for the final video | everything, incl. failed tries | Log **final**; JSON logs + recordings **local only / archive** |
| `six_mains/diagnostics/` | 1.3 GB | Feasibility and failure diagnostics (M06, M07, NHF, side B, chatter, Setting A) | (2 scripts imported) | | `m07_feasibility.py`, `loop_access.py` | analyses of failures | Code/RESULTS.md **archive (public)**; 1-ms qpos dumps (up to 302 MB) **local only** |
| `six_mains/experimental/` | 66 MB | Side B (M09/M10), park end B, M05 retainer, all knot experiments (`knot_*`) | ✓ (`side_b_manual/side_b_mains.py`) | ✓ | M09 + knot code | validated M09 and knot stages; many stopped attempts | **Final** (code + small results); PNGs archive |
| `sixteen_mains/` | 9.4 MB | 16-main planning: string length, throat feasibility, stage-2 tests | | | no | planner studies | **Archive (public)** |
| `reachability/`, `turntable/`, `strings/`, `gripper_study/` | 13 MB | Early planner studies: 70-hole reach, turntable crosses, cross geometry, gripper C10 | (helpers imported) | | `horizontal_setup.py`, `reachability_core.py`, `turntable_setup.py` | planner-only | Imported helpers **final**; studies **archive** |
| `solidworks/` | 5.5 MB | SolidWorks parts / macros of the racket | | | no (needs SolidWorks) | – | **Archive** |
| `research_videos/` | 893 MB | Video renderers, summaries, screenshots, 30+ MP4s | ✓ | ✓ | renderers | validated + diagnostic videos | Code/docs/curated screenshots **final**; MP4s **local only** / 4 as Release assets |
| `milestones/step_L_string_division_complete/` | 403 MB | Frozen copy of the step-L milestone (code, data, docs) | | | no | validated | **Archive, local only** (duplicate of live files) |
| `backups/` | 124 MB | Pre-change copies (racket v1/v2, gripper variants, six_mains before division) | | | no | superseded | **Archive, local only** |
| `videos/` | 20 MB | Earliest probe videos (Oct 2026) | | | no | – | **Archive, local only** |
| root `*.py` | 30 KB | `build_scene.py`, `stringing_experiment.py`, `test_racket.py` (imported by the chain); `inspect_robot.py`, `move_robot.py`, `move_to_target.py` (first tutorials) | ✓ (first three) | | first three | – | First three **final**; tutorials **archive** |
| `scene_racket.xml` | 436 KB | Generated by `build_scene.py` | | | regenerable | – | Keep (small) |
| `.venv/` | 533 MB | Python 3.13.0 environment | | | recreate | – | **Local only** (replaced by `requirements.txt`) |
| `__pycache__/`, `MUJOCO_LOG.TXT` | < 1 MB | caches / warning log | | | no | – | **Safe to remove later** |

## 3. Files required to reproduce the four-main demonstration
- **Code** (54 files, all in place):
  - root: `build_scene.py`, `stringing_experiment.py`, `test_racket.py`;
  - `racket/generate_racket.py`, `racket_v3/generate_racket_v3.py`;
  - `stringing_machine/{tf7000,tf7000_two_rails,scene_tf7000}.py`;
  - `main_string/{ms_core,scene_main,slim_gripper,main_string_run}.py`;
  - `two_mains/{string_model,tm_core,scene_two,two_mains_run}.py`;
  - `tf7000_mains/{scene_tfm,tfm_run}.py`;
  - `four_mains/{scene_fc,fc_run,settle_start}.py`;
  - `reachability/{reachability_core,horizontal_setup}.py`, `turntable/turntable_setup.py`;
  - `six_mains/{six_run,six_run_fine,tail_method,tip_holder_test..5,hang_start_test,pull_through_test,single_push_test,transition_test,step_L_test,step_L_feasibility,validation,a9_carry_feasibility,test_clamp_m07,test_clamp_m07_finetip,m07_test,nhf_test,reserve_loop,m06_test,side_b_run,clamp_B_transfer_feasibility,replay_viewer,show_six}.py`;
  - `six_mains/diagnostics/{m07_feasibility/m07_feasibility,next_hole_first/loop_access}.py`;
  - `six_mains/experimental/side_b_manual/side_b_mains.py`;
  - `research_videos/final_mains_demo/make_final_demo.py`.

  The full list is in the inventory CSV (`required_to_run_or_replay = yes`).
- **Models:** `racket/*.stl|json`, `mujoco_menagerie/franka_emika_panda/`.
- **Data** (89 files, about 746 MB, `docs/audit/pack_mains.txt`; 14 stray old `after_A11` / `start_state` copies removed, see `docs/audit/EXCLUDED_STRAY_CHECKPOINTS.txt`):
  - every `frames_after_*.npz` in `step_L`, `m07`, `nhf`, `nhf_transfer`, `nhf_takeup`, `m06`, `side_b`, `side_b_manual`, `side_b_m10`, `side_b_m10r`;
  - the validated checkpoints `transition/after_A11`, `step_L/after_LC`, `m07/after_M4|M5a`, `nhf/after_T01`, `nhf_transfer/after_T06`, `nhf_takeup/after_TC` / `after_M07_partially_seated`, `m06/after_G3`, `side_b/after_X3`, `side_b_manual/after_I1`, `manual_end_B_initialization`, `after_S9E`;
  - `six_mains/results/six_recording_pull_through.npz` and `six_recording_transition_A11.npz`.

## 4. Files required to continue knot research
- **Code:** `six_mains/experimental/knot_physics_refined/` (refined string, grommet, scene), `knot_dual_panda/` (dual-Panda core and runner), `knot_dual_panda_official/` (5H placement, feed planner), `knot_final_assisted/` (corrected geometry, assisted Parnell), `knot_autonomous_final/` (tray variant, latest runs).
  - These import `four_mains/scene_fc.py` and the shared models, read-only.
  - Placement and plan JSONs live in each folder's `results/`.
- **Data** (11 files, 31 MB, `docs/audit/pack_knot.txt`):
  - `knot_final_assisted/{loose_parnell_init_1, loose_parnell_settled_1, final_robot_tightened_parnell_released_stable, robot_1_load_5N, robot_1_load_10N}.pkl` plus recordings;
  - `knot_autonomous_final/{dual_a1_after_H5r, dual_t3_after_F1}.pkl`, `states_t3.pkl`.
- **Integrity:** `six_mains/experimental/knot_physics_refined/baseline_hashes.sha256` (687 files).

## 5. Large files (GitHub: warning > 50 MB, hard limit 100 MB)

| File | Size |
|---|---|
| `six_mains/diagnostics/settingA/stroke_A/qpos_1ms.npz` | 302 MB |
| `research_videos/final_mains_demo/final_mains_demo.mp4` | 193 MB |
| `six_mains/diagnostics/settingA/stroke_B0/qpos_1ms.npz` | 151 MB |
| `four_mains/results/fc_recording.npz` | 122 MB |
| `six_mains/diagnostics/chatter_after_L3/qpos_1ms.npz` | 104 MB |
| `six_mains/results/six_recording_m07_try10_M5c_slide_escape.npz` | 102 MB |
| `six_mains/results/six_recording_m07_try7_M5c_liftplanner.npz` | 101 MB |

There are also 47 files between 50 and 100 MB, all NPZ, PKL or MP4. All of these are excluded from git by `.gitignore`. The largest file the replay needs is 41.6 MB.

## 6. Uncertain
- `reachability/scene_horizontal_arm_A.xml`, `scene_horizontal_arm_B.xml`, `scene_horizontal_best.xml`
- `strings/scene_cross_strings.xml`
- `turntable/scene_turntable_0deg.xml`, `scene_turntable_180deg.xml`

These are generated scene snapshots of the early planner studies. No code references them by name, but they are probably written by those studies' scripts. Keep them (1.6 MB) until confirmed.

## 7. Verification done during the audit (no physics, no planner, no rendering)

| Check | Result |
|---|---|
| Background processes | none (no python.exe running) |
| Protected hashes | **687/687 OK** (original and backup) |
| Fresh environment | `py -3.13 -m venv` + `pip install -r requirements.txt`: OK; `mujoco 3.15.0`, `numpy 2.5.3` |
| Replay viewer | `six_mains/replay_viewer.py --list` works in both the research and the fresh environment |
| Checkpoint loading | `tests/smoke_load_checkpoint.py`: model builds (nq 2961, 1694 geoms, 4–8 s); `step_L/after_LC`, `side_b/after_X3`, `side_b_manual/after_S9E` restore (exit 0); nothing written |
| Videos | the 4 presentation MP4s decoded by ffprobe (durations in `docs/PROJECT_PRESENTATION_SUMMARY.md`) |
| Secrets | none (regex for keys/tokens/passwords, `.env`, `.pem`, `.key`) |
| Personal data | Windows user name in absolute paths only; no e-mail address or real name |

## 8. Backup (complete, verified)
- **Location:** `C:\Users\farre\tennis-stringing-robot_BACKUP_2026-12-01\`
- **Contents:** a full copy of every file (tracked or not), including checkpoints, recordings, videos, `.venv` and `mujoco_menagerie`. **22,557 files, 2,117 folders, 15.575 GB**, copied with robocopy (0 failed, 0 skipped).
- **Log:** `C:\Users\farre\tennis-stringing-robot_BACKUP_2026-12-01.robocopy.log`
- **Manifest:** `C:\Users\farre\tennis-stringing-robot_BACKUP_2026-12-01.FULL_MANIFEST.sha256`, SHA-256 of all 22,557 original files. **Backup verified against it: 22,557 / 22,557 OK.**
- **Limitation:** the backup is on the same physical disk (C:, the only drive). Copy it to an external drive or cloud storage for disaster recovery.

## 9. Files added by this audit (new; nothing existing was changed)
- `README.md`
- `PROJECT_FILE_AUDIT.md`
- `PROPOSED_REPOSITORY_STRUCTURE.md`
- `requirements.txt`
- `.gitignore`
- `docs/DATA.md`
- `docs/PROJECT_PRESENTATION_SUMMARY.md`
- `docs/audit/` (`file_inventory.csv`, `pack_mains.txt`, `pack_knot.txt`, `imports.py`, `classify.py`)
- `tests/smoke_load_checkpoint.py`

## 10. Recommended cleanup list (only after approval; nothing has been removed)

| Item | Size | Why safe |
|---|---|---|
| `mujoco_menagerie/` except `franka_emika_panda/` | 2.45 GB | not referenced by any code; public upstream (`google-deepmind/mujoco_menagerie`), in the backup |
| `__pycache__/` dirs, `*.pyc` | ~3 MB | regenerated automatically |
| `MUJOCO_LOG.TXT` (root, experiments) | < 1 MB | regenerated warning logs |
| `research_videos/*/_parts/*.mp4` not in the protected list | small | render intermediates; joined MP4 exists |

Everything else is kept, either in the public repository or in the local research archive. Protected files are never removed.
