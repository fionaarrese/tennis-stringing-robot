# Proposed Repository Structure (for approval)

## Recommendation: keep the working layout, add a clean front door

The suggested `src/ models/ experiments/` refactor is **not recommended**. The audit (`PROJECT_FILE_AUDIT.md`) found three reasons:

1. **Cross-folder imports.**
   - The validated code imports across 12 folders through `sys.path.insert(0, str(HERE.parent / "<folder>"))`, and run classes inherit step by step (`fc_run` → `six_run` → `tail_method` → `tip_holder_test…5` → `transition_test` → `step_L_test` → `m07_test` → …).
   - Moving any of these 54 files breaks imports.
2. **Path-bound data.**
   - Checkpoints, replay data and renderers find their data through paths relative to the script (`six_mains/checkpoints/<run>/…`, `six_mains/results/…`).
   - The protected-hash manifest and the 333 KB research log also cite these paths.
3. **Fidelity.** The point of the repository is to show the *validated* runs exactly as executed. Re-validating after a refactor would mean hours of physics, which this task excludes.

The clean structure is therefore achieved with **documentation, `.gitignore` and Release assets**, not file moves.

## Public repository (branch `presentation`), about 88 MB, 1,317 files

```text
tennis-stringing-robot/
├── README.md                         ← new: overview, architecture, results, install, run
├── PROJECT_FILE_AUDIT.md             ← new
├── PROPOSED_REPOSITORY_STRUCTURE.md  ← new (this file)
├── requirements.txt                  ← new (verified in a fresh venv)
├── .gitignore                        ← new
├── LICENSE                           ← to add (your choice of licence)
├── docs/
│   ├── PROJECT_PRESENTATION_SUMMARY.md
│   ├── DATA.md                       ← Release assets and how to install them
│   └── audit/                        ← file_inventory.csv, data-pack lists, audit scripts
├── tests/
│   └── smoke_load_checkpoint.py      ← no-physics smoke test (verified)
│
├── mujoco_menagerie/franka_emika_panda/   (models/panda: vendored, Apache-2.0, with LICENSE)
├── racket/  racket_v3/  solidworks/        (models/racket: generator + active data; references excluded)
├── stringing_machine/                      (models/tecnifibre: TF7000)
├── main_string/  two_mains/  tf7000_mains/  four_mains/   (core: gripper, IK/planning, string model, scene/runner)
├── six_mains/                               (experiments/main_stringing: the validated chain)
│   ├── *.py                                  validated chain, validation.py, replay_viewer.py
│   ├── results/HANGING_START_RESULTS.md      full research log (+ small JSON results)
│   ├── diagnostics/                          analysis code and RESULTS.md (big dumps excluded)
│   └── experimental/
│       ├── side_b_manual/ side_b_m10/ …      M09 (validated), M10 experiments
│       └── knot_*/                           (experiments/knot_tying)
├── research_videos/                         renderers, DEMO_SUMMARY / VIDEO_CAPTIONS, curated screenshots
└── reachability/ turntable/ strings/ gripper_study/ sixteen_mains/   planner studies
```

How the suggested names map onto the real folders:

| Suggested name | Real folder(s) |
|---|---|
| `models/panda/` | `mujoco_menagerie/franka_emika_panda/` |
| `models/racket/` | `racket/`, `racket_v3/` |
| `models/tecnifibre/` | `stringing_machine/` |
| `models/string/` | `two_mains/string_model.py`, `knot_physics_refined/kpr_model.py` |
| `src/` | `main_string/`, `two_mains/`, `four_mains/`, `stringing_machine/` |
| `experiments/main_stringing/` | `six_mains/` |
| `experiments/knot_tying/` | `six_mains/experimental/knot_*` |
| `results/`, `media/` | Release assets plus `research_videos/` |

The README's layout table explains this mapping.

## Excluded from git and kept locally (full archive plus backup)

| Excluded | Size | Where it lives |
|---|---|---|
| `*.pkl`, `*.npz`, `*.npy` (checkpoints, recordings, 1 ms dumps) | ≈ 10 GB | local; **validated / replay subset as Release assets** (`mains-replay-data.zip` ≈ 746 MB, `knot-data.zip` ≈ 31 MB) |
| `*.mp4`, `*.webm`, `_parts/` | ≈ 0.9 GB | local; **4 presentation videos as Release assets** (224 MB) |
| `six_mains/results/six_log_*.json` (170 per-step logs) | 1.1 GB | local |
| research PNG/JPG figures (except curated screenshots) | ≈ 190 MB | local |
| `backups/`, `milestones/`, `videos/`* | ≈ 550 MB | local (frozen copies) |
| `racket_v3/reference/*.pdf, *.jpg` | 0.7 MB | local only: third-party copyright |
| `mujoco_menagerie/` other robots | 2.45 GB | not needed (public upstream) |
| `.venv/`, caches, `MUJOCO_LOG.TXT` | 0.5 GB | recreated from `requirements.txt` |

\* `videos/` contains only MP4/WebM plus 3 small files; it is effectively excluded.

## Proposed GitHub publication strategy
1. **Repository:** your GitHub repository. None is configured locally (this folder is not a git repo), so I need the URL, or your permission to create one in your account.
   - If an existing repository has history: clone it, add the files on a **new branch `presentation`**, and open a PR or push the branch. **No force-push and no history rewrite.**
   - If the repository is empty or new: initial commit on `main` (code and docs only), tag `v1.0-presentation`.
2. **Commits:** several descriptive commits:
   1. models and core;
   2. the validated main-stringing chain and replay;
   3. knot research;
   4. documentation and tests.
3. **Release `v1.0-presentation`** with the data packs and the 4 MP4s. This uses the free Releases quota (≤ 2 GB per asset), with no LFS and no paid storage.
4. **Before pushing:**
   - smoke tests in a fresh clone (install, `replay_viewer --list`, `tests/smoke_load_checkpoint.py` after unzipping the pack);
   - re-verify the 687 hashes in the research folder.
5. The research folder itself stays as it is. The public repository is built as a **separate clean working copy** (for example `C:\Users\farre\tennis-stringing-robot-public\`), so the research directory and its paths are never touched.

## Risks

| Risk | Mitigation |
|---|---|
| Moving files breaks imports / checkpoint loading | no moves; documentation-only structure |
| Hidden dependency missed by static analysis (computed `sys.path`) | whole `six_mains/` and `experimental/` code trees stay public; smoke tests in a fresh clone before pushing |
| Pickled checkpoints load only with this code and MuJoCo 3.15 | versions pinned in `requirements.txt`; data packs tied to release `v1.0` |
| Copyright of reference documents / trademarks | references excluded; README disclaimer for Wilson / Tecnifibre names |
| Personal path names (`C:\Users\farre\…`) in logs and docs | low risk; optionally scrub in the public copy only (the research copy stays unchanged) |
| Large binaries accidentally committed | `.gitignore`, plus a pre-commit size check (`git ls-files` > 50 MB = abort) |
| Single-disk backup | copy the backup to external or cloud storage |
