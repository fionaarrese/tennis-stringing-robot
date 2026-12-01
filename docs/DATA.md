# Data, checkpoints and videos (GitHub Release assets)

Git holds the code, models and documentation (about 90 MB). Checkpoints, recordings and videos are **GitHub Release assets** of release **`v1.0-presentation`**. That keeps them out of git history, and Releases allow up to 2 GB per asset at no cost (no LFS, no paid storage).

| Asset | Size | SHA-256 | Contents |
|---|---|---|---|
| `mains-replay-data.zip` | 746 MB | `dda8753ab0cc0292e159802f4c935a5742357ca350d19d103b27be810c2d915e` | 89 files (`docs/audit/pack_mains.txt`) |
| `knot-data.zip` | 31 MB | `b9e3b4edcb63f8275428889e1f29a02d8a5b0968c1ca064a91e21a0468ed97d2` | 11 files (`docs/audit/pack_knot.txt`) |
| `final_mains_demo.mp4` | 193 MB | `9fbd4fc09dfbce11977351757cde3bfc314393e4073637b55086aceb222dc2d4` | main-stringing demo, 3:05.5, 1920×1080 |
| `parnell_final_demo.mp4` | 11 MB | `334433eac4fca178637777120332f8ff748428b8e3d8db3ccb947d13f3055c7b` | hand-initialized Parnell, robot-tightened, 0:57.5 |
| `dual_panda_knot_demo.mp4` | 19 MB | `1f33ca22bc7c1dd4ff349881dde6e7e2ab060d9fb6d8f650f1c2198d69aa8c5e` | dual-Panda push, handoff, guided pull, no knot, 1:08.3 |
| `dual_handoff_diagnostic.mp4` | 3 MB | `8ff88860bc0d15ef3163541172e12fbf2975c85830bdfc8076902142c2784889` | dual-Panda handoff diagnostic, 0:38.1 |

**`mains-replay-data.zip`** contains:
- every `frames_after_*.npz` the replay viewer and the final video use: `step_L`, `m07`, `nhf`, `nhf_transfer`, `nhf_takeup`, `m06`, `side_b`, `side_b_manual`, `side_b_m10`, `side_b_m10r`;
- the validated checkpoints `transition/after_A11`, `step_L/after_LC`, `m07/after_M4`, `m07/after_M5a`, `nhf/after_T01`, `nhf_transfer/after_T06`, `nhf_takeup/after_TC` (= `after_M07_partially_seated`), `m06/after_G3`, `side_b/after_X3`, `side_b_manual/after_I1`, `manual_end_B_initialization` and `after_S9E`;
- `six_mains/checkpoints/start_state.pkl`;
- the recordings `six_mains/results/six_recording_pull_through.npz` and `six_recording_transition_A11.npz`.

**`knot-data.zip`** contains:
- `knot_final_assisted`: the hand-placed loose Parnell (init and settled), the robot-tightened released state, the 5 N and 10 N load states, and the init and robot recordings;
- `knot_autonomous_final`: `dual_a1_after_H5r`, `dual_t3_after_F1` and `states_t3`;
- `knot_dual_panda_short`: `states_s1`.

## Download and restore (PowerShell, from the repository root)
```powershell
$base = "https://github.com/fionaarrese/tennis-stringing-robot/releases/download/v1.0-presentation"
New-Item -ItemType Directory -Force _downloads | Out-Null
foreach ($f in "mains-replay-data.zip","knot-data.zip") { Invoke-WebRequest "$base/$f" -OutFile "_downloads\$f" }
# optional integrity check against the table above
Get-FileHash _downloads\*.zip -Algorithm SHA256
# the zips hold repository-relative paths (six_mains/checkpoints/..., six_mains/results/...)
Expand-Archive _downloads\mains-replay-data.zip -DestinationPath . -Force
Expand-Archive _downloads\knot-data.zip -DestinationPath . -Force
# videos go to their research_videos/ folders
$v = @{ "final_mains_demo.mp4"="research_videos\final_mains_demo"; "parnell_final_demo.mp4"="research_videos\knot_final_assisted";
        "dual_panda_knot_demo.mp4"="research_videos\knot_dual_panda_short"; "dual_handoff_diagnostic.mp4"="research_videos\knot_dual_panda" }
foreach ($k in $v.Keys) { New-Item -ItemType Directory -Force $v[$k] | Out-Null; Invoke-WebRequest "$base/$k" -OutFile "$($v[$k])\$k" }
.venv\Scripts\python.exe demo.py check
```
`_downloads/`, `*.pkl`, `*.npz` and `*.mp4` are git-ignored, so restored data never ends up in a commit.

Manual alternative: download the assets from the Release page in a browser. Unzip both zips **into the repository root** (Windows "Extract All…", choosing the repository folder), and put each MP4 into the folder shown above.

## Optional data (not in the Release)
- The replay viewer's phase labels come from three larger recordings that are not in the Release (92 / 102 / 69 MB). The viewer works without them.
- The complete research archive (about 16 GB: every attempt, failed run, diagnostic and per-step log) is kept privately by the author, with a verified SHA-256 manifest.
