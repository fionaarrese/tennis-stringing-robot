# Data, checkpoints and videos (GitHub Release `v2.0-final`)

Git holds the code, models, documentation and figures. Checkpoints, recorded states and videos are **assets of the
GitHub Release [`v2.0-final`](https://github.com/fionaarrese/tennis-stringing-robot/releases/tag/v2.0-final)**, which keeps
them out of git history (GitHub Release assets may be up to 2 GB each).

| Asset | Size | SHA-256 | Contents |
|---|---|---|---|
| `mains-replay-data.zip` | 746 MB | `dda8753ab0cc0292e159802f4c935a5742357ca350d19d103b27be810c2d915e` | four-main replay frames, validated checkpoints and recordings (89 files, `docs/data/pack_mains.txt`) |
| `knot-overhand-data.zip` | 132 MB | `133ebfcc7ce42855ddbf9504058fa5c4809318b28e156a51b0cccf692c81ef39` | bimanual overhand chain: 32 checkpoints and 10 recordings (42 files, `docs/data/pack_knot_kbg.txt`) |
| `08_main_stringing_presentation.mp4` | 11 MB | `e1cc9a48ae5a9a0eaaf6b03a2e913ed8825cd0563a2effaec0925d00d6513a6f` | four-main presentation video, 0:49.5 |
| `final_mains_demo.mp4` | 192 MB | `9fbd4fc09dfbce11977351757cde3bfc314393e4073637b55086aceb222dc2d4` | full four-main recorded demo, 3:05.5 |
| `21d_bimanual_overhand_near_frame_progress.mp4` | 13 MB | `3687caf025ef555048408aa621d86eb5902ff63f8bf6c0031ef72ad6eef0121f` | bimanual overhand knot (selected experiment), 0:37.3 |
| `SHA256SUMS.txt` | | | checksums of the five files above |

`mains-replay-data.zip` is byte-identical to the asset of the same name in the earlier release `v1.0-presentation`.

## Download and restore (PowerShell, from the repository root)
```powershell
$base = "https://github.com/fionaarrese/tennis-stringing-robot/releases/download/v2.0-final"
New-Item -ItemType Directory -Force _downloads | Out-Null
foreach ($f in "mains-replay-data.zip","knot-overhand-data.zip","SHA256SUMS.txt") { Invoke-WebRequest "$base/$f" -OutFile "_downloads\$f" }
Get-FileHash _downloads\*.zip -Algorithm SHA256          # compare with the table above
# the zips contain repository-relative paths (six_mains/checkpoints/..., six_mains/results/...)
Expand-Archive _downloads\mains-replay-data.zip -DestinationPath . -Force
Expand-Archive _downloads\knot-overhand-data.zip -DestinationPath . -Force
# videos
New-Item -ItemType Directory -Force research_videos\presentation_assets, research_videos\final_mains_demo | Out-Null
Invoke-WebRequest "$base/08_main_stringing_presentation.mp4" -OutFile research_videos\presentation_assets\08_main_stringing_presentation.mp4
Invoke-WebRequest "$base/21d_bimanual_overhand_near_frame_progress.mp4" -OutFile research_videos\presentation_assets\21d_bimanual_overhand_near_frame_progress.mp4
Invoke-WebRequest "$base/final_mains_demo.mp4" -OutFile research_videos\final_mains_demo\final_mains_demo.mp4
.venv\Scripts\python.exe demo.py check
```
`_downloads/`, `*.pkl`, `*.npz` and `*.mp4` are git-ignored, so restored data never enters a commit.

Manual alternative: download the assets from the Release page and unzip both zips **into the repository root** (Windows
"Extract All…", choosing the repository folder); put the videos into the folders shown above.

## Not included
- The replay viewer's optional phase labels come from three larger recordings that are not in the release; the viewer works
  without them.
- The complete research history (all attempts, negative results, diagnostics and per-step logs) is kept in a private,
  checksum-verified archive by the author.
