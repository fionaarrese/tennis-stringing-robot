# Third-party notices and licence review (2026-12-01; re-checked 2026-12-03 for release v2.0-final)

| Component | Where | Licence / status | Action taken |
|---|---|---|---|
| Franka Emika Panda MuJoCo model (DeepMind MuJoCo Menagerie, commit `0059d43`; derived from Franka Emika's `franka_description`) | `mujoco_menagerie/franka_emika_panda/` | **Apache-2.0**: redistribution allowed with the licence and notices | Vendored **unmodified** with its `LICENSE` and `README.md`. The other 86 Menagerie robots are not included. The slim V-groove fingertips are added by this project's code at build time; the model files are untouched. |
| MuJoCo | pip package `mujoco==3.15.0` | Apache-2.0 | Not redistributed; installed from PyPI |
| Python packages (numpy, pillow, imageio, imageio-ffmpeg, matplotlib, psutil, trimesh, manifold3d) | `requirements.txt` | permissive (BSD / MIT / HPND / Apache-2.0); imageio-ffmpeg downloads an FFmpeg binary (LGPL/GPL) at install time | Not redistributed; installed from PyPI |
| Racket reference documents and photos (Wilson stringing instructions PDF; retailer product photos) | not included (were in `racket_v3/reference/`) | third-party copyright | **Excluded.** Only `SOURCES.txt` (citations) and `reference_data.json` (numbers measured from them) are kept. |
| Racket geometry | `racket/`, `racket_v3/` | Project-made approximate reconstruction of a 16×19 frame from public dimensions | Published as research geometry. "Wilson", "Blade" and "Tecnifibre" / "TF7000" are trademarks of their owners; this project is not affiliated with or endorsed by them. |
| TF7000 stringing-machine model | `stringing_machine/` | Project-made simplified model (no manufacturer CAD used) | Published |
| Fonts used by the video renderers | `C:/Windows/Fonts/arial*.ttf` (system) | Microsoft | Not redistributed; renderers fall back to the default font elsewhere |
| Rendered videos and screenshots | GitHub Release assets / `research_videos/*/screenshots/` | Own work (rendered from this project's simulations) | Published |

**Project licence:** not chosen yet. Without a `LICENSE` file, the code is "all rights reserved" by default. Add one (for example MIT or Apache-2.0) before or after publishing, if you want others to reuse it.
