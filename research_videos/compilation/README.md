# Compilation video: robot stringing challenges (2026-11-05)

`robot_stringing_challenges.mp4`: 56.6 s, 1920 x 1080, 30 fps, H.264.

| Time | Section | Source recording (read only, `six_mains/results/`) | Model used for drawing |
|---|---|---|---|
| 0–3 s | Title card | none (text card) | |
| 3–9 s | Set-up: robot threading M08 | `six_recording_tail_method_A7Tfail.npz`, steps A4–A6 | V-groove pads, 682-piece string |
| 9–17 s | 1. Gripper contact model: string trapped inside the thin fingertip pad block (A11) | `test_clamp_m07_recording.npz` + `test_clamp_m07.json` (trace) | original thin pads (`SLIM_PADS=thin`), 5 mm string |
| 17–25 s | 2. Numerical instability, 1 ms time step: arm jumps while holding still (A12, test D1) | `test_clamp_m07_vcross_recording.npz` + `test_clamp_m07_vcross.json` | V-groove + V crossing (`SLIM_PADS=vcross`), 5 mm |
| 25–33 s | 3. Stringing strategy: installed M09 drawn backward (B13) | `six_recording_run11_finetip_B13fail.npz` | V-groove, 2.5 mm tip at end A |
| 33–41 s | 4. String slipping from the gripper (B13) | same + `six_log_run11_finetip_B13fail.json` | same |
| 41–50 s | 5. Loose string management: free tail jams on the throat (A7T, first try) | `six_recording_tail_method_A7Tfail.npz` + `six_log_tail_method_A7Tfail.json` | V-groove, 682-piece string |
| 50–57 s | What we learned | none (text card) | |

Also in this folder:
- `robot_stringing_challenges_contact_sheet.png` (3936 x 1898): the set-up and the five failures, annotated.
- `stills/`: each contact-sheet image at 2560 x 1440. `annotated_*` has the arrows and labels; `raw_*` has none, for figure layouts.

**What is real and what is annotation**
- Every moving image is a recorded MuJoCo state. Nothing was re-simulated or animated.
- Annotations, added afterwards:
  - amber arrows and labels;
  - captions, cards and the measurement panel;
  - see-through fingertips in close-ups (rendering only);
  - a darker string colour;
  - yellow paint on recorded string pieces (end A's tail; marks on M09).
- Measurement panel values are measured on each recorded frame: overlaps from MuJoCo contact distances, lengths along the string, hand displacement. Values marked "(log)" come from the run logs. Forces are not stored in the recordings; the "(log)" force for sections 1 and 2 is the logged sample taken every 50 ms.

**Limitations**
- The recordings have 30 frames per second, so the slow-motion parts (0.04–0.08x) repeat frames. In section 2 the arm jump happens between two recorded frames.
- In section 5 the deepest overlap visible in the frames is about 1.2 mm. The 2.11 mm peak happened between frames and comes from the run log.
- Section 1 shows the thin-pad run of 2026-11-02, re-drawn with `SLIM_PADS=thin`. The regenerated thin-pad test matched the original in all 252 logged samples (`sixteen_mains/stage2/RESULTS.md`, test B).

**To re-make the files** (from the project folder)
```
.venv\Scripts\python.exe research_videos\compilation\render_clips.py thin     (also vcross, tail, old)
.venv\Scripts\python.exe research_videos\compilation\compose_compilation.py
```
