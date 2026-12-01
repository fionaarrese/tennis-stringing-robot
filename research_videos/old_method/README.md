# Old six-main method: comparison videos (2026-11-05)

These videos show the six-main method used up to step B13 of run 11. In this method the spare string (the reserve) was kept in the **middle** of the string, as a loop on the tray. All videos are rendered from recorded MuJoCo states. Nothing was re-simulated or animated by hand.

| File | Length | What it shows |
|---|---|---|
| `video1_previous_method_M09_drawn_back.mp4` | 20.5 s | Step B13 at 3x speed. The robot pulls end B across M10. The installed M09 string is dragged backward from the reserve (yellow marks on M09, cyan marks on the reserve). Counters on the frame, measured on each recorded frame: string pulled into M10, M09 drawn back, outside-loop length. |
| `video2_B13_failure.mp4` | 17.0 s | The B13 failure, labelled FAILED EXPERIMENT. Left: the M09–M10 loop around the throat bridge shrinks from 149 to 35 mm. Right: the Panda fingertips on end B; the string ahead of the fingers drops from 4.6 to 1.6 mm. The video speeds up less toward the end. |
| `video3_overall_old_simulation.mp4` | 14.3 s | The set-up (Franka Panda, Wilson Blade 98 v3, TF7000, 3.3 m string with its reserve on the tray), then the whole old run up to the B13 failure, sped up. |
| `screenshot_*.png` (2560 x 1440) | | With captions. The `raw_screenshot_*.png` files are the same images without captions, for figure layouts. |

**Sources (read only):**
- `six_mains/results/six_recording_run10.npz`: steps B1–A9, 5 mm string, 1 ms time step.
- `six_mains/results/six_recording_run11_finetip_B13fail.npz`: steps A10–B13, 0.5 ms time step, 2.5 mm pieces in the last 55 mm at end A.
- `six_mains/results/six_log_run11_finetip_B13fail.json`: step times and the failure numbers.

To re-make the files: `.venv\Scripts\python.exe research_videos\old_method\make_old_method_videos.py`

## Limitations (what the recordings cannot show)
- **Forces are not visible frame by frame.** The recording stores positions only. The 14 N pull force is the peak from the run log, not a live value.
- **The string does not visibly fall out.** The run stopped as soon as the check found the string leaving the grip, with 1.6 mm still ahead of the pads. The last frame is the last recorded state.
- **Colours are changed for visibility.** The string is drawn darker than in the run, and the yellow and cyan marks are paint on recorded pieces. Shapes and positions are unchanged.
- **The run 10 part may show the wrong fingertip blocks.** Steps B1–A9 are drawn with the current V-groove fingertip model; run 10 may have used an earlier fingertip-block variant. This only changes how the fingertips look, not the recorded motion.
- **The reserve overhangs the tray.** Part of the reserve loop reaches about 0.1 m past the side edge of the tray. Each 5 mm string piece's added inertia is gravity-compensated, so the string keeps only its real weight; held up by its bending stiffness, the overhang barely droops. This is what the simulation recorded; a real string would hang down more.
