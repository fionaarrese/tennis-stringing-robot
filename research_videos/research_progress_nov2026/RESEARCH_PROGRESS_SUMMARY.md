# Robotic tennis stringing with one continuous string: research progress (November 2026)

## Objective
A Franka Panda autonomously manipulates a single continuous flexible string (3.3 m) to thread a tennis racket's main
strings. The setup is a Wilson Blade 98 on a Tecnifibre TF7000 stringing machine with two independent clamps. The
current stage is the **string division**: feed string through main M08 until the point 1,635 mm from end A sits at
M08-head (965 mm to feed), then close the central clamp (clamp B) there, so the string is split into two working
lengths.

## Methods
- **Simulation.**
  - MuJoCo 3.15, 0.5 ms timestep, Newton solver with 10 noslip iterations.
  - The string is 682 capsule pieces of 5 mm, 2.0 g each.
  - The fingertips are V-groove pads.
  - The unused string hangs freely; there is no artificial tray.
- **Threading strategy (validated).** Each step resumes from the previous step's saved checkpoint; a failed step is
  rerun from the last validated checkpoint.
  - Push the tip through a hole.
  - Release, reach over the frame, grasp the exposed tip inside and pull it through.
  - Carry the tip around the frame to the next hole.
  - Push it past clamp A, which then holds the tip (57.6 N).
- **String division by repeated pulling.**
  - The Panda grasps the loop's M08 leg about 12–26 mm outside M08-throat.
  - It pulls about 150 mm, releases in place (fingers open wide, then lift 50 mm) and grasps again.
- **Reach-based settling before every grasp.**
  - String within 30 mm of the next grasp point must move slower than 5 mm/s.
  - String moving elsewhere is acceptable only if its observed 3 s range, plus 10 mm, clears the planned hand path.
- **Adaptive motion planning.**
  - Before each stroke, the pull line is planned from the string's current shape: IK, collisions with the frame,
    robot and string, and clearance from the moving loop.
  - Ten pull lines are tried in order; sideways candidates were added in the latest run.
- **String-tracking grasp.**
  - Before closing, the fingers' V-grooves are aligned with the measured string direction.
  - During the pull, the wrist turns at most 2° per move so the grooves keep following the leg from the hole to the
    hand.
- **Fingertip contact Setting A, from step L4 on.**
  - Finger–string contact damping ratio 2.0 instead of 1.0; time constant (2 ms) and impedance unchanged.
  - Earlier checkpoints keep the original contact.
- **Safety limits, unchanged throughout.** A breach stops the run.
  - 0.625 mm string–frame overlap.
  - 1 mm grip slip.
  - 4 N pull force.
  - 300 N grip crush.
  - 1 N robot-on-loose-string contact.
  - No robot–solid collisions.

## Quantitative results
| Stroke | Step | Fed through M08 | Slip in grip | Max pull | Loop after |
|---|---|---|---|---|---|
| 1 (fixed wrist) | L2 | 154.0 mm | 0.19 mm | 0.36 N | 432 mm |
| 2 (string-tracking) | L2 | 154.7 mm | 0.00 mm | 0.24 N | 586 mm |
| 3 | L3 | 153.2 mm | 0.07 mm | 3.01 N | 739 mm |
| 4 (Setting A) | L4 | 152.9 mm | 0.01 mm | 0.15 N | 891 mm |
| 5 (Setting A) | L5 | 151.0 mm | 0.06 mm | 0.17 N | 1,041 mm |
| 6 (sideways pull, 15 mm release) | L6 | 152.1 mm | 0.04 mm | 0.41 N | 1,192 mm |
| 7 (final, after pre-settling) | L7 | 46.5 mm | 0.07 mm | 0.16 N | 1,241 mm |
| **Total, validated** | | **965.0 / 965 mm (100 %)** | | | |

- **Tip in clamp A:** moved at most 0.02 mm. There were no robot–solid collisions.
- **Contact stability.** Same start state, same grasp:
  - The original contact chattered: ±0.13 mm at about 250 Hz, normal force 12–90 N.
  - Setting A was stable: 0.0001 mm peak-to-peak.
  - Full L4 stroke from the same checkpoint: the original contact slipped 1.37 mm and stopped at 55 mm fed; Setting A
    fed 152.9 mm with 0.01 mm slip.
- **L6, three attempts, each a separate run from `after_L5`.**
  1. Stopped before grasping: the open hand was parked inside the 1,041 mm loop, so the approach was −1.7 mm from the
     loop's swept range.
  2. With a planned retreat (up and back over M08-throat, 12.4 s, no string contact), the approach was clear (+48.7
     mm). But the loop lay on every straight pull line (best +4.2 mm).
  3. With sideways pull candidates, the planner chose +20°/rise 30° (11.2 mm clearance). The stroke fed 152.4 mm with
     0.04 mm slip and 0.41 N. During the release, the freed string recoiled into the open finger slot and pressed on
     the right finger with 5.09 N (limit 1 N), so the run stopped.
     - Recorded analysis: not a snag (0 mm drag, 0.004 mm overlap).
     - With the grooves turned 20°, 20 % of the recoil (back along the hole axis and up) went across the 5.6 mm
       finger gap, leaving 0.47 mm.
     - **The attempt-3 stroke succeeded, but that L6 step did not pass.**
  4. **Rerun with a wider release (15 mm per finger, planner-checked): L6 PASSED → `after_L6`.** The run is identical
     up to the release. After the release the robot touched the loose string with 0.0 N; the retreat took 10.9 s with
     no contact; the string slid back 0.14 mm.
- **L7, first try (same run as the L6 rerun): stopped at the settling check before grasping.**
  - After the 10 s limit, string near the grasp point was still moving 5.43 mm/s (limit 5 mm/s). No safety limit was
    breached, and the robot did not move.
  - Cause, from the recording: the 1,192 mm loop swings with little damping. Loop RMS speed fell from 35 to 9 mm/s in
    16 s; a frame contact at t 496.3 (overlap 0.32 mm, half the limit) re-excited it to 21 mm/s.
  - The wider release did not cause this. The loop moved less after it than after the validated L5 release.

- **L7 with pre-settling (run from `after_L6`): PASSED; LC: PASSED. The string division is complete.**
  - Pre-settling: the robot held still for 18.0 s until the loop's RMS speed was ≤ 5 mm/s twice. The unchanged 10 s
    check then passed in 3 s: 2.86 mm/s near the grasp; clearances 48.8 / 28.1 mm.
  - The final stroke fed 46.5 mm (slip 0.07 mm, 0.16 N) and stopped while holding at 1,634.8 mm (target 1,635.0).
  - Clamp B: a pre-motion check found it had to move 4.38 mm sideways to centre on the string; raised, it then clears
    the racket by 25.1 mm and the string by 1.1 mm. It closed while the Panda held the string: 27.9 N.
  - The Panda released, and clamp B alone held the division for 3 s: 0.00 mm movement (limit 1 mm).
  - **Side A** (end A → M08-head) **1,635.4 mm** (target 1,635.0); **side B** (M08-head → end B) **1,664.6 mm**.
  - No robot–solid contacts. Robot on loose string 0.0 N. Max string–frame overlap 0.337 mm (limit 0.625).
  - Final checkpoint: `six_mains/checkpoints/step_L/after_LC.pkl`.

## Limitations
- The string has about 200 times its real inertia at its real weight (mass scaling for numerical stability). Free
  motion is about 14 times slower than reality, so settling waits are long.
- The contact parameters were tuned numerically (Setting A) and validated in simulation only.
- The loop's shape changes with its length: after about 1 m it stands upright in the vertical plane of the hole axis
  and interferes with straight pulls. Both the retreat and the sideways candidates were responses to this.
- The 1 N incidental-contact limit is a provisional threshold; it does not separate a snag from a released string
  sliding out of open fingers.
- All results are from simulation; there has been no hardware validation.

## Next steps
1. With approval, thread the remaining mains from `after_LC`, using side A and side B.
2. Watch the long free loops. They swing with little damping (mass-scaled string), so pre-settling, retreats and
   frame contacts during waits will matter again.

## Materials (this folder)
- `research_progress_nov2026.mp4`: progress video, 1920×1080. It is rendered one part per process (`render_video.sh`).
- `string_division_complete.mp4`: short video of the L6 release, the final stroke and clamp B (`render_division.sh`).
- `division_screenshot_1`–`4`: final stroke, clamp B closed, division held, result card (2560×1440).
- `fig1`–`fig3`: figures.
- `screenshot_1`–`11`: annotated screenshots, 2560×1440.
- `FIGURE_CAPTIONS.md`: figure captions.
- Scripts: `make_progress_video.py`, `make_figures.py`, `progress_lib.py`.
- Detailed log: `six_mains/results/HANGING_START_RESULTS.md`.
