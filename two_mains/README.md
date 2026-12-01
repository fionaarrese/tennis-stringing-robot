# Milestone 2: two mains (M08, then M07) with one continuous string

**Result (version 2): passed in MuJoCo physics.** One Franka Panda with the slim steel fingertips strings
main M08 and then main M07 of the Wilson Blade 98 (16x19) with the same continuous string: out of M08-throat,
a short, tight turn around the outside of the throat bridge, in through M07-throat and out through M07-head.
All 16 steps pass, the robot touches nothing, and the string stays one piece.

Version 2 improves two things from version 1:
- the loose loop outside the frame is gone;
- the insertion through M07-head needs far fewer movements.

Version 1 is kept: its media and log are in `results/backup_v1/` and `videos/backup_v1/`, and its media
script is `make_media2_v1.py`.

| Output | File |
|---|---|
| Video (27.6 s, every part labeled with its speed-up) | `videos/two_mains_M08_M07.mp4` |
| Key moments | `results/two_mains_screens.png` |
| The turn around the frame | `results/bend_closeup_final.png`, `..._before_slack_removal.png`, `..._before_M07_pull.png` |
| Insertion through M07-head | `results/insertion_closeup.png` |
| Results log (every step, every measurement) | `results/two_mains_log.json` (= `two_mains_log_v2.json`) |
| Grip-force test (30 / 35 / 40 N) | `results/grip_force_test.json` + time series |
| String-model bend test | `results/bend_test.json` + pictures |

## Results: version 1 vs version 2

| | Version 1 | **Version 2** |
|---|---|---|
| Loop outside the throat bridge | 215 mm long, 87 mm out from the frame | **30 mm long, 12 mm out** |
| Insertion through M07-head | 6 pushes, 5 regrasps | **2 pushes, 1 regrasp** |
| String slid back while released during the insertion | about 4 mm x 5 = 20 mm | 4 mm x 1 |
| Tip out of M07-head at the end | 14.1 mm | 18.9 mm |
| String through the four holes, in order | yes | yes |
| Largest gap between neighbouring string pieces | 0.014 mm | 0.028 mm |
| Robot contacts with racket, clamp, feeder, table | 0 | 0 |
| Deepest string-frame overlap (contact model; string radius 0.625 mm) | 0.41 mm | 0.55 mm |

Final string route, measured from the tail: M08-head at 253 mm, M08-throat at 594 mm, M07-throat at
637 mm, M07-head at 974 mm.

## What changed in version 2 (plain language)

**1. Insertion through M07-head (step 14): 2 pushes instead of 6.**
- **Aim first.** The tip is lined up with the hole axis, and a short push puts it into the hole. The
  hole then guides the tip.
- **One regrasp, far enough back.** The hand then regrasps once, 36 mm behind the tip. That is exactly
  far enough for one push to finish the job.
- **Straighten the string, then push slowly.** Before pushing, the hand lifts the gripped string onto
  the hole axis, so the string between the fingers and the hole is straight. Version 1 pushed a
  sagging, S-shaped string, which buckled. The push is slow (3 mm/s instead of 8 mm/s) and runs in
  5 mm increments. After each one the robot checks that the tip moved with the hand, which is its
  buckling check.
- **Result:** the tip moved 27.9 mm for 28.5 mm of hand travel, with no buckling. Fewer releases also
  means less slipping back: every release lets the ~30 cm unsupported span sag, and that pulls about
  4 mm of string back out of the hole.
- **Answers to the questions:**
  - *Hold closer to the tip?* Yes, for the first push only: the 12 mm stub can be aimed, but a longer
    one droops too much to aim.
  - *Better alignment?* Yes, it is the main gain, both for aiming the tip and for straightening the
    string.
  - *More stable grasp?* One grasp now does most of the work.
  - *Slower insertion?* It helps, and the increments let the robot stop at the first sign of buckling.

**2. Taking the slack out of the loop (new step 15).**
- **Why the loop stayed loose.** In real stringing, M08 is already tensioned and clamped at this point.
  Here its far end runs free into the feeder. So pulling M07 drew new string through M08 instead of
  shrinking the loop.
- **What the robot does now.** With the clamp holding M07, it grips M08 inside the racket near the
  throat. It moves the gripped string onto the M08 hole axis, then slowly draws it back toward
  M08-head (5 mm/s, 2 mm steps near the end). The loop string slides back through M08-throat, and the
  excess (149 mm) leaves through M08-head toward the feeder.
- **When it stops.** At a 2 N pull force.
- **How it lets go.** A *controlled release*: the force-controlled gripper lowers its grip from 30 N to
  0.5 N over 3 s before opening. The string eases back only 3.8 mm and the loop ends 30 mm long.
- **What did not work (all kept in the results folder, as `*_try*` files):**
  - Gripping on the fingertip groove: the 10 mm string pieces wedged in the square-edged groove model,
    with huge contact forces that cancelled each other. The robot now grips 1.5 mm below the groove,
    on the flat face.
  - Pulling at an angle: the string pressed 0.9 mm into the inner edge of the hole. Hence the alignment
    with the hole axis.
  - Pulling to 3 N and opening the fingers at once: the tight loop sprang back in 0.1 s and cut through
    the wall between the M08 and M09 holes. This was a contact-model failure; the step said "ok", but
    the frame check caught it.
  - Pulling to 3 N with the slow release: no snap, but the string slid back 10 mm around the sharp hole
    edge, with a 1.3 mm overlap.
  - So the pull now stops at 2 N. That is about where the loop settles by itself anyway, since the
    stiffness of the bend balances against friction in the holes.
- **Why 30 mm and not tighter.** A real 1.25 mm polyester string is stiff in bending. Without tension,
  a pull the gripper can hold (a few N) can only bend it to a radius of roughly 10-15 mm. Lying flat
  against the frame needs string tension (tens of N), which comes with tensioning, not yet.

## Earlier fixes (version 1, still used)

1. **Next main:** M07, by the real sequence. Our half of the string goes M08 then M07, and the other
   half (the feeder tube) would do M09.
2. **String model:** 5 mm pieces near the tip bend smoothly around the frame.
3. **Clamp:** a simplified stringing-machine clamp holds M07 just inside the throat whenever the robot
   lets go.
4. **M07 pull (step 13):** done at 5 mm/s. At 20 mm/s the string snagged on the edge of M07-throat (5-19 N
   force spikes). Raising the grip force did not help.

## Is one Panda enough?

Yes, for this task, together with the simplified stringing-machine clamp. A real stringing machine has
clamps too. No second arm was needed.

## Limitations (honest)

- **String model:** rigid 5 and 10 mm pieces with bending springs (mass x100 with gravity compensation
  so the net weight is real). Friction values are estimates. In the tight turn the 5 mm pieces show as
  small corners.
- **Grip model:** the square-edged groove model is not a good model of a V-groove for the 10 mm pieces,
  so the robot grips on the flat face there.
- **Sensing:** the robot is told exactly where the string is (an ideal camera).
- **Racket and tension:** the racket is empty, and there is no tension, so the turn around the frame is
  as tight as an untensioned string allows. The clamp stays closed on M07 at the end.
- **Run history:** steps 1-13 are the validated run (checkpoints in `checkpoints/` and
  `checkpoints/opt1_speed5/`). Steps 14-16 of version 2 continue from the saved state after step 13
  (`checkpoints/v2/`). Restoring a saved state is exact, and the recording is one continuous history
  from step 1.

Re-run steps 14-16 of version 2 and the media:

    .venv\Scripts\python.exe two_mains\two_mains_run.py --from 14 --grip 30 --pull-speed 5 --load-dir two_mains\checkpoints\opt1_speed5 --save-dir two_mains\checkpoints\v2 --tag _v2
    .venv\Scripts\python.exe two_mains\make_media2.py _v2
