# Milestone 2 on the TF7000: M08 and M07 with one continuous string

**Result: passed in MuJoCo physics.** The Panda with the slim steel fingertips strings main M08 and then
main M07 of the Wilson Blade 98 v3. The racket is now mounted on the TF7000 model (`stringing_machine/`)
instead of the temporary stand, and the same continuous string is used. TF7000 clamp A holds the
string whenever the robot lets go.
- All 16 steps pass.
- The string runs through M08-head → M08-throat → M07-throat → M07-head, in that order.
- The loop outside the throat bridge ends 30 mm long and 11.7 mm out from the frame.
- The robot touches nothing: not the racket, the machine, the supports, the clamps nor the feeder.

One step failed on the first try and was fixed with one parameter (see "What failed"). Nothing earlier
was changed: milestones 1 and 2, the TF7000 folder and all earlier results and videos are untouched.

| Output | File |
|---|---|
| Video, 25.5 s: stringing M08 and M07 on the TF7000, close-ups of the gripper and clamp A | `videos/tfm_M08_M07_on_TF7000.mp4` |
| Key moments | `results/tfm_screens.png` |
| Close-ups: gripper, clamp A, final loop | `results/tfm_closeups.png` |
| Results log (every step, every measurement) | `results/tfm_log.json` (= `tfm_log_try2.json`) |
| Failed first attempt (kept) | `results/tfm_log_try1_step15_overlap.json` + recording |
| Scene / run / media | `scene_tfm.py`, `tfm_run.py`, `make_media_tfm.py` |

## Results: TF7000 vs Milestone 2 (temporary stand)

| | Milestone 2 v2 (stand) | **On the TF7000** |
|---|---|---|
| Steps passed | 16/16 | **16/16** |
| String through the four holes, in order (mm along the string from the tail) | 253 / 594 / 637 / 974 | **253 / 594 / 636 / 974** |
| Loop outside the throat bridge | 30.2 mm long, 11.8 mm out | **30.0 mm long, 11.7 mm out** |
| Tip out of M07-head at the end | 18.9 mm | 19.1 mm |
| Robot contacts (racket, machine, supports, clamps, feeder, floor) | 0 | **0** |
| Deepest string–frame overlap (limit = string radius 0.625 mm) | 0.545 mm | 0.574 mm |
| Deepest string–clamp overlap | — | 0.355 mm (clamp A jaw) |
| Slip of the string in the grip during the M07 pull (287 mm) | 3.6 mm | 3.6 mm |
| Pull-force spikes over 4 N during the M07 pull | 0 | 0 |
| Push / regrasp through M07-head | 2 / 1 | 2 / 1 |
| String sliding back when the robot lets go (clamp holds) | 0.1 mm | 0.8 mm |
| Clamp squeeze on the string | 25.8 N | 26.2 N |
| Slack drawn out of the loop (step 15) / slip-back on release | 149 mm / 3.8 mm | 141 mm / 3.4 mm |
| Grasps in total | 11 | 12 |
| Simulated time | 257 s | 259 s |

## What changed to fit the TF7000 (plain language)

1. **The racket now sits on the machine.**
   - Its strings are 1.045 m above the floor, up from 0.55 m.
   - The robot stands on a 495 mm pedestal, so it is still 0.55 m below the strings.
2. **The racket is turned to 270°, not 90°.**
   - At 90° the head of the racket points at the tension head.
   - Our string supply, a 1 m feeder tube running straight out of M08-head, would then pass right
     through the tension head.
   - At 270° the feeder lies over the free back end of the machine.
3. **The robot stands on the other side of the machine, at (−0.30, +0.10) m.**
   - Robot, racket and string are then placed relative to each other exactly as in Milestone 2:
     the whole layout is turned half a turn and lifted.
   - So the Milestone 2 motions still fit.
   - The only new obstacles are the machine's parts: cradle, 6 supports, both clamps and tension head.
4. **The same motions, re-planned for the new scene.**
   - All 16 steps are Milestone 2's code, unchanged: grasp, push, release, regrasp, pull, aim, slow
     pushes, loop tightening, slow release.
   - Every hole position is read from the new scene, and every motion is planned again with IK.
   - The planner now checks the robot against every machine part, with the machine as it really is:
     turntable locked at 270°, clamps at their spots.
5. **TF7000 clamp A replaces the temporary clamp.**
   - It works the same way: it closes before the robot lets go and opens after the robot regrasps.
   - In step 15 it holds M07 while the robot draws M08 back.
   - It stays closed at the end.
   - It holds M07 **11 mm** inside the throat. The TF7000 jaws are 4 mm thick, and at the machine's
     default 7 mm they would sit only 0.5 mm from the fingers while the robot works at M08-throat.
   - **Clamp B** was moved to an unused main (M12) so the M08 string could not catch on its open jaws.
   - These are settings of the machine model; its file was not changed.

## What failed on the way

- **First full run: steps 1–14 passed, step 15 stopped.**
  - The string pressed 0.66 mm into the inner edge of M08-throat, more than the 0.625 mm limit.
  - It happened at the moment the fingers closed on M08 inside the racket, 24 mm from the hole.
- **Why:**
  - The loose M08 string lies about 7–9 mm off its line there.
  - Closing the fingers on it, and moving it back onto the hole axis, levers it against the hole edge.
  - Milestone 2 showed the same effect at the same moment: 0.545 mm, just under the limit. It was
    marginal then, and slightly larger here.
- **Fix:** grip M08 35 mm inside the hole instead of 20 mm. The same sideways correction then bends
  the string at the hole edge at a gentler angle.
  - Steps 15–16 were re-run from the saved physics state after step 14. Restoring the state is exact,
    so the recording is one continuous run.
  - The string was not moved by hand and the racket was not changed.
  - The failed run is kept in `results/tfm_log_try1_step15_overlap.json`.

## Checks (as requested)

- **String through M08 and M07 in the right order:** yes. The four holes are passed at 253, 594, 636
  and 974 mm along the string from its tail.
- **Loop short and close to the frame:** 30 mm long and 11.7 mm out from the throat bridge, after the
  robot drew 141 mm of slack back through M08.
  - When the robot let go it grew back by only 3.5 mm.
  - It cannot lie flatter without string tension: an untensioned stiff string can only bend to a
    radius of about 10–15 mm.
- **Slipping:**
  - 3.6 mm in the grip over the 287 mm M07 pull, the same as Milestone 2.
  - 0.8 mm of slide-back when the robot lets go with clamp A holding.
  - 4.9 mm in the grip while drawing M08 back in step 15. There were two short pull peaks just over
    4 N (max 4.4 N), the force at which the string starts to slide in the fingers.
- **Collisions:** 0 robot contacts with the racket, machine, supports, clamps, feeder or floor during
  the whole run. Every motion was planned collision-free and then checked again in physics.
- **Penetration:**
  - Deepest string–frame overlap: 0.574 mm, during a lift in step 11.
  - Deepest string–clamp-jaw overlap: 0.355 mm.
  - Both are under the string radius, so no significant penetration.
  - The log also shows the string up to 2.4 mm from the axis of M08-throat. That is not penetration:
    Milestone 2 showed the same 2.4 mm. The figure includes points where the string turns sharply
    around the frame edge just outside the hole.

## Limitations (honest)

- **Machine shape:** only the overall size of the TF7000 is confirmed. The cradle, supports, clamps
  and tension head are estimated shapes (see `stringing_machine/README.md`).
- **String model:** rigid 5–10 mm pieces with bending springs; friction values are estimates.
- **No tension:** the racket is empty and untensioned, and the tension head is not used yet.
- **Ideal sensing:** the robot is told exactly where the string is.
- **The turntable stays locked at 270° for the whole sequence.** It is not turned while the string is
  threaded, because the feeder is fixed in the world.
- **Clamp A only holds the light, untensioned string** (about 26 N squeeze). Holding tensioned string
  (200+ N) has not been tested.
- **The feeder is not part of the real machine.** It is the stand-in for the other half of the string,
  as in milestones 1–2.

## Re-run

    .venv\Scripts\python.exe tf7000_mains\tfm_run.py --tag _try1                       (steps 1-16; step 15 fails at 20 mm)
    .venv\Scripts\python.exe tf7000_mains\tfm_run.py --from 15 --snug-grip-mm 35 --tag _try2
    .venv\Scripts\python.exe tf7000_mains\make_media_tfm.py

(The first full run was saved without a tag and then renamed to `_try1_step15_overlap`. Checkpoints for
every step are in `checkpoints/`. The steps 1–14 run takes about 4 minutes, one core.)
