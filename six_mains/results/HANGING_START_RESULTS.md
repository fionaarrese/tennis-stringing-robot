# Realistic start without tray and feed guide (2026-11-12)

## Aim
Remove the artificial supports from the simulation, i.e. the white tray and the feed guide, which a real Tecnifibre TF7000 does not have. The unused string should hang naturally beside the machine. Then rerun the two-clamp experiment in the two-rail TF7000 model:
- clamp B is the fixed central clamp, holding end B on M09 at the head;
- clamp A is the movable tip holder.

## Start state ("stringer-prepared")
- End B is already inserted into M09-head and held by the fixed TF7000 clamp.
- The Panda holds end A 15 mm from its tip, in front of M08-head.
- The unused middle of the string, 2.6 m of the 3.3 m, hangs beside the head end of the machine.
- The state is built from the saved state after step A1, with the tray and guide collisions switched off.
- Script: `six_mains/hang_start_test.py --settle`.
- Results: `results/hang_start_settle.json` (valid start) and `results/hang_start_settle_try1_drag0995.json` (first attempt).

| Quantity | Value |
|---|---|
| Natural fall of the string to the floor (unchanged physics) | ~6 s simulated, peak speed 413 mm/s |
| Speed halving time after landing (natural damping) | 2.6 s |
| Simulated mass per metre / real weight per metre | 412 g/m / ~2 g/m (mass scale ~200 with gravity compensation) |
| Consequence | free motion under gravity runs ~14x slower than real; the hanging loop's pendulum period is ~28 s instead of ~2 s |
| Setup drag, try 1 (x0.995 per ms = 5 /s) | ~11x stronger than needed for the fastest settling: after 40 s the string was still creeping (38 mm/s and rising in the check) -> rejected |
| Setup drag, try 2 (x0.9995 per ms = 0.5 /s, near-critical) | at rest after 28 s simulated (8 min of computing) |
| Check, 5 s with unchanged physics | largest movement 3.7 mm (limit 5 mm), ~1 mm/s creep |
| Racket supports | no contact at all (no wrapping) |
| Robot | contact only at the grip on end A |
| Tangling | 0 places where the string touches itself |
| String-frame/support overlap | 0.002 mm |
| Ends | end A slip in the fingers 0.002 mm; end B in the fixed clamp 0.0 mm |
| Floor | the string just reaches it (4 contacts) |

**Is the damping realistic?** The string's own joint damping is very small. The long settling time in the simulation mainly comes from the mass scaling: the string has about 200 times its real inertia but only its real weight. A real string of the same length would swing about 14 times faster and come to rest within seconds. The setup drag is used only to reach the starting state and is switched off before the robot starts.

## Robot steps from the new start
- Script: `six_mains/hang_start_test.py`.
- Results: `results/six_log_hang_start.json` and `six_recording_hang_start.npz`.

**A2 (push end A's tip through M08-head): stopped at the first regrasp.**
- **First push stroke: correct.** The tip moved 31.7 mm and ended 11 mm inside the hole, with no slip.
- **After the release, the string next to the hole moved about 4 mm.** It lifted by 1.5 mm and shifted to the side. The open fingers leave only ~2 mm per side, so they closed on nothing.
- **Cause:** behind the fingers the string now hangs down instead of lying level on the tray, so the fingers hold it bent. When they let go, the bend springs back.
- No limit was exceeded. The deepest string-frame overlap was 0.594 mm (limit 0.625 mm), at the hole edge during the push.
- A3–A11 and Step L were not reached.

## Meaning
- Removing the artificial supports changes the start of the task. The hanging string now loads the string at the grip.
- The insertion steps were developed with the string lying level and need a regrasp that adapts to where the string really is after a release.
- The two-clamp parts of the strategy (tip holding, loop feeding) are not affected by this result but have not been rerun from the new start yet.

## A2 failure, measured from the recording (corrected explanation)
- Video: `research_videos/adaptive_regrasp/video_A2_failed_regrasp.mp4`. Screenshot: `screenshot_A2_failed_regrasp.png`.
- Earlier I described this as a ~4 mm sideways shift. The frame-by-frame measurements show it is a **drop**.
- **At the release**, the string springs about 1.2 mm downward.
- **Then the open hand slides 14 mm back** along the old hole axis. Behind the grip the string hangs down, so at the new grip point it lies **3.7 mm below the finger-pad centre** and only 0.2 mm to the side.
- The fingertips reach about 3 mm below the pad centre, so they close above the string: 0 N on both fingers, according to the run log.
- **The tip did not slide back:** it went from 10.9 to 11.4 mm inside the hole.
- The recording ends as the slide back ends; the 0.5 s finger closing was not saved.

## Adaptive regrasp, first try (A2 only)
- Script: `six_mains/adaptive_regrasp_test.py`. Results: `results/six_log_adaptive_regrasp.json`.
- **The method:**
  1. lift the open fingers 8 mm clear;
  2. measure the string's real position and slope 14 mm further back along it;
  3. turn the fingers to match and move above it;
  4. come down slowly to 3 mm above it, measure again, re-centre;
  5. check that the approach did not push the string;
  6. close;
  7. stop if the tip slid back more than 2 mm.
- **Result:** the collision check stopped the slow descent before any contact, because the right fingertip would hit the TF7000 head support post (`post_head_R`).
- **Reach check on the recorded string** (inverse kinematics plus collision check, no simulation):

| Grip point behind the current pad | String below the string plane | Slope | Reachable without collision |
|---|---|---|---|
| 0–4 mm | 1.3–2.1 mm | 10–12° | no: head support pad |
| 8–14 mm | 2.9–4.4 mm | 13–15° | no: head support post (top 4.5 mm below the plane) |
| 18–50 mm | 5.4–17.7 mm | 16–25° | yes (fingers open and closed) |

- **Meaning:** the head support posts of the TF7000 cradle sit directly under the place where the hanging string must be re-gripped during the push strokes. A realistic regrasp has to take the string beyond the posts, at least 18 mm back, where it already slopes downward.

## Pull-through A2: geometry and IK check (no physics)
- Script: `six_mains/pull_through_feasibility.py`. Results: `results/pull_through_feasibility.json`.
- **Idea:** push the tip only until it comes out of M08-head on the inside, then grasp it inside the racket and pull it through.
- **Measurements:**
  - M08-head is 13.4 mm long.
  - At the hanging start the tip is 34.2 mm short of the hole's inner end (exit).
  - With the 15 mm grip, the recorded push ended with the tip **1.9 mm short of the exit**: it never came out. The pad must stay 4 mm from the frame, so one stroke can move the tip at most about 11 mm past the entry.
  - The free tip stayed in place in the hole (11.49 to 11.44 mm past the entry).
- **Reach inside:** the robot moves over the frame, comes straight down open and closes. This is collision-free for pad centres 4–20 mm past the exit, with no contact with the frame, the TF7000, fixed clamp B on M09 or the string.
- **String needed:** for a grasp 4 mm past the exit (the usual frame clearance), the tip must stick out 9.5 mm past the exit. That is pad half width 2.5 mm plus 3 mm margin, or 22.9 mm past the entry. One push stroke then needs the fingers to hold the string at least 27–28 mm behind the tip. This is still inside the 37 mm of string hanging past the tray edge in the original setup.
- **Support posts:** the head posts and pads are outside the frame (y −181/−190 mm, entry at −177 mm). The pull-through grasp is inside (past −164 mm), so it never comes near them.
- **Buckling:** Euler load of the free span (string fixed in the fingers, guided by the hole; EI = 4.8·10⁻⁴ N·m² from the model, close to a real 1.25 mm polyester string):
  - 15 mm span: 43 N;
  - 30 mm span: 10.8 N;
  - 50 mm span: 3.9 N.

## Pull-through A2 (physics test, A2 only)
- Script: `six_mains/pull_through_test.py`.
- Results: `results/six_log_pull_through.json`, `six_recording_pull_through.npz`, `results/pull_through_settle.json`.
- Checkpoint: `checkpoints/pull_through/after_A2.pkl`.
- Video: `research_videos/adaptive_regrasp/video_A2_pull_through.mp4`.

**Start.**
- The first grasp (A1, original tray setup) takes end A 30.0 mm behind the tip; the tip is 20.7 mm in front of M08-head.
- The tray and guide are then removed and the string settles exactly as for the validated hanging start: setup drag ×0.9995 per ms, at rest after 25.5 s.
- 5 s check with unchanged physics:
  - largest movement 4.2 mm (limit 5);
  - the string rests against the left head support post, bending 19.3° there (no wrapping, limit 90°);
  - no robot contact away from the grip, no tangling, overlap 0.002 mm;
  - neither end moved in its holder.
- A first settling try used drag ×0.995 by mistake: the default value, not the validated one. It was still moving (133 mm in the check) and was rejected. It is kept as `*_try1_drag0995`.

**A2: four parts.**
1. **Push:** one push in 24 pieces of 2 mm.
   - Hand 46.4 mm, tip 46.4 mm, so the tip followed the hand 1 : 1.
   - The tip ended 12.2 mm past the hole's inner end.
   - Free string between the fingers and the hole: 30 mm shrinking to 4 mm. Largest sideways bow 0.01 mm, so no buckling.
   - Slip in the grip 0.002 mm.
   - Pad 4.3 mm from the frame.
2. **Release outside**, lift and 1 s alone: the tip did not slide back (12.2 → 12.7 mm out).
3. **Inside grasp:** the hand moved over the frame and came down beside the exposed tip without touching it. The tip moved 0.19 mm during the approach.
   - The pads closed 3.6 mm past the hole's inner end, 9.2 mm behind the tip, at 30 N per finger.
   - No contact with the head support posts, which are on the outside.
4. **Pull through:** the hand pulled 21.1 mm along the hole and 21.2 mm of string came through.
   - Pull force at most 0.15 N, slip in the grip 0.001 mm.
   - Tip now 33.8 mm inside the racket, held by the fingers inside. This is the same situation as after the original A4, which had 30 mm inside.

**Whole step.**
- No robot collisions.
- Deepest string-frame overlap 0.314 mm (limit 0.625 mm), at the hole's inner edge during the release.
- Largest finger force 70 N (limit 300 N).
- Largest bend between string pieces 2.5°.

## M08 -> M07 transition from the pull-through A2: A4P and A5 pass, A6 stops (new problem)
- Script: `six_mains/transition_test.py`. Results: `results/six_log_transition.json`, `six_recording_transition.npz`.
- Checkpoints: `checkpoints/transition/after_A4P.pkl`, `after_A5.pkl`.

**A4P: compatibility step.**
- After the pull-through, the fingers held the string 9.2 mm behind the tip. The validated A6 needs at least 32 mm for one push; the validated run had 38.3 mm.
- A4P therefore pulled 10 mm more, released, and regrasped with the validated A4 grasp (4 mm past the inner end of M08-head).
- Result: 41.9 mm behind the tip, 30 N per finger. The tip moved back 0.6 mm while not held.

**A5: pulled 278.8 mm across the racket.** Slip 0.013 mm, overlap 0.13 mm.

**A6: stopped by the overlap limit (0.81 mm against 0.625 mm).**
- The free 42 mm end of the string ahead of the fingers points **9.9° upward**, so the tip arrived **7.3 mm above** the M08-throat hole. It hit the inner frame wall above the hole, then bent and climbed over it:
  - hand 40 mm, tip only 11 mm;
  - slip in the grip 2.9 mm, bend 9°;
  - overlap 0.81 mm at the inner end of M08-throat, 9.9 mm above the string plane.
- **Cause: the hanging string.** After the release in A4P, the string hanging outside pulls the outer end down, and the string pivots in M08-head like a lever, so the inner free end tilts up (tip 10 mm above the plane, 45 mm inside). The fingers then grasped it with that tilt and kept it through A5.
- In the validated tray run the outside string lay level on the tray: the tip was 0.01 mm from the plane after A5.
- **Proposed correction, not yet run:** measure the direction of the free end and turn the hand down by that angle, so the free end lies on the throat-hole axis during the push. This is the same tilted-insertion idea that fixed A9 at M07-throat.
- **IK and collision check of the whole push, no physics:**

  | Hand turned down | Result |
  |---|---|
  | 7.9° | free of collisions |
  | 9.9° | free of collisions |
  | 11.9° | left finger hits the racket frame at the end of the push |

## Aimed A6, then A7–A8 pass; A9 stops (new problem)
- Results: `results/six_log_transition.json`, `six_recording_transition.npz`. Earlier tries are kept as `*_A6fail` and `*_A6fail2`.
- Checkpoints: `checkpoints/transition/after_A6.pkl`, `after_A7.pkl`, `after_A8.pkl`.

**Reusable alignment** (`transition_test.py`: `grip_chord`, `string_rot`, `aim_string`).
- It measures where the free end of the string sits in the hand: the pad → tip line, in the hand frame.
- It turns the hand in steps of at most 2° until that free end, not the hand, points along the hole axis, with the tip on the axis.
- A9 and A10 use the same measured free end for their 14° tilted insertion.

**A6, aimed.**
- The free end sat 9.99° up in the hand; the hand turned 9.99° in 5 steps; the tip ended 0.02 mm off the hole axis.
- Try 2 was refused by the planner, with no contact: with the hand turned down, the full push to 4 mm from the frame would bring the left fingertip into the frame.
- Try 3 pushes only as far as needed (36.0 mm, ending 7.9 mm from the frame): the tip moved 36.0 mm with the hand, slip 0.0 mm, and ended 18.0 mm out of M08-throat. Overlap 0.034 mm.

**A7:** the tip stayed out 17.8 mm.

**A8:** pulled 174.5 mm out of M08-throat (195.9 mm outside the throat), regrip 47 mm behind the tip, overlap 0.21 mm.

**A9: stopped by the overlap limit (0.81 mm against 0.625 mm) while the hand carried the tip around the frame.**
- Where: the string presses into the outer edge of M08-throat, 2.4 mm to the side, right where it leaves the hole (194 mm from the tip).
- The hand path is practically the same as in the validated tray run. The free end in the hand is only −2.1° (the aim changed the pose by about 2°).
- **The difference:** as the hand swings back toward the frame, the loop between M08-throat and the hand gets shorter.
  - In the tray run, about 13 mm of string slid back into M08-throat (203 → 190 mm outside), and the loop stayed smooth (deepest overlap 0.11 mm, elsewhere).
  - In the hanging run the string did not slide (195.9 → 195.4 mm). The extra string bent sharply where it leaves the hole and pressed into the edge.
- Why it no longer slides is not proven. Likely reasons: the string now hangs from M08-head (about 1 kg simulated hanging mass, because of the ×200 mass scale), and since A2 it touches the hole edges at slight angles.

## Pre-check of a shorter A8 pull (not run)
Measured on the validated tray-run recording of A9 (`six_recording_tip_holder2_transition.npz`). This is the string between M08-throat and the tip during the carry:

| Time (s) | Hand to M08-throat (mm) | String outside M08-throat (mm) |
|---|---|---|
| 106.0 | 154 | 203 (after A8) |
| 108.4 | 111 | **190** (13 mm slid back in while the hand swings back toward the frame) |
| 110.7 | 81 | 238 |
| 111.9 | 78 | 275 |
| 115.4 (end, in front of M07-throat) | 52 | **276** (86 mm dragged out through M08 during the carry) |

- **The carry first pushes the loop back** (it needs at most about 190 mm), **then needs about 276 mm** at its end. A8 supplies about 196–203 mm, so every carry drags about 75–80 mm through M08 in its second half.
- **With 15 mm less from A8, the drag grows to about 95 mm.**
- Earlier evidence (run 3, 2026-11-02, `six_run.py` A8 note): a 20 mm shorter pull made the carry drag the missing string through M08 under tension. Result: 0.94 mm overlap, and the string was pulled sideways into the fingertips, which jammed.
- **Conclusion:** the shorter pull would ease the first half of the carry and very likely fail in the second half. It was not run.
- **The root cause is the carry trajectory.** It first brings the hand back toward the frame (the loop must shorten), then away around the frame (the loop must lengthen), so string has to slide through M08 in both directions.
  - In the tray run it slid both ways freely.
  - In the hanging run it did not slide back (195.9 → 195.4 mm). The string hanging from M08-head is the likely reason; this is not proven.

## New carry: A8 (longer pull) and A9 (up and around)
- Validation, planner only (`results/transition_carry_validation.json`):
  - A8's 210 mm diagonal pull is reachable and collision-free.
  - The carry is collision-free with the hand turning to the −x side (70 segments plus the final lowering). Turning the other way hits a wrist limit.
  - The pad's distance to M08-throat starts at the loop length (239 mm) and only shrinks, down to 53 mm.
- Physics (`results/six_log_transition.json`; checkpoints `after_A8.pkl`, `after_A9.pkl`; the earlier A8 is in `checkpoints/transition/A9fail_try1/`).

**A8.**
- Pulled 260.6 mm; 282.3 mm out of M08-throat; loop 235.9 mm; regrip 47 mm behind the tip; slip 0.55 mm; overlap 0.20 mm.

**A9 carry: worked as intended.**
- The loop length changed only −1.1 to +0.3 mm, so **no string was pulled through M08 in either direction**.
- Tension on the grip at most 0.34 N; slip 0.20 mm; largest bend 12°.

**A9 final aim: not good enough.**
- After lowering in front of M07-throat, the tip was 5.7 mm above the hole axis.
- The three aim corrections did not converge: 5.7 → 7.3 → 12.4 mm.
- The long loop (236 mm) hangs right next to the hand (14 mm from the pad). Each correction set it swinging, so the free end wobbled ±3.5 mm sideways and −8 to +7 mm vertically, and the left finger touched the loop 3 times (about 180 mm from the tip).
- End state: tip 3.9 mm off the hole axis; free end 5.3° off the wanted direction; overlap 0.58 mm (limit 0.625).
- The step did not formally fail: A9 has no aim-accuracy limit; it had 0.0 mm in the validated run.
- **A10 was not run.**

## A9 rerun with "wait until still" aiming: fails the 0.5 mm limit (new finding)
- Results: `results/six_log_transition_A9aim2fail.json`. No checkpoint was saved, because the step failed.
- **Carry:** the same as before. Loop change −1.2 to +0.3 mm, pull on the grip at most 0.34 N.
- **The string end was still at every measurement:** it moved less than 0.2 mm per 0.5 s after 0.5 s of waiting, and once after 5 s. So swinging is **not** the main cause.
- **The free end turned inside the grip during the carry:** before the carry it pointed 3.6° up relative to the hand; after it, 11.1° up.
- The aim turned the hand 7.6° and then made 6 small corrections while the string was still. The offsets stayed at about 6–10 mm: 5.9, 6.3, 6.6, 6.6, 9.7, 7.8.
- **Final:** tip 5.6 mm off the M07-throat axis (limit 0.5 mm), so A9 failed by design. Overlap 0.26 mm.
- **Interpretation:** the 236 mm loop next to the hand bends the string at the grip. The two-finger pinch cannot hold the string's angle against that bending moment, so the string turns in the fingers whenever the hand moves. The tip's position then depends on the loop's shape, not only on the hand.
- In the validated tray run (loop 229 mm) the tip was aimed to 0.0 mm. There, the loop lay differently: it formed during the old carry and was not lifted over the throat.

## Where the string turns in the fingers (measured on the A9aim2fail recording)
- Video: `research_videos/string_rotation/video_A9_string_rotation.mp4` (22.5 s). Screenshots: `screenshot_A9_string_rotation_before_after.png`, `screenshot_A9_string_rotation_during_carry.png`.
- Angles are the string's direction relative to the hand's own axis (+ = up):

| t (s) | Behind the pinch | In the pinch | Just ahead of the pads | Free end (pad → tip) |
|---|---|---|---|---|
| 155.2 (start of carry) | +12.4° | +7.7° | +4.6° | +3.4° |
| 179.0 | +13.3° | +9.9° | +9.1° | +7.3° |
| 182.0 | +13.8° | +11.8° | +11.4° | +10.4° |
| 196.5 (in front of M07) | +12.1° | +12.2° | +12.3° | +11.1° |

- **Measured:**
  - The string turned about 4.5° inside the pinch.
  - The small bend at the front edge of the pads (about 3°) straightened out.
  - Behind the pinch the angle stayed at +12–14°, so the parts in and ahead of the pinch lined up with the string behind the fingers.
  - Most of the change happened between 179 and 182.5 s, when the hand was 145 → 128 mm above M08-throat, just after its half turn.
  - In front of M07-throat, the tip was 6.0 mm above the hole axis before any aiming.
- **Hypothesis, not measured (forces were not recorded):** the bending of the string between the loop and the fingers turns the string in the two-finger pinch.
- The run that had been started with the angle-and-position aim was stopped at the user's request after 26 of 70 carry segments. Nothing was saved; the console is kept as `run_console_transition_A9aim3_stopped_by_user.txt`.

## A9 with the angle-and-position aim: fails, and shows the hand cannot steer the free end
- Results: `results/six_log_transition_A9aim3fail.json`. No checkpoint was saved (the step failed).
- **Carry:** unchanged. Overlap in the step 0.18 mm, no robot-string touches.
- **Aim rounds:** the string was still each time (0.5 s wait).

| Round | Tip off the M07-throat axis | Free end vs hand | Hand turn then made |
|---|---|---|---|
| 1 | 6.02 mm (all of it up) | +11.1° | 7.5° down |
| 2 | 5.87 mm | +18.3° | 7.3° down |
| 3 | 6.10 mm | +25.5° | – (stopped: no improvement for 2 rounds) |

- **Measured:** every time the hand turned down, the string turned up in the fingers by almost the same angle. The free end kept practically the same direction in space, and the tip stayed about 6 mm above the hole.
- With the long loop next to the hand, the two-finger pinch behaves like a **pivot**: turning the hand does not turn the string.
- The direction of the free end is set by the string outside the fingers, i.e. the loop, not by the hand's angle.
- **Consequence:** aiming by turning the hand cannot work in this configuration. What has to change is the loop's shape at the end of the carry (option 2), or the hand's position, if the loop takes a better shape from there.

## New A9 carry ending: planner-only feasibility (no physics)
- Script: `six_mains/a9_carry_feasibility.py`. Results: `results/a9_carry_feasibility.json`.
- Start: the real after_A8 state (loop 235.9 mm). The "up and around" beginning is unchanged.
- **Loop shape when arriving in front of M07** (measured on the recordings):
  - Validated tray run (tip aimed to 0.0 mm): an **upright U hanging below** the string plane, outside the frame (y 3–116 mm, z −37…+15 mm). The string just behind the fingers was 6.5° to the hand; the free end 2.1°.
  - Failed run: a **flat U lying sideways** (x −71…−3 mm, z +2…+22 mm). Just behind the fingers 11.9°; free end 11.1°.

| Ending | IK + collisions | Pad–M08-throat distance | Clamp A (tip holder) | Racket frame |
|---|---|---|---|---|
| OLD (failed): turn over the throat (60 mm out, 150 mm up), down in front of M07 | ok | 233 → 52 mm, never grows | ≥ 63 mm | 4.8 mm (final pose) |
| B: turn while moving to 110 mm outside / 150 mm up, then down in front of M07 | ok | 233 → 52 mm, never grows | ≥ 63 mm | 4.8 mm |
| C: as B, then DOWN outside to 25 mm above the plane, then IN low to M07 | ok | 233 → 52 mm, never grows | ≥ 64 mm | 4.8 mm |
| B, turning the other way | IK fails (wrist limit) | – | – | – |

- Clamp B (M09-head) is more than 100 mm away in all versions.
- The hand turns the same way in all feasible versions, because the other way hits a wrist limit.

## A9 with ending C (physics): PASSED the 0.5 mm aim limit, with two caveats
- Results: `results/six_log_transition_A9C.json`, `six_recording_transition_A9C.npz`, `run_console_transition_A9C.txt`.
- Checkpoint: `checkpoints/transition/after_A9.pkl`.
- Video: `research_videos/string_rotation/video_A9_old_vs_endingC.mp4` (19 s) plus 3 screenshots.

**Carry:** 83 segments, IK and collisions as planned.
- Robot collisions: 0. Robot touches of the string: 0.
- Pull on the grip at most 0.45 N, slip 0.21 mm, largest bend 13°.

**Before aiming:**
- Loop 270 mm.
- Loop shape: flat, sideways to +x, x −11…+62 mm, y 4…129 mm out, z +2…+22 mm.
- String angles vs hand: behind the fingers 17.5°, in the pinch 17.0°, free end 13.3°.
- Tip 7.76 mm above the M07-throat axis.

**Aim** (angle and position, string still each round):
- Round 1: 7.73 mm off; the hand turned 9.7° down.
- Round 2: **0.09 mm** off, and the free end stayed at 13.4° in the hand, so this time the string followed the hand.
- Final check after the string came to rest: **0.22 mm** off the axis (limit 0.5 mm); tip 5.8 mm in front of the hole.

**Caveats:**
1. **The loop did not hang down** as hoped; it again lay flat, now on the other side. The prediction that ending C would make the loop hang below was wrong. Why the pinch held the angle this time is not established; forces were not recorded.
2. **String slid through M08 after all:** the loop grew by 34 mm (236 → 270 mm) while the hand went down outside the frame (t 183–192 s), at no more than 0.45 N on the grip. Nothing slid back.
   - The deepest overlap of the step, 0.53 mm (limit 0.625 mm), was where the low loop rests on the racket's throat/handle area, about 130 mm outside M08-throat, 10 mm above the string plane.

**Old ending, for comparison:** free end 11.1°, tip 6.0 mm off before aiming, 6.1 mm after (failed).

## A10: push into M07-throat (2026-11-13), stopped by the planner

Start: `checkpoints/transition/after_A9.pkl`. Motion: the validated tray-run A10, unchanged (tilted push 5 mm into the hole, then 7 levelling segments to 4 mm from the frame). It was made string-aware: the measured free end gets the tilt, so the hand stays pitched by the 13.5° the string sits in the fingers. The state was measured after every segment.

**Measured (6 of 7 segments done):**
- Free end in the hand: 13.5° before, 15.2° after the tilted push, then 14.0–14.4°. The string kept its angle in the fingers (≤ 1.7° change).
- Slip: 0.16 mm. Grip force: 29.9 N throughout. Robot contacts: 0. Overlap: 0.17 mm in the step (limit 0.625 mm).
- Tip 37.2 mm past the hole entry, i.e. 24.9 mm inside the racket and **11.0 mm beyond clamp A's jaws**. A later regrasp beyond the jaws needs ≥ 9.0 mm; the tray run reached 16.4 mm.

**Why it stopped:** the planner refused segment 7 (no contact happened in physics): "right finger hits the racket frame". Because the hand is pitched about 15.5° nose-down to keep the string level, the lower finger reaches the frame before the pad gets to 4 mm from it. In the tray run the hand itself was level.
- Planner check of the last recorded state (no physics): the string-level pose is reachable to a pad 6.6 mm from the frame, not 4 mm. A level hand could reach 4 mm, but then the free end would point 13.5° up inside the hole.

Saved: `six_log_transition_A10fail.json`, `six_recording_transition_A10fail.npz`, `run_console_transition_A10fail.txt`. No after_A10 checkpoint (the step did not pass).

## A10 rerun with the last push stopped 6.6 mm from the frame (2026-11-13): PASSED

Same start, motion and limits. Segments 1–6 were identical to the stopped run; segment 7 ended with the pad 6.57 mm from the frame (planner limit about 6.0 mm, found beforehand without physics). Checkpoint: `checkpoints/transition/after_A10.pkl`.

**Measured during the push:**
- Free end in the hand: 13.5° before, 15.2° after the tilted part, 14.0–14.8° while levelling, 14.25° at the end. The string kept its angle in the fingers (change ≤ 1.7°).
- Slip: 0.175 mm. Grip force: 29.9 N throughout. Robot contacts: 0; robot–string touches: 0.
- Overlap: 0.17 mm in the step (limit 0.625 mm). Largest bend: 11.9°.
- The string followed the hand: pad moved 44.6 mm, tip moved 45.7 mm.

**End state:**
- Tip 27.6 mm inside the racket and 1.2 mm above the hole's entry height.
- The loop from M08 to the fingers is 269.9 mm (unchanged; nothing slid through M08).

**Clamp and regrasp check (measured on the end state):**
- The string lies between clamp A's open jaws along their whole 6 mm length: 0.0 mm sideways, 0.4–0.55 mm above the jaw centre. Each side has 1.5 mm of free space, and the jaws are 6 mm half height.
- **13.6 mm of string beyond the jaws.** A later regrasp beyond the jaws needs 9.0 mm (pad centre 5.5 mm beyond, 5 mm long pad, 1 mm spare), so the margin is **4.6 mm**. The tray run reached 16.4 mm.
- Panda fingers to clamp A: 22.3 mm.
- **New observation:** part of the M08–M07 loop (about 200 mm back from the tip) lies **0.46 mm** outside one of clamp A's jaws (the outer face, away from the string end). The jaw closes away from it, but this has to be watched in A11.

Saved: `six_log_transition_A10.json`, `six_recording_transition_A10.npz`, `run_console_transition_A10pass.txt`. The stopped run is kept as `*_A10fail*`.

## A11: clamp A closes on the end, Panda lets go (2026-11-13): PASSED

Start: `checkpoints/transition/after_A10.pkl`. The validated A11 motion was unchanged: the clamp closes (0.3 s ramp, 0.5 s hold), the fingers open, the hand moves back 10 mm, opens wide and lifts 50 mm, then the string is left alone for 2 s. A hook sampled the state every 10 ms (701 samples, measurement only). Checkpoint: `checkpoints/transition/after_A11.pkl`.

The first run of this step was marked failed by a units mistake in my new check: it compared a 0.01 mm slide with 0.0015, the 1.5 mm limit in metres. Its physics was identical, and its logs are kept as `*_A11unitbug*`. The check was fixed and the step rerun.

**Clamp on the end:**
- Clamp A holds string pieces 674–676 (end A) between both jaws, with 57.6 N in total (28.8 N per jaw; the set value is 30 N). The force was steady from closing to the end.
- The string slid through the jaws by at most 0.006 mm (limit 1.5 mm, as in step L). The end stayed 13.6 mm beyond the jaws (13.62 → 13.64 mm). The tip did not move back when released (0.0 mm).

**The nearby loop:**
- **It never touched clamp A.** No loop piece contacted any clamp A part in any sample.
- Loop to the nearest jaw: 0.46 mm before closing, then 2.0 mm right after closing, because the jaw moves inward, away from the loop. At the end of the 2 s wait it was 1.9 mm.

**Other:**
- String in M07-throat at most 1.49 mm off the hole axis (tray run: 1.74 mm).
- Overlap: 0.09 mm in the step (limit 0.625 mm). Robot contacts: 0. Robot–string touches: 0.
- Panda fingers 54 mm from clamp A after the lift.
- Loop (validated `loop_info` measure): 276.6 mm long, reaching 111.9 mm out and up to 35.2 mm above the racket plane. In the tray run it was 233.6 mm and 11.3 mm high.

Saved: `six_log_transition_A11.json`, `six_recording_transition_A11.npz`, `run_console_transition_A11pass.txt`.

## Before step L: string division, push vs pull, and the clamp B transfer (2026-11-13, planner and geometry only, no physics)

**The string now** (`after_A11`, measured along the string from end A):
- End A's side: 670 mm (end A → clamp A in M07 → loop → M08 → M08-head).
- Not yet given to either side: 2,575 mm, hanging from M08-head to M09-head (10 pieces on the floor).
- End B's side: 55 mm (only end B's tip in M09-head).

Clamp B has held end B's tip since step B3, before end A was touched. It is an end-B anchor, not the central clamp. The intended division is the point 1,635 mm from end A sitting at M08-head, which needs 965 mm more through M08. Screenshot: `research_videos/string_routing/screenshot_string_routing_after_A11.png`.

**Push vs pull** (`step_L_feasibility.py` → `step_L_feasibility.json`):
- **Pull from outside (B):**
  - Grasp the loop's M08 leg 12 mm from M08-throat (19 mm from other string), pull 150 mm per grip, about 7 grips.
  - Reachable and collision-free with the string as an obstacle, both with the old "lay aside" and with release in place. Pulling straight along the hole axis is not reachable (a finger hits the frame).
  - Closest to clamp A: 30 mm. Closest to the frame: 0.1 mm.
  - The string from the grip to the clamped tip keeps 96 mm of slack in the first stroke, so it never pulls on the tip.
  - Hole bends: M08-head 12°, M08-throat 30° (friction factor 1.07 × 1.17 with μ = 0.30).
- **Push from inside (A):**
  - Reachable, but clamp A's tower stops every push 20 mm before M08-throat, and the closed fingers pass 1.2–2.3 mm from clamp A.
  - 7–49 strokes, depending on where the fingers grasp.
  - Free string ahead of the fingers: 31–191 mm. With the end ahead unguided, buckling lengths are 154 mm at 0.05 N, 89 mm at 0.15 N and 49 mm at 0.5 N.
  - The fed string would pile up in the loop without control.

**Clamp B transfer** (`clamp_B_transfer_feasibility.py` → `clamp_B_transfer_feasibility.json`):
- Clamp B only shifts 10.8 mm across (cross +5.4 → −5.4 mm), plus an optional move along its rail.
- Open path (lower 22 mm, across, along, rise around M08): ≥ 6.0 mm from the frame, 50 mm from clamp A and the robot, ≥ 1.5 mm from the string. Raised around M08, the string sits 0.2–1.1 mm off the jaw centre (free space 1.5 mm each side).
- **End B kept in hand:** grasp 80 mm from end B, 24 mm outside M09-head. The four closer points are blocked by the head support post. Then draw end B 80 mm out of M09-head, lower it 150 mm and let go. All reachable.
  - An inside grasp beyond clamp B is reachable, but the open fingers come 12.1 mm from M08 (rule: 13 mm).
- **Clamp B on M08 at 11, 30, 60 or 100 mm inside the head:** the closed fingers can still travel the full length of M07 (A13 / A14) and of M09 (end B's side later) to 4 mm from the head.
  - Not checked yet: open-finger grasps right next to clamp B.

## Test 1, K1A–K1B: end B handoff (2026-11-13)

Script: `six_mains/step_L_test.py`. Checkpoints: `checkpoints/step_L/after_K1A.pkl`, `after_K1B.pkl`.

**K1A (passed):** the Panda gripped end B's string 80 mm from end B, 24 mm outside M09-head (the four closer points were refused by the planner: head support post), at 38–39 N. Clamp B still held end B; end B did not move in it.

**K1B: three failed tries, then passed.** All three failures were mistakes in my motion code; logs are kept as `*_K1Bfail*`, `*_K1Bfail2*` and `*_K1Bfail3*`.
1. Try 1: the step reset the hand orientation, and the wrist turned about 160° while holding the string. Finger contact force reached 378 N, over the 300 N limit.
2. Try 2: the gripping orientation was kept and end B was drawn out slowly, but lowering the hand 150 mm brought it down onto the hanging middle of the string. The planner ignored the string while the robot held it.
3. Try 3: the planner was made string-aware while holding (it re-reads the string's shape before every move), and end B was let go in place. But lifting with the fingers only 1.5 mm from the string dragged end B about 40 mm up.
4. Try 4 used the validated wide release (fingers 5 mm from the string on each side, then lift 50 mm, no outward move) and passed:
   - Hand turn at most 0.01°; arm joints at most 0.15 rad/s; grip 36–41 N; slip 0.11 mm.
   - End B left M09-head gently and was 25.5 mm out when let go.
   - Clamp B touched only end B, lightly. End A did not move in clamp A (13.65–13.66 mm). Overlap at most 0.53 mm (limit 0.625 mm): end B springing up about 20 mm when clamp B opened.

**Release, measured:**
- End B did not go back into M09: it was 272 mm out at the end of the 2 s watch.
- No string-on-string contacts. At the end of the watch, end B touched no support, TF7000 part or frame.
- But the release was not clean:
  - When the fingers opened, the 80 mm piece of end B sprang up about 60 mm (z 1,057 → 1,115 mm). This is stored bending at the grip, where the hanging string turned down.
  - During the lift it touched the open fingers and the hand three times, lightly (no finger force above the 37 N grip).
  - At the end of the 2 s watch end B was still falling and swinging out at 130–160 mm/s, 270 mm below the racket plane. Where it finally rests was not measured.

## K1S: end B settles by itself (2026-11-13): passed

Start: `after_K1B`. Unchanged physics, no added damping, robot still. Checked every 1 s; settled = none of end B's last 60 pieces moves more than 1 mm in 1 s, twice in a row. Checkpoint: `checkpoints/step_L/after_K1S.pkl`.

**End B:**
- It fell to the floor and slid outward, at up to 500 mm/s while falling. It touched the floor first at 7 s and was at rest after 16 s (0.26, then 0.08 mm/s).
- Final position: on the floor at x = +1,144, y = −1,121 mm, about 1.6 m from the head and away from the robot.
- At rest it touches only the floor: no TF7000 part, racket support, frame, robot or other string.

**The rest of end B's half:**
- The 800 mm nearest end B lies still on the floor (≤ 2.8 mm/s).
- The part hanging from M08-head down to the floor (about 1.3–2.7 m from end B, z 2–1,049 mm) was **still swinging at 50–56 mm/s** at the end, without slowing over the last 5 s.
- That hanging part touches the floor (342 contacts), the TF7000 chassis (0.003 mm) and one racket support (0.024 mm), all light.

**Everything else:** no string-on-string contacts, no robot contacts, deepest overlap 0.12 mm. End A did not move in clamp A (13.66 mm). End A to M08-head stayed 670.41 mm, so no string moved through M08. Clamp B came no closer than 17.6 mm to the string.

Logs: `six_log_stepL_K1S.json`, `six_recording_stepL_K1S.npz`, `run_console_stepL_K1S.txt`.

## K1H - whole hanging end-B half settles (stopped: not settled within 60 s)

From after_K1S (t = 267.4 s), robot still, clamps unchanged, unchanged physics and damping. Rule: every piece of the
end-B half (end B up to M08-head, 537 pieces) moves < 1 mm per 1 s, twice in a row, within 60 s.

- Result: not settled. Last check 1.06 mm/s (limit 1.0). Only 2 single checks below 1 mm/s (t 312.5, 322.5), never two in a row.
- Fastest part of the end-B half, mean per 10 s: 23.2, 12.9, 7.2, 4.2, 2.6, 2.0 mm/s - a steady decay, speed halves about every 12-15 s.
- Moving part: the hanging section 1.4-1.9 m from end B, 35-450 mm above the floor (not near M08-head or the robot).
- End B's last 250 mm: still (< 0.1 mm/s). End A's side: < 1.2 mm/s at first, 0.02 mm/s at the end.
- Contacts at the end: floor (478, 0.001 mm), TF7000 foot 0.002 mm, chassis 0.0 mm, one racket support 0.029 mm,
  racket frame (string in its holes) 0.032 mm, clamp A jaws on end A's tip 0.065 mm. No robot contacts, no string-on-string.
- Deepest overlap 0.048 mm. End A to M08-head 670.41 mm (unchanged), tip in clamp A 13.66 mm at the start.
- No checkpoint saved (step failed). Logs: six_log_stepL_K1Hfail.json, six_recording_stepL_K1Hfail.npz, run_console_stepL_K1Hfail.txt.
- Cause (model): each string piece has ~200x its real mass for contact stability, with gravity compensation keeping
  the real weight. Gravity pulls the string back with its real weight but has to move ~200x the mass, so a swing
  is ~14x slower, and the unchanged joint damping takes ~200x longer to remove it. The model has no air drag. A real
  1.4 m hanging string would stop within a few seconds.

## Task-based validation (validation.py, 2026-11-13)

Agreed with the user: contacts are NORMAL (logged), MINOR (logged, stop past a limit) or FAILURE (stop). Unchanged:
0.625 mm overlap (now applied to every string-solid contact), 300 N grip crush, MuJoCo instability, robot-solid
collisions (now an immediate stop), 4 N feeding force, 1 mm grip slip, 1.5 mm tip movement in clamp A, 10 deg hand turn.
New provisional: robot on loose string 1 N / 10 mm drag; open clamp on string 2 N. Settling is local: string within
100 mm of the next action < 5 mm/s, no moving string within 50 mm of the robot, no kinetic-energy jump > 3x
(numerical), 3-10 s. A total-energy-rise check was tried first and dropped: on the K1H recording it gave false
alarms (stored energy in contacts and clamp-jaw servos is not measurable; its slow exchange with the string's
bending springs, ~2.5e-6 J/s, looked like a rise).

Check on the recorded K1H states (check_K1H_validation.py -> K1H_validation_check.json, no physics): 1801 frames,
no failures, no minor contacts (all normal: floor, frame, supports, TF7000 parts, clamp A on the tip); the local
settling for L2 would pass 3 s after K1C (zone 3.7 -> 1.4 mm/s while string elsewhere moved 20-24 mm/s); largest
normal kinetic-energy jump 1.76x.

## K1C - passed (from after_K1S)

Clamp B (open, lowered) moved under M08: jaw centre 30.0 mm inside M08-head, on the axis, 22 mm below the string
plane, 17.4 mm minimum from the string; no clamp contacts; end A to M08-head 670.4 mm and tip 13.66 mm unchanged;
overlap 0.035 mm. Checkpoint after_K1C.pkl.

## L2 (Test 2) - stopped during the first lay-aside

- Local settling passed in 3 s (zone 4.6, 4.2, 1.5 mm/s; elsewhere 16-28 mm/s, far from the robot).
- Grip 1 (measured): grasp 12 mm outside M08-throat, 30.3/29.7 N; pulled 153.8 mm; 166.7 mm fed through M08 (end A
  to M08-head 670.4 -> 837.1 mm); pull force max 0.36 N (grip track 0.68 N; limit 4 N); slip 0.19 mm (limit 1 mm);
  tip moved 0.02 mm in clamp A (limit 1.5 mm); clamp A squeeze 28.8 N; clamp B >= 17.9 mm from the string; no robot
  collisions; hand turn 0 deg.
- Stop (t 304.1, "lower the tail beside the racket"): the hand pressed 1.01 N (summed over 6 contacts, max 0.51 N
  each, drag 4.8 mm) on pieces 638-640 - the loop's return leg from the grip back to M07-throat / clamp A, which the
  validator called "loose string" (its active section was only grip -> M08-throat). At the same time piece 642 sank
  into the throat (racket_col_throat_0248): 0.01 -> 0.43 mm in 0.33 s at ~0.5 N, i.e. the hand pinned the leg on the
  throat; at that rate the 0.625 mm limit would have been reached ~60 ms later. The stop was right; its label was not.
- Logged, no stop: at t 289.6-289.9 (mid-pull) pieces 641/642 of the same leg were wedged in a crevice between
  adjacent throat collision shapes (racket_col_throat_0241/0243/0245): opposite forces of ~25 N on the two pieces
  (31 N largest contact), overlap 0.383 mm, released by 290.0; the hand felt < 0.7 N - a collision-model artifact,
  not tension.
- Cause: tail_method's lay-aside (carry over the +x throat arm, lower beside the racket) was made for a free tail. In
  step L the pulled string is a loop anchored at clamp A, so its return leg lies across the throat under the hand.
- Logs: six_log_stepL_K1C_L2fail.json, six_recording_stepL_K1C_L2fail.npz, run_console_stepL_K1C_L2fail.txt.

## Explanatory video (recorded states only)

research_videos/string_division_explanation/: video_string_division_explained.mp4 (103.6 s) and 8 screenshots - the
routing and the division point, K1A/K1B (end B released wide), K1S, K1C (clamp B under M08), Test 2 stroke 1
(166.7 mm through M08), the wedge (model artifact) and the lay-aside pinch, and three concept cards for the planned
next steps (labelled CONCEPT - NOT YET SIMULATED). Script: make_string_division_video.py.

## validation.py: overlap warning

String-solid overlap above half the 0.625 mm limit (0.3125 mm) is now a printed and logged WARNING with time,
piece, part and position ("overlap_warnings_over_half_limit"); no limits changed.

## Option 1 (release in place, no lay-aside) - planner feasibility (release_regrasp_feasibility.py, no physics)

From the recorded state at the end of stroke 1 (t 298.5 s, loop 431 mm):
1. Fingers wide open in place: no collision; hand 51 mm from frame/machine, 14.4 mm from the recorded string
   (beyond 20 mm of the fingers).
2. Lift 50 mm straight up, wide open: collision-free; min 51 mm to frame/machine, 13.5 mm to the recorded string.
3. Regrasp (leg directions modelled - the hanging shape is not known without physics): 60 cases (slopes +20 to -30
   deg, headings 0/15/27 deg, grasp 12-40 mm along the leg). The planner reached 59; 1 refused (slope -30 deg,
   heading 27 deg, 40 mm: left finger vs the frame). Fingers are clear of the M07 leg only if the legs spread: with
   parallel legs (heading 0) they stay 10.9 mm apart (< 13 mm needed) - 20 cases. Measured spread of the legs in the
   recordings: 18.4 mm at 12 mm along the leg (naturally lying loop, first grasp) and 15.6 mm (end of stroke 1);
   the grasp search (8-150 mm along the leg, >= 13 mm from other string) moves outward if they are closer.
4. Hanging loop vs the Panda: the loop reaches at most 221 mm from the throat holes. After the lift, robot links
   (not the hand) are >= 174 mm from the holes and the hand >= 109 mm; during the regrasp the wrist link comes to
   53-61 mm (as in the first grasp, which had no robot-string contact) - contacts there would be judged by the
   validation rules (logged; stop above 1 N / 10 mm drag).

## L2 with Option 1 (from after_K1C) - stopped at the local settling check before regrasp 2

- Stroke 1 repeated the first run (deterministic): 153.8 mm pulled, M08 feed 154.9 mm at the regrasp point (end A to
  M08-head 670.4 -> 825.3 mm), max 0.36 N, slip 0.19 mm, tip moved 0.02 mm; overlap warnings (new, > 0.3125 mm):
  0.388 mm at t 289.6 (the throat-crevice wedge, piece 641/642) and 0.41 mm at t 299.3 (piece 588, racket_col_throat_0278).
- Release in place (wide open, lift 50 mm): clean. No spring-up (loop rose 4-8 mm, 14 mm once); released tail
  0.009 mm frame overlap, not on the throat strip; no robot-string contact; tip moved 0.01 mm; no slide-back
  (-1.0 mm, i.e. 1 mm more string came through while released).
- The loop did not hang down: being stiff it stood out from the throat holes like a cantilever, its far tip ~175 mm
  out (y 350 mm) and 30-50 mm above the string plane, bobbing up and down by about +-12 mm (period ~1.5 s) with no
  clear decay in 15 s (heavy model string, little damping - the mass-scaling effect again).
- The regrasp region itself was quiet: the M08 leg 8-40 mm from the hole moved <= 0.16 mm/s; the legs were 18.6 mm
  apart at 12 mm (>= 13 mm needed), 24.4 mm at 20 mm.
- Stop: "active zone not quiet after 10 s (8.48 mm/s, limit 5 mm/s)" and moving string 20-36 mm from the lifted
  hand (limit 50 mm). The moving pieces were the loop's tip, inside the zone because L2_zones drew the stroke path
  for GRIPS x 150 mm (300 mm) - longer than the next stroke - and because the hand hovers above the loop after the
  lift. No checkpoint (step failed). Logs: six_log_stepL_L2opt1_fail.json, six_recording_stepL_L2opt1_fail.npz,
  run_console_stepL_L2opt1_fail.txt. (The per-grip release record for grip 2 was lost when the settling stop was
  raised; recomputed from the recording above.)

## Reach-based settling (user-approved 2026-11-13) and the stroke-2 problem it exposed

Change (validation.ReachSettle, step_L_test.settle_reach / reach_rules / _next_grasp_plan; limits unchanged):
before every grasp in step L, (a) string within 30 mm of the NEXT grasp point (the point the run's own grasp search
picks now) must move < 5 mm/s (fastest 20 ms sample in the last 1 s); (b) string moving anywhere else is allowed if
its observed range over the last 3 s (box per point, as centre + half diagonal), plus 10 mm, stays clear of the
planned hand path - the run's own planner path from the hovering hand to 60 mm above the grasp point, down, and the
next stroke only (150 mm), measured against the robot's collision geometry; during the stroke the grasped leg (40 mm
behind the grip to M08-throat) moves with the hand and is not counted; (c) the kinetic-energy jump rule. The
planner refusing the next stroke also counts as "not ready". Logging fix: the per-grasp record (settling rows,
release watch - now kept running through the settling - and leg separation) is stored before the check and filled
in `finally`, so it survives a stop.

Checked on the recorded states first (check_reach_settle.py -> reach_settle_check.json, no physics):
- before grasp 1 (t 272-275): passes at every check (string at the grasp point <= 1.25 mm/s; the swinging end-B
  half, up to 53 mm range, stays 69 mm from the approach and 355 mm from the stroke) - same timing as before, so a
  rerun repeats stroke 1 exactly (deterministic, confirmed in the last run).
- before regrasp 2 (t 305-314): the settling part passes from the first check - string at the grasp point
  0.4-0.96 mm/s, the bobbing loop (range 12-23 mm) 40-45 mm from the approach path (10 mm needed). BUT the planner
  refuses the next stroke: the existing step L pull (tip_holder_test4: fingers and pull along the chord hole ->
  grasp point, here heading 24 deg toward +x and rising 10 deg, from a grasp point 2.5 mm lower than stroke 1's)
  takes the left finger into the +x throat arm (racket_col_throat_0272, x 28 / y 233 mm) after 45-50 mm.
- Stroke 1 itself (recorded) came within 0.69 mm of that arm (left finger vs racket_col_throat_0276, t 287.2) - it
  only just passed. So the second stroke would stop the run after the 10 s settling limit with "the planner refuses
  the next stroke"; the physics rerun was not started (it would reproduce these exact states).

Option 2 investigation (option2_stroke_feasibility.py -> option2_stroke_feasibility.json, planner only, recorded
state t 314.2): keep tip_holder_test4's principle (fingers AND pull on one line - test 3's string slid out of the
V-grooves when the pull crossed them), only steeper and/or turned toward the hole axis:

  line (heading, rise)     fingers vs string   planner      frame gap   loop-range gap (>= 10)
  24 deg, 10 (now)          3.4 deg            stops 45 mm   2.4 mm      29.2
  24 deg, 20                6.6                150 mm ok     4.4         8.4  (fails by 1.6 mm)
  24 deg, 30               16.6                150 mm ok     2.7        25.4
  12 deg, 20               13.3                150 mm ok     4.5        10.7
  12 deg, 30               20.0                150 mm ok     2.6        31.0
   0 deg, 20               24.0                150 mm ok     4.9        15.1
   0 deg, 30               27.8                150 mm ok     2.9        37.7
  any, 45                    -                 approach refused (finger vs frame on the way down)

Pulling across the fingers (fingers level / along the grip line, pull steeper) also clears the frame, but repeats
test 3's failure mode and is not recommended. The "move sideways after the lift" part of the old Option 2 is not
needed: the approach is already 40-45 mm from the moving loop.

## L2 with the string-tracking 0/20 stroke 2 (from after_K1C, 2026-11-14) - PASSED, checkpoint after_L2

Planner first (stroke2_alignment_feasibility.py -> stroke2_alignment_feasibility.json, recorded state t 314.2, no
physics). The pad on the straight 0 deg heading (hole axis) / 20 deg rise line in all three:

  variant                                         planner     finger vs string (geom.)   frame gap   loop gap stroke/approach
  V0 fingers fixed along the pull line            150 mm ok   24 deg at grasp -> 1.8      4.9 mm      15.1 / 44.7
  V1 string-tracking (grasp along the string,     150 mm ok   0 deg throughout            4.8 mm      15.0 / 45.0
     wrist turns <= 2 deg/step along hole->hand)               (wrist turns 22.3 deg)
  V2 fixed, along the leg after 20 mm             150 mm ok   15 deg at grasp, 7.3 at end 4.8 mm      14.9 / 44.8

Stroke 1 measured on its recording (fingers vs string leaving the grip): 14 deg at the start, median 0.9 deg.
V1 chosen. Code (step_L_test.py, stroke 2 only; stroke 1 unchanged and reproduced exactly): grasp_rot -> fingers along
the chord hole entry -> grasp point (unclipped rise 13.3 deg); pull_dirs -> 0/20 line; line() splits each 5 mm pull move
so the wrist turns <= ROT_STEP_DEG (2 deg, as A9's aim) and the fingers end each move along entry -> pad; the reach check
(_next_grasp_plan) plans the same tracking path. Measurement only: finger-vs-string angle and hand-frame gap after every
pull move. Limits, string physics, V-groove pads, 0.5 ms unchanged.

Result (wall 3752 s, t 272.0-337.8 s):
- Settling before grasp 1 and regrasp 2: ready after 3 s each (grasp point 0.11 / 0.75 mm/s; regrasp 2 loop range 23 mm,
  approach gap 41.8 mm, stroke gap 11.0 mm >= 10).
- Stroke 1: as before - 153.8 mm, 0.36 N, slip 0.19 mm, fingers vs string 9.1 deg max (median 0.65), closest hand-frame
  0.74 mm, overlap warnings 0.313 / 0.410 mm (limit 0.625).
- Stroke 2 (string-tracking): grip 39.6/38.7 N, 154.6 mm pulled, 148.5 mm fed, max 0.24 N, slip 0.00 mm, fingers vs
  string 5.3 deg at the start -> 0.7 deg (median 1.25), hand-frame gap >= 10.1 mm (measured after each move), no new
  overlap warnings.
- Releases in place: no robot-string contact; loop rose up to 28 / 21 mm; slide-back -1.03 / -0.39 mm (string came
  through, none slid back); released tail after grip 2 touched the throat strip (0.023 mm, logged minor).
- Total: 308.7 mm through M08 (end A -> M08-head 670.4 -> 979.1 mm; 656 mm still to feed), tip in clamp A moved
  0.02 mm (13.64 mm past the jaws), no robot contacts in L2, no safety stops.
Files: run_console_stepL_L2stroke2track.txt, six_log_stepL_L2stroke2track_pass.json,
six_recording_stepL_L2stroke2track_pass.npz, checkpoints/step_L/after_L2.pkl. Pre-change code and the generic
six_log/six_recording files: backups/six_mains_2026-11-14_before_stroke2/. Video: string_division_explanation/
make_string_division_video_v2.py (previous video in previous_2026-11-13/).

## Division run from after_L2 (2026-11-14): L3 passed (checkpoint after_L3), L4 stopped - grip slip 1.37 mm

Code (step_L_test.py; backups/six_mains_2026-11-14_before_division/): per-stroke steps L3-L8 (checkpoint each) and LC
(clamp B closes while the Panda holds, then the Panda lets go and the division must hold <= 1 mm); string-tracking on
every stroke; automatic alternative pull lines (10 heading/rise candidates, first planned AND >= 10 mm from the moving
loop's range); final stroke slows to 2 mm steps and stops holding within 1 mm of 1635 mm from end A (S.length / 2 -
LINK_HALF, as A7T); validation.feed_failure (FAILURE: < 50 % of hand travel advancing through M08 = jam / buckling).
Limits, physics, pads, TF7000 model unchanged. Planner-only checks first: stroke 3 planned on 0/20; clamp B raised and
centred would clear the string 1.4 mm and the frame 25 mm, string 3.5 mm above the jaw centre (jaws +-6 mm).

L3 (wall 1884 s, t 337.8-370.3): PASSED. 0/20 line (first candidate), 154.5 mm hand travel, 153.2 mm through M08
(end A -> M08-head 1132.3 mm, 502.7 to go), slip 0.07 mm, fingers vs string 4.6 deg max (median 1.1), hand-frame gap
>= 10.2 mm, tip moved -0.02 mm, overlap max 0.30 mm. BUT the guard's pull-force readings swung -2.0 .. +3.0 N (L2: 0.02-
0.35 N), the 0.5 ms grip track had 37 spikes > 4 N (max 11.8 N), the finger-string contact broke and re-formed 8 times
(L2: 1 episode per stroke), max solver iterations 37 (L2: 24).

L4 (wall 786 s, t 370.3-390.5): STOPPED by the pull guard, "string slipped 1.37 mm in the fingers (> 1.0 mm)" after
53 mm of hand travel / 55 mm fed. Settling: the 740 mm loop swung onto the racket handle (racket_col_grip_025-027, overlap
warning 0.392 mm, normal contact); ready after 4 s. Planning: 7 candidate lines kept < 10 mm from the moving loop's range,
the 8th (heading +10/+11 deg, rise 20) 13 mm -> chosen automatically. Pull force 0.07-0.49 N, feed ratio ~0.95 (no jam).

Cause (recordings, kinematics only - why_slip analysis): two grip states are seen.
  firm   : finger opening constant (0.62 mm L2 stroke 1, 0.48 mm L2 stroke 2 and L4 until t 389.50), string fixed at the
           pad centre, no slip (L2 stroke 2: 0.00 mm)
  chatter: opening 0.34-0.40 mm, the string oscillating +-0.13 mm vertically in the V-groove, contact breaking and
           re-forming, force spikes. L3 was in it from the moment the fingers closed (slip only 0.07 mm).
L4 switched firm -> chatter at t 389.53 (pull force 0.25-0.49 N, hand starting a 5 mm increment), and during the
switch 1.42 mm of string slid through the fingers (material at the grip 821.40 -> 819.98 mm from end A), then stayed
put. Not a pull overload, not the trajectory (frame >= 10.1 mm, alignment <= 4.9 deg), not a jam.
No physics was rerun. Resume point: checkpoints/step_L/after_L3.pkl. Files: run_console_stepL_division.txt,
six_log_stepL_L3pass_L4slipfail.json, six_recording_stepL_L3pass_L4slipfail.npz.

## Grip-chatter diagnostic from after_L3 (2026-11-15) - no fix applied

Script `six_mains/chatter_diagnostic.py` (step LD = the unchanged L4 stroke code: reach-based settling, pull-line choice,
string-tracking grasp; then hold 3 s, one 5 mm pull move, hold 1 s, still holding). Physics, gripper, 0.5 ms, pull speed
and all limits unchanged. Recorded every physics step: `diagnostics/chatter_after_L3/signals.npz` (+ qpos every 1 ms,
`qpos_1ms.npz`); analysis `diagnostics/analyse_chatter.py` -> `chatter_analysis.json`; log
`six_log_stepL_chatterdiag.json`, console `run_console_chatter_diagnostic.txt`. Diagnostic end state saved only in
`diagnostics/chatter_after_L3/after_LD.pkl` (not a step-L checkpoint). Video:
`research_videos/grip_chatter_diagnostic/grip_chatter_diagnostic.mp4`.

Deviation (disclosed): the 3 s hold was hooked into `pull_dirs`, which the planner also calls during the reach-based
settling, so the open hand waited 3 extra times before grasping (string settled 12 s instead of L4's 4 s; the planner then
chose 0 deg/20 deg instead of L4's +10 deg/20 deg). The grasp / hold / move / hold sequence itself ran as intended
(closed t 387.08, hold 387.51-390.51, move 390.51-392.45, hold to 393.52). Not a frame-exact replay of L4.

Result: no safety stop (slip, force, tip, overlap all within limits); chatter present from the close onward.
- t 387.078 first finger-string contact; until t 387.3115 FIRM: 2 contacts per finger, 32 N each, opening 0.578 mm, string still.
- t 387.3115 (hand still, pull 0, loop >60 mm from the grip moving 3.9-4.4 mm/s): the string snaps deeper into the V
  (opening 0.578 -> 0.45 mm, contacts 2 -> 5/18 in 1.5 ms), then a sustained limit cycle: string bounces +-0.13 mm in the
  groove-depth direction with period 8 physics steps (4 ms, ~250-265 Hz); per-finger normal force 90 -> 12 N and
  contacts 28 -> 11-14 every cycle; mean opening 0.366 mm (the "chatter state" seen in L3/L4).
- Unchanged through hold, pull and after-hold (every 20 ms window chattering). Solver iterations 9 before contact,
  ~15 mean / 32 max while chattering.
- Slip: 0.40 mm of string crept through the fingers during the 3 s stationary hold (no pull); 0.015 mm during the move.
- Loop: string >60 mm from the grip moves 2.6-5.3 mm/s, varies independently of the chatter (which stays ~86 mm/s at
  the grip); no change at the onset.
- Finger/string contact: solref 0.002 s (= 4 timesteps), solimp 0.99/0.999, condim 4, friction 0.25; the V-groove pad is
  made of 16 small boxes per finger (pads + vfills); string piece 2.0 g.

Interpretation: a numerical contact instability (a solver-timescale limit cycle of the stiff multi-box V-groove
contact), not motion of the hanging loop. The grip is bistable (firm / chatter): L2 stayed firm, L3 chattered from the
close, L4 switched mid-stroke at t 389.53 (1.42 mm slip). The loop can at most be a trigger; here the switch happened
with nothing external changing. Possible fixes (need approval, they touch the contact model or the procedure): softer /
more damped finger-string contact (solref timeconst >= ~8-10 timesteps, or solimp), a smoother V-groove contact geometry
(fewer boxes), or procedural detection + regrip (does not remove the cause).

## Finger-string contact comparison (2026-11-15) - experimental only, nothing integrated

Script `six_mains/contact_compare.py`; results `six_mains/diagnostics/contact_compare/` (`preclose.pkl` = the shared
start state just before the fingers close, replayed with the diagnostic's own code from after_L3; one folder per
configuration with signals.npz, qpos_1ms.npz, run.json; `comparison.json` from `diagnostics/compare_contacts.py`).
Only the finger geoms' solref/solimp change, in memory, with geom priority 1 so finger-string contacts use them
(friction / condim identical). Same start, grasp position, grasp command / grip force, close (0.5 s), 3 s hold, one 5 mm
move (same pad target, speed, string-tracking wrist), 1 s hold. Limits unchanged (overlap 0.625 mm also applied to the
finger-string overlap, slip 1 mm, pull 4 N, step-L monitor). B0 reproduces the chatter diagnostic exactly (|dz| = 0).
Video: `research_videos/grip_chatter_diagnostic/contact_comparison.mp4`.

| config (solref timeconst, dampratio) | result | hold vibration p-p (median) | force p-p / 20 ms | opening | contacts/finger | finger-string overlap max | slip in 3 s hold | slip move+1 s | solver iter mean/max |
|---|---|---|---|---|---|---|---|---|---|
| B0 current (2 ms, 1) | ok, chatter from 0.24 s after contact | 0.281 mm | 77.2 N | 0.366 mm | 20.9 | 0.180 mm | 0.447 mm | -0.009 mm | 15.5 / 32 |
| A (2 ms, 2) | ok, no bounce | 0.0001 mm | 0.02 N | 0.499 mm | 5.1 | 0.201 mm | -0.011 mm | -0.027 mm | 11.7 / 23 |
| B (4 ms, 1) | ok, no bounce | 0.0000 mm | 0.00 N | 0.623 mm | 5.5 | 0.560 mm | -0.003 mm | 0.155 mm | 8.4 / 18 |
| C (4 ms, 2) | ok, no bounce | 0.0004 mm | 0.00 N | 0.574 mm | 5.2 | 0.383 mm | -0.025 mm | -0.004 mm | 11.8 / 22 |
| D (8 ms, 1) | STOP t 388.449: finger-string overlap 0.626 mm > 0.625 mm | 0.0004 mm | 0.15 N | 0.467 mm | 14.5 | 0.627 mm | -0.048 mm | - | 14.2 / 20 |
| E (4 ms, 1, solimp 0.95/0.99/0.5 mm) | ok, no bounce | 0.0003 mm | 0.00 N | 0.519 mm | 5.4 | 0.301 mm | 0.007 mm | 0.004 mm | 14.2 / 19 |

Pull reading along the pull direction during the move (every step): B0 -7.7..3.5 N, A -0.4..3.3, B -2.5..5.3 (one
brief per-step peak above 4 N; the guard reading before/after the move was 0.09 N), C -0.8..3.3, E -0.4..3.1 N.
"Chatter windows" by analyse_chatter's rule (p-p >= 0.08 mm or >= 3 contact make/break per 20 ms) in the hold: B0 100 %,
A 25 %, C 8 %, E 9 %, B 0 %, D 96 % - outside B0 these are contact-count toggles between neighbouring V-groove boxes with
sub-micron motion, not a bounce. D (too soft): the string sinks past the string radius and contacts pile up (14.5 per
finger, 152 N mean normal force per finger: contacts working against each other in the V).

Recommendation: A (finger solref 0.002 / dampratio 2.0, solimp unchanged) - the smallest change (contact stiffness / 4
at the same damping); removes the bounce and the creep, keeps the finger-string overlap at the baseline level (0.20 mm,
32 % of the limit), fewer solver iterations, clean pull readings. C is the fallback (0.38 mm overlap). B is too close to
the overlap limit (0.56 mm) and slipped 0.155 mm on the move; D fails the overlap limit. User approved A for further
isolated validation (2026-11-15), not for integration.

## Setting A validation (2026-11-16) - isolated, NOT integrated

Script `six_mains/settingA_validation.py`, analysis `six_mains/diagnostics/analyse_settingA.py` ->
`diagnostics/settingA/settingA_summary.json`. Setting A = finger geoms solref (0.002 s, dampratio 2.0), solimp
unchanged, priority 1 (in memory only). Start states replayed with the unchanged code and contact (the replays match
the original logs line for line): `start_L2g1.pkl` (t 281.915, L2 stroke 1, fixed wrist), `start_L2g2.pkl` (t 311.945,
L2 stroke 2, string-tracking), `start_L3.pkl` (t 345.479, L3). Hold test = close, 3 s hold, one 5 mm move along that
stroke's own pull line, 1 s hold. Full stroke = the unchanged L4 step from after_L3 (settling, pull-line choice, grasp,
150 mm pull, release in place, watch). Limits unchanged.

| test | contact | result | hold vibration p-p | hold slip | slip move+1 s | finger-string overlap max | bounce time in move / after | move pull reading min..max | solver iter (hold) |
|---|---|---|---|---|---|---|---|---|---|
| L2 grasp 1 | B0 | ok | 0.000 mm | +0.002 mm | -0.002 mm | 0.003 mm | 0 / 0 % | -0.68..0.63 N | 8.0 / 16 |
| L2 grasp 1 | A | ok | 0.000 mm | +0.003 mm | -0.002 mm | 0.012 mm | 0 / 0 % | -0.57..0.65 N | 7.9 / 14 |
| L2 grasp 2 | B0 | ok | 0.000 mm | +0.001 mm | 0.132 mm | 0.186 mm | 0.1 / 0 % | -3.04..5.16 N | 12.2 / 19 |
| L2 grasp 2 | A | ok | 0.000 mm | +0.003 mm | 0.008 mm | 0.020 mm | 0 / 0 % | -0.24..2.62 N | 10.2 / 17 |
| L3 grasp | B0 | ok, chatter starts with the move | 0.000 mm | -0.006 mm | -0.061 mm | 0.230 mm | 41 / 100 % | -2.18..3.29 N | 9.9 / 19 |
| L3 grasp | A | ok | 0.000 mm | -0.163 mm (0.111 mm in the first 0.25 s, then 0.011 mm in the last 2 s) | -0.015 mm | 0.194 mm | 0 / 0 % | -0.43..3.42 N | 16.2 / 23 |

Full 150 mm stroke from after_L3 (L4):
- B0: reproduces the original L4 exactly - bounce from t 389.514, STOP at 55 mm fed, slip 1.37 mm > 1 mm.
- A: PASSED - fed 152.9 mm through M08 (hand 154.5 mm), guard slip 0.01 mm, guard max pull 0.15 N (per-step pull reading
  -2.4..4.8 N, no >4 N spike in the 10-step grip track: max 1.29 N), finger-string overlap max 0.27 mm, bounce 0.11 % of
  the 21 s pull (6 episodes <= 5 ms), solver 10.6 / 22, grip force 32.8 / 32.5 N, frame gap and alignment as L3,
  tip in clamp A -0.02 mm, end A -> M08-head 1285.2 mm (349.8 mm to go). Ended with the release in place and watch.
  Results only in diagnostics/settingA/stroke_A/ (not a step-L checkpoint).

Reading: A never produced the bounce at any grasp; B0 chattered at L3 (triggered by the move) and L4 (mid-stroke).
A's one cost: at the L3 grasp the string shifted 0.16 mm right after the close while the softer contact seated, then
stopped (well inside the 1 mm limit, counted by the guard from the grasp). Overlap stays well inside 0.625 mm.

## Setting A integrated from L4 (2026-11-16): L4 and L5 PASSED, L6 stopped before its grasp (reach settling)

**Contact parameter change, from L4 on only.** User-approved 2026-11-16. From step L4 the Panda's finger geoms use
Setting A: solref (0.002 s, dampratio **2.0**), solimp unchanged (0.99, 0.999, 0.0001, 0.5, 2), geom priority 1 (so
finger-string contacts take the finger parameters). Every step before L4 - and every checkpoint up to and including
`after_L3.pkl` - ran with the model default solref (0.002 s, dampratio **1.0**), priority 0. Implemented as a recorded
Step L switch in `step_L_test.py` (`StepLRun.FINGER_CONTACT_FROM = "L4"`, `step()` / `_apply_finger_contact()`): applied in
memory when L4 starts (here right after loading `after_L3.pkl`, t 370.31 s, 34 finger geoms), re-applied at every later
step after a reload, recorded in `notes["finger_string_contact"]` and in each step's log entry (`finger_string_contact`:
setting, solref, solimp, priority, read back from the model). The shared slim_gripper model is not modified; earlier
checkpoints are unchanged (md5 verified). Backup of the pre-change script: `backups/step_L_before_settingA_2026-11-16/`.
All other physics, gripper geometry, 0.5 ms, pull speed and safety limits unchanged.

Run: `step_L_test.py --from L4 --to LC --load-dir six_mains/checkpoints/step_L --tag _stepL_A` ->
`results/six_log_stepL_A.json`, `six_recording_stepL_A.npz`, `run_console_stepL_A.txt` (copies kept as
`*_stepL_A_L4L5pass_L6settlestop.*`). New checkpoints: `checkpoints/step_L/after_L4.pkl`, `after_L5.pkl` (both Setting A).

| stroke | result | pull line chosen | fed through M08 | hand travel | guard max pull (4 N) | slip in grip (1 mm) | grip force L/R | grip-track max pull / spikes > 4 N | finger-string overlap max | finger vs string max / median | closest hand to frame | end A -> M08-head after | to go |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L4 | **passed** | +11 deg, rise 20 deg | 152.9 mm | 154.5 mm | 0.149 N | 0.01 mm | 32.8 / 32.5 N | 1.29 N / 0 | 0.268 mm | 5.1 / 0.95 deg | 10.1 mm | 1285.2 mm | 349.8 mm |
| L5 | **passed** | +0 deg, rise 20 deg | 151.0 mm | 154.3 mm | 0.172 N | 0.06 mm | 44.1 / 35.3 N | 2.42 N / 0 | 0.269 mm | 4.8 / 1.25 deg | 10.2 mm | 1436.2 mm | 198.8 mm |
| L6 | **stopped before the grasp** | none accepted | - | - | - | - | - | - | - | - | - | 1436.1 mm | 198.9 mm |

L4 reproduces the isolated Setting A stroke exactly (diagnostics/settingA/stroke_A). Tip in clamp A -0.02 mm since L2
(1.5 mm limit), no robot-solid contacts, clamp B untouched (>= 17 mm from the string), string-frame overlap max 0.40 mm in
L4 (the t 371.15 warning on the racket grip, present in the state since L3) and 0.26 mm in L5 (0.625 mm limit).

**L6 stop (genuine stop under the approved reach rule, not a grip or contact failure).** `validation.SETTLE_MAX_S` = 10 s
ran out: "not ready for the next grasp after 10 s (moving string's range within -6.7 mm of the planned hand path (needs
10 mm))". All 10 pull-line candidates were planned and accepted by the IK / collision planner with the string as
obstacle in every check; every one failed only the moving-string margin (best: rise 40 deg, +0.8 mm at the end vs 10 mm
needed); the approach path was also inside the margin (-1.7 mm). Cause, measured on the recorded frames:
- After L5's release the loop is 1041 mm (891 mm after L4) and its legs are closer at M08-throat: 11.7 / 12.2 / 13.1 mm
  at 12 / 20 / 30 mm from the hole (L4: 16.3 / 20.4 / 25.0 mm).
- The released loop sprang up 91.7 mm (L3 48 mm, L4 40 mm) and the left finger touched it away from the grip while the
  fingers opened (t 433.58) and during the 50 mm lift (t 433.95) - logged as normal robot-string touches.
- The blocking string is the loose loop 160-190 mm along the M08 leg from M08-throat (beyond the grip, not the held
  section). It came to rest against the parked open hand: within 0.6-1.1 mm of the pad from t 442 s, still swinging at
  8-10 mm/s at t 447-449 s (95 mm/s at t 437 s; ZONE_SPEED 5 mm/s), so its range + 10 mm covers the hand's own start
  position, the approach and the end of every stroke.
- Planner-only check on the recorded frames (`diagnostics/l6_stroke_length_probe.py` -> `l6_stroke_length_probe.json`;
  reproduces the logged gaps -6.8 / -1.7 mm): shorter strokes do not clear it either (120 mm -5.4, 100 mm -3.4, 80 mm
  -2.2 mm; approach -1.7 mm in all) - the conflict is where the hand waits, not only where the stroke ends.
Nothing was changed after the stop. Resume point: `checkpoints/step_L/after_L5.pkl` (Setting A, 198.8 mm to go).

## L6 with the retreat after the release (Option 1, user-approved 2026-11-16): retreat worked, L6 stopped on the stroke path

**Retreat (new, from L6 on).** `step_L_test.py`: `plan_retreat()` / `retreat()`, called after the wide release + 50 mm lift
(in `release()`) and, when resuming from a state whose release had no retreat (after_L5), before the reach settling
(`_between_grips`). Not used in LC. Planned before any motion: candidates over M08-throat (u 0-100 mm out along the hole
axis, w -50..+50 mm, z 210-270 mm above M08-throat - the Panda reaches about 250-270 mm there); each must be
IK-feasible and collision-free with the string as obstacle (straight up from the parked pad, then straight back over
the throat, hand orientation kept), the second move >= 10 mm (PATH_MARGIN) from the whole string as it is now, the
retreat pose >= 20 mm from the loop's predicted swing (every loop point raised up to max(120 mm, 1.3 x the last
observed release rise)), and from the retreat pose the next grasp's approach and a stroke must be planned with the
approach >= 10 mm from the string. No safe candidate = stop. Planner-only check `diagnostics/retreat_plan_check.py`
(`retreat_plan_after_L5/L4/L3.json`): the first candidate (u 60, w 0, z 250 mm) passes from all three states - move back
103 / 211 / 199 mm from the string, pose 70 / 109 / 109 mm from the predicted swing, next approach 20.5 / 24.7 / 20.9 mm
(after_L5 / L4 / L3, loop 1041 / 891 / 738 mm). Setting A, physics, limits unchanged.

Run: `step_L_test.py --from L6 --to LC --load-dir six_mains/checkpoints/step_L --tag _stepL_A2` from after_L5 ->
`results/six_log_stepL_A2.json`, `six_recording_stepL_A2.npz`, `run_console_stepL_A2.txt` (copies
`*_L6retreat_strokegapstop.*`). Setting A re-applied at L6 (recorded in notes as a re-application).
- Retreat executed: pad from (u 156, w -5, z 106) to (u 60, w 0, z 250) mm in 12.4 s, **no robot-string contact**.
- Reach settling: string near the grasp 1.7-2.8 mm/s (< 5), **approach gap 39.9 -> 48.7 mm** (was -1.7 mm with the hand
  parked in the loop) - the approach problem is solved.
- **Stopped** at SETTLE_MAX_S (10 s): stroke gap -6.6 -> -4.5 mm (needs 10 mm), improving ~0.3 mm/s. No grasp, nothing
  fed (end A -> M08-head 1436.0 mm, 199.0 mm to go). Checkpoints after_L4 / after_L5 unchanged (md5).

**Cause.** The released 1041 mm loop stands as a narrow upright lobe in the hole axis' vertical plane (w -19..+35 mm, up
to z 179 mm at u 250-350 mm). The loose M08 leg just beyond the grip runs out and up along the pull direction (u 101 /
z 55, u 132 / z 80, u 162 / z 106 mm; 90-170 mm beyond the grasp point), so every stroke along the hole axis drives the
hand into the slack continuation of the same leg. The 10 candidate pull lines did not offer a real alternative here:
their heading is blended between the hole axis and the string's heading at the grasp, and both are along the hole
axis, so all ten were heading 0 deg (rise 10-40 deg only); best rise 40 deg, +4.2 mm.

**Planner-only check of sideways pull lines** (`diagnostics/l6_sideways_pull_probe.py` -> `l6_sideways_pull_probe.json`;
recorded final state, reproduces the logged gaps 48.7 / -4.6 mm): heading -20 deg (away from M07), rise 30 deg passes the
unchanged rule - stroke gap **12.6 mm**, approach 48.7 mm. +-10 deg is not enough (best +6.3 / +7.9 mm at rise 30 / 40 deg
toward M07; -10 deg 3.6 / 6.0 mm). Not run in physics; nothing changed. Resume point: after_L5.pkl.

## L6 with sideways pull candidates (user-approved 2026-11-16): the stroke passed, the release stopped (finger pressed the recoiling string)

**Sideways candidates (new, from L6 on).** `StepLRun.stroke_candidates`: the 10 existing STROKE_LINES first (unchanged),
then `SIDE_LINES` - fixed headings +-20 / +-30 deg off the hole axis at rises 20 / 30 / 40 deg, ordered by the string's
bend at M08-throat (28.0, 35.5, 41.4, 44.0, 48.4 deg), at equal bend the side away from M07 first. reach_rules takes the
first candidate that passes the unchanged 10 mm moving-string rule. L2-L5 keep the old list. Verified before physics on
run 2's recorded final L6 state with the implemented list (`diagnostics/l6_candidates_verify.py` ->
`l6_candidates_verify.json`): the 10 old lines and the first two sideways lines fail, -20 deg (away from M07) rise 30 deg
is chosen, stroke gap 12.6 mm, approach 48.7 mm. Retreat, Setting A, physics and limits unchanged.

Run: `--from L6 --to LC --tag _stepL_A3` from after_L5 -> `results/six_log_stepL_A3.json`, `six_recording_stepL_A3.npz`,
`run_console_stepL_A3.txt` (copies `*_L6strokepass_releasepressstop.*`).
- Retreat identical to run 2 (12.4 s, no string contact). Settling passed at the first three checks (t 452.3-454.3:
  near grasp 2.5-2.8 mm/s, approach 39.9 mm, stroke **11.2 mm**). At that earlier moment the first passing line was
  **heading +20 deg (toward M07), rise 30 deg** (-20 deg rise 30 deg had 9.9-10.0 mm, just short).
- **Stroke 6 passed**: fed 152.4 mm through M08 (hand 154.0 mm), max pull 0.41 N (4 N), slip 0.04 mm (1 mm), grip force
  39.2 / 38.0 N, finger vs string max 4.2 deg / median 1.0 deg, closest hand to frame 13.3 mm, finger-string overlap max
  0.11 mm, tip in clamp A -0.02 mm, end A -> M08-head 1588.6 mm (**46.4 mm to go**).
- **Stopped in the release** (t 479.04): "lift the wide-open hand 50 mm straight up: the robot presses on loose string
  with 5.09 N (limit 1.0 N, piece 460)". No after_L6 checkpoint (the step failed); after_L4 / after_L5 unchanged (md5).

**Cause (recorded frames).** Piece 460 is the point the fingers had just held. Within ~1 s of the wide opening the
released leg recoiled about 17 mm back along the hole axis (toward M08-throat) and 17 mm up, while the hand had lifted
only 0.8 mm. After a heading-0 stroke the finger grooves lie along the hole axis, so this recoil slides along the grooves
and out of the fingertips. After the +20 deg sideways stroke the grooves (string-tracking, along the pull line) were 20
deg off the hole axis: the hand's closing axis had a 0.30 component along the axis, so ~5 mm of the recoil went across
the gap - more than the wide opening (5.6 mm per finger, WIDE_OPEN) - and the string pressed on the right finger. L4
(+11 deg: ~3 mm across) released cleanly. The same would happen on the other finger for -20 deg.

## L6 release stop - detailed analysis of the recording (2026-11-19, no physics, nothing changed)

Tools: `diagnostics/release_L6/analyse_release.py` (frame-by-frame reconstruction, `release_analysis.json`),
`diagnostics/release_L6/release_options.py` (planner / kinematic check of release variants against the recorded recoil,
`release_options.json`). Video: `research_videos/grip_release_L6/release_L6_failure.mp4` (36.5 s, recorded frames only,
slow motion by repeating frames; screenshots 1-4). Source: run _stepL_A3 recording (30 frames/s) and log.

**Positions (hand frame: x along the grooves, y closing axis, z toward the fingertips; fingers 60 mm long, z -57..+3 mm,
inner faces at y = +-opening).** Release command t 477.979; fingers start moving at ~478.2 and are wide open (5.6 mm each)
at 478.7. The released grip point (piece 460) leaves the grooves and rises into the slot between the open fingers toward
the palm (z -0.8 mm at 478.3, -7.8 at 478.7, -18.1 at 478.9, -21.8 at 479.03) while drifting sideways toward the right
finger (y +1.6 at 478.7, -3.4 at 478.9, -4.8 at 479.03). World motion of that point: 16 mm back along the hole axis and
16 mm up in 0.8 s; the hand had lifted only 0.7 mm (the 50 mm lift was just starting). Gap to the right finger: 2.9 mm
(478.83) -> 1.2 (478.93) -> 0.51 (479.000) -> 0 (479.033); contact point on the right finger's inner face 23.5 mm inside
the slot (x 4 mm). Left finger 9.7 mm away; palm far (not reached).

**Trapped / dragged / damaged?** Not trapped: the string lay inside the open slot (open at the fingertip end and along x),
not around or behind a finger. Not dragged: validator drag of the touched piece 0.0 mm; the hand had barely moved.
No damage: there is no damage model; overlap 0.004 mm (grips run 0.11-0.27 mm), total 10.1 N on the right finger vs
30-40 N per finger on every grip.

**Brief or sustained?** Unknown beyond the first sample: the contact began between t 479.000 and 479.033 and the
validator stopped the run at its first 20 ms sample (479.039), so the recording ends there. At onset the string was moving
toward the right finger at ~12 mm/s and still rising into the slot at ~32 mm/s (re-accelerating) while the lift (20 mm/s)
had not started: it would most likely have kept sliding along the finger's inner face for a while, i.e. a sliding contact
rather than an impulse, until the lift outpaced it. Same phenomenon, much lighter, at L5's release (heading 0): 10
episodes <= 0.06 s, max 0.33 N, drag 0.63 mm. L4 (+11 deg): no touch.

**Cause (refined).** The recoil direction is (back along the hole axis, up) = (-0.71, -0.01, +0.71); with the grooves
along the +20 deg pull line the closing axis had a 0.20 share of it (earlier estimate 0.30 used the horizontal part only):
4.5 mm sideways in the slot vs 5.6 mm opening - 0.47 mm room left. After heading-0 strokes the share is ~0.

**Is the 1 N threshold appropriate here?** As a damage criterion it is very conservative (the same string is gripped at
30-40 N per finger); as a snag detector the onset force alone does not separate a snag from a released string sliding out
of the open slot - drag and persistence after the hand has lifted clear would. Recommendation: keep it unchanged for now
and remove the cause; a release-specific rule (released section inside the open slot, first ~2 s: logged, stop only on
drag > 10 mm or contact persisting after the lift) is possible later but needs your approval.

**Release variants vs the recorded recoil (planner / kinematic only):**

| variant | recoil share across the gap | max sideways excursion | room to the finger | planner |
|---|---|---|---|---|
| as run: 5.6 mm per finger | 0.20 | 4.53 mm | 0.47 mm | - |
| roll -11.7 deg about the held string before opening | 0.00 | 3.28 mm | 1.72 mm | IK, 10-step roll path and collision ok (joint change 11 deg) |
| open 10 mm per finger | 0.20 | 4.53 mm | 4.84 mm | no collision (frame, robot, other strings) |
| open 15 mm per finger | 0.20 | 4.53 mm | 9.84 mm | no collision |
| open 20 / 25 mm per finger | 0.20 | 4.53 mm | 14.8 / 19.8 mm | no collision |

Recommended (simplest reliable): open the fingers wider on the release - 15 mm per finger instead of 5.6 mm - keeping the
vertical lift, the retreat and every limit unchanged; planner-check the wide fingers against the string and frame at
every release before opening. No wrist motion while holding, works for any pull heading. The roll alone leaves only
1.7 mm (the string also drifts from its other motion).

## L6 with the wider release (run `_stepL_A4`, 2026-11-19): L6 PASSED, L7 stopped at the settling check

**Change (user-approved): wider release from L6 on.** Everything else is unchanged:
- Setting A, the retreat, adaptive pull-line selection (including the sideways lines), string-tracking, reach-based
  settling, string physics, the 0.5 ms timestep and all safety limits.
- From L6 on, the fingers open 15 mm per finger on release, instead of `fc_run.WIDE_OPEN` 5.6 mm.
  - `StepLRun.release_width` tries 15 → 12 → 10 mm. It checks each width with the planner at the current arm pose
    (frame, robot and string) and stops if none is collision-free.
  - LC keeps the validated 5.6 mm opening.
- Backup of the code before this change: `backups/step_L_before_settingA_2026-11-16/step_L_test_with_sideways_before_widerelease.py`.

**Run.** `step_L_test.py --from L6 --to LC --load-dir six_mains/checkpoints/step_L --tag _stepL_A4`, from `after_L5`.
- Outputs:
  - `six_log_stepL_A4.json`
  - `six_recording_stepL_A4.npz` (t 438.88–504.74)
  - `run_console_stepL_A4.txt`
  - Copies of the three files above with the suffix `_L6pass_L7settlestop`.
  - `md5_after_L6_stepL_A4.txt`
- Wall time 2,349 s; peak memory 638 MB.
- All earlier checkpoints were verified unchanged by md5.

**L6: PASSED → `checkpoints/step_L/after_L6.pkl` (new).**
- Up to the release, the run matches attempt 3 exactly (deterministic):
  - Retreat 12.4 s with no string touches; settle accepted at t 454.28.
  - Pull line: sideways, heading +20°, rise 30°.
- Stroke:

  | Fed through M08 | Hand travel | Slip | Max pull | Grip | Fingers vs. string |
  |---|---|---|---|---|---|
  | 152.1 mm | 154.0 mm | 0.04 mm | 0.41 N | 39.2 / 38.0 N | ≤ 4.2° |

  - The grip monitor shows one sample of 5.13 N. This sample is identical in attempt 3 and is the same kind of transient
    the validation accepted in L3 (37 samples, up to 11.8 N).
- Release:
  - Planner: 15 mm accepted on the first try (t 478.38).
  - Finger–string contact ended at t 478.20.
  - Robot on loose string: max 0.0 N (limit 1 N); drag 0.0 mm.
  - No robot–string touches from the release to t 494.73. Retreat 10.94 s.
  - The string slid back 0.14 mm while not held.
- Other checks:
  - Tip in clamp A moved 0.02 mm (limit 1.5 mm).
  - String–frame overlap: max 0.107 mm in the step.
  - No robot–solid contacts.
  - Clamp B was 17.6 mm or more from the string.
- After L6:
  - End A to M08-head: 1,588.3 mm; the target is 1,635.0 mm, so **46.7 mm is left to feed**.
  - Loop: 1,192 mm.
  - Total fed: 917.9 / 965 mm.

**L7: STOPPED (first genuine failure), before grasping.**
- The reach-based settling check started at t 494.73, after the retreat.
- After `SETTLE_MAX_S` = 10 s, string within 30 mm of the next grasp point was still moving 5.43 mm/s (limit 5 mm/s), so
  the run stopped and reported.
- At the last check, the other conditions passed: approach clearance 20.3 mm, stroke clearance 14.6 mm (≥ 10 mm).
- The robot did not move during L7. No limit was breached:
  - Overlap max 0.337 mm.
  - One half-limit warning: 0.320 mm at t 496.35, piece 622, `racket_col_grip_008`.

**Cause, from the recording** (`diagnostics/settle_L7/analyse_settle.py`, `compare_after_release.py`, JSON next to each):
- **The 1,192 mm loop keeps swinging.** Loop-piece RMS speed after the release:

  | Time after release | RMS speed |
  |---|---|
  | 0–1 s | 35 mm/s |
  | 7–8 s | 16 mm/s |
  | 15–16 s | 9 mm/s |
  | 18–21 s | 17–21 mm/s (re-excited) |
  | 23–27 s | 7–9 mm/s |

- **The re-excitation at t 496.3 (18 s after the release) came from a frame contact.**
  - The loop's lower part, about 300 mm from end A on the M07 side, slid along the racket frame's collision geometry
    `racket_col_grip_008` at [-17, 372, 1038] mm.
  - That was the 0.32 mm overlap warning. The fastest pieces jumped to 43 mm/s there, and the swing spread through the
    loop: near-grasp speed went 5.7 → 47.6 mm/s.
  - It then decayed again: 8.6 → 5.4 mm/s by the 10 s limit. The trend was downward, but the check did not pass in
    time.
- **The wider release is not the cause.** After it, the loop moved less (RMS 35 / 23 / 27 mm/s in seconds 0–3) than
  after the validated L5 release with 5.6 mm (36 / 47 / 52 mm/s).
- **This is a loop-dynamics issue, not a grasp, clamp or limit issue.** The longer loop swings with little damping (the
  string's inertia is mass-scaled), and frame contacts re-excite it.
  - In L6 the same settling check passed in 3 s, 21 s after the release.
  - In L7 it started 16 s after the release and met the frame slip at 18 s.

**Not changed, and awaiting a decision:** physics, limits, `SETTLE_MAX_S`, the retreat and the grasp rules. Possible
next steps, none run yet:
1. Wait longer before the L7 settling check, e.g. start the 10 s window later. This changes timing only, not limits.
2. Raise `SETTLE_MAX_S`. This is a validation-rule change.
3. Damp the loop with a hold or a slower release. This changes behaviour.

L7 resumes from `after_L6`.

## L7 → LC with pre-settling (run `_stepL_A5`, 2026-11-19): STRING DIVISION COMPLETE, clamp B holds

**Change (user-approved Option 1): pre-settling from L7 on.** Everything else is unchanged:
- The 5 mm/s grasp-point threshold, the clearances, `SETTLE_MAX_S` 10 s, Setting A, physics, the timestep and all
  safety limits.
- New: `StepLRun.presettle`. After the retreat, the robot holds still. Every 0.25 s the run measures the RMS speed of the
  loop pieces (M07-throat + 20 mm to M08-throat − 20 mm).
- The unchanged `settle_reach` 10 s window starts once the worst 0.25 s interval of each 1 s is ≤ 5 mm/s twice in a row.
- The wait is capped at 30 s. After the cap the 10 s check decides; a failure there stops the run.
- LC is excluded.
- Backup of the code before this change: `backups/step_L_before_settingA_2026-11-16/step_L_test_with_widerelease_before_presettle.py`.

**Run.** `step_L_test.py --from L7 --to LC --load-dir six_mains/checkpoints/step_L --tag _stepL_A5`, from `after_L6`.
- Outputs:
  - `six_log_stepL_A5.json`
  - `six_recording_stepL_A5.npz` (validated chain K1A → LC, t 225.77–539.87)
  - `run_console_stepL_A5.txt`
  - Copies of the three files above with the suffix `_L7_LC_division_complete`.
  - `md5_after_L7_LC_stepL_A5.txt`
- Wall time 1,050 s; peak memory 732 MB.
- All earlier checkpoints, including `after_L6`, were verified unchanged by md5.
- Steps: L7 ok → `after_L7.pkl`; L8 ok (skipped: the division point was already at M08-head, no stroke); LC ok →
  `after_LC.pkl` (**final checkpoint**).

**L7, final stroke (with pre-settling)**

*Pre-settling:*
- 18.0 s (t 494.73 → 512.77). Loop RMS speed went 12.9 → 18.5 (the frame contact at t 496.35 recurred
  deterministically) → 4.89 → 3.78 mm/s.
- Reach settling then passed in 3 s, the minimum. At t 515.77: near grasp 2.86 mm/s; approach clearance 48.8 mm; stroke
  clearance 28.1 mm; kinetic energy ratio 0.23.

*Grasp and stroke:*
- Grasp closed at t 521.33. Pull line: heading 0° (along the hole axis), rise 20°; the first candidate was accepted.
- Fingers at grasp: rise 13.3°, heading 24.7° off the hole axis, following the string. Fingers vs. string: max 2.6°,
  median 1.7°.

| Fed | Hand travel | Slip | Max pull | Grip | Closest hand/finger to frame |
|---|---|---|---|---|---|
| 46.5 mm | 52.1 mm | 0.07 mm | 0.16 N | 30.1 / 29.9 N | 2.61 mm |

- Stopped while still holding at end A → M08-head = 1,634.8 mm (target 1,635.0 mm, 0.2 mm to go; within `DONE_TOL`
  1 mm). Loop: 1,241 mm.

*Checks:*
- Tip in clamp A moved 0.01 mm.
- Robot on loose string: 0.0 N; drag 0 mm; no robot–solid contacts.
- Overlap: max 0.337 mm; one half-limit warning, 0.331 mm at t 496.35, `racket_col_grip_009`.
- String-on-frame peak 35.6 N. A static estimate from the recording (`diagnostics/division_LC/frame_contact_estimate.py`)
  places it at the same moment, t 496.37: 36.3 N, overlap 0.32 mm. This is the swinging loop striking the frame while
  the robot was still, before the stroke, not the pull. The validated L2 had a comparable contact: 31 N at the throat,
  0.38 mm.

**LC, clamp B secures the division on M08**

1. **Before:** end A → M08-head 1,634.8 mm (−0.2 mm from target). The Panda holds the string with 30.0 / 30.0 N.
2. **Clamp B alignment and clearance, checked before any motion:**
   - String at clamp B: [−1.0, −132.4, 1047.8] mm. Clamp B moves 4.38 mm sideways to centre on the string.
   - Raised jaw centre vs. string: [0.0, −1.16, −2.8] mm. It sits 30.0 mm inside M08-head, 4.38 mm off the M08 axis.
   - Raised and centred, the open clamp would be 25.07 mm from the racket, ≫ 0 from the robot, and 1.12 mm from the
     string (open-jaw clearance). Without the shift, the string gap would be −2.37 mm, so the centring was needed.
   - Clamp B to string beforehand: 18.1 mm.
3. **Centre and raise (t 529.87–531.87):** no clamp contacts while raising. End A → M08-head 1,635.36 mm.
4. **Close while the Panda holds (t 532.17):** squeeze 27.9 N; string at the jaws 1,591.82 mm from end A; end A → M08-head
   1,635.45 mm.
5. **Panda releases (t 533.07):**
   - Validated release for LC: 5.6 mm per finger, lift 50 mm, no retreat.
   - No robot–string touches; robot on loose string 0.0 N.
   - Watched 3 s with clamp B alone: division moved −0.00 mm at M08-head and 0.00 mm in clamp B's jaws (limit 1 mm).
     Squeeze unchanged at 27.9 N.
6. **Division (final):**

   | Side | Length |
   |---|---|
   | Side A: end A → M08-head | **1,635.4 mm** (target 1,635.0; +0.4 mm) |
   | Side A: end A → clamp B jaws | 1,591.8 mm |
   | Side B: M08-head → end B | **1,664.6 mm** |
   | Total | 3,300.0 mm |

   - Clamp A: closed, 28.8 N, tip moved −0.02 mm since L2.
   - End B: on the floor at [540, −975, 0.6] mm, 1,452 mm from the robot base.
   - LC overlap: max 0.128 mm. No robot–solid contacts in the whole run.

**Feeding totals (validated chain):**

| Stroke | Fed |
|---|---|
| L2 (two strokes) | 154.0 + 154.7 mm |
| L3 | 153.2 mm |
| L4 | 152.9 mm |
| L5 | 151.0 mm |
| L6 | 152.1 mm |
| L7 | 46.5 mm |
| **Sum of strokes** | **964.4 mm** |

- Net change at M08-head: 670.4 → 1,635.4 mm = 965.0 mm. The 0.6 mm difference is small slide-backs while the string
  was not held, plus the +0.65 mm while clamp B was raised and closed.

Seven strokes, max slip 0.19 mm (L2 stroke 1, fixed wrist). Step L is complete. Additional mains are not started and
await approval.

## M07 from `after_LC` (run `_m07`, 2026-11-20/21): M0–M5b PASSED, stopped before M5c — the released long tail does not settle

Script `six_mains/m07_test.py`. It subclasses `step_L_test.StepLRun` and reuses:
- A12, A13 and A14 from run 11;
- step L's string-tracking stroke, wide release, pre-settle and reach-based settling.

Checkpoints are in `checkpoints/m07/`. `after_LC` was loaded read-only, and the md5 of every `checkpoints/step_L/*.pkl` is unchanged (`results/md5_step_L_before_m07.txt`). Physics, hardware, geometry and all limits are unchanged. Setting A was re-applied from M0.

**Validated chain (last valid checkpoint: `checkpoints/m07/after_M5b.pkl`)**

| Step | Result | Loop (mm) | Tail out of M07-head | Max force | Slip | Max overlap |
|---|---|---|---|---|---|---|
| M0 | skipped (see try 1) | 1,241 | — | — | — | — |
| M1 (A12) | grasp beyond clamp A while it was closed; clamp A opened after ≥ 2 N per finger | 1,241 | — | fingers 32.6 N | — | 0.502 mm |
| M3 (A13) | 294.6 mm drawn through M07 | 1,241 → 947 | — | fingers 37.5 N | — | 0.090 mm |
| M4 (A14) | 4 pushes, 3 regrasps, end 68.2 mm out (target 65) | 947 → 862 | 68 mm | fingers 46.7 N, jaws 21.3 N | — | 0.167 mm |
| M5a | stroke 1: 146.8 mm for 150.4 mm hand travel | 862 → 715 | 215 mm | pull 0.19 N | 0.15 mm | 0.463 mm |
| M5b | stroke 2: 145.1 mm for 150.4 mm | 715 → 570 | 360 mm | pull 0.11 N | 0.24 mm | 0.151 mm |

Over M1–M5b:
- No robot–solid contact.
- The division moved at most 0.021 mm at M08-head and at most 0.01 mm in clamp B's jaws (limit 1 mm).
- Clamp slides moved at most 0.025 mm.
- Clamp A closed before every release.
- The pull line was heading −20°, rise 20°: the first one the planner accepted, away from side B.

The first validated hand-over-hand strokes at a **head** hole are M5a and M5b.

**Attempts and recoveries.** Every failed branch is archived (`results/*_m07_try<N>_*`, `checkpoints/m07/try<N>_*`).

| Try | Stopped at | Cause | Action |
|---|---|---|---|
| 1 | M0 | Laying side B toward +x bent it around TF7000 `post_head_R`: 1.86 N carry pull, 0.670 mm overlap at the release (hard stop). | Side B is left alone; M4 pushes end A 65 mm out so that head grasps are 48 mm out, 13.5 mm from side B (planner-checked). |
| 2 | M1 | My clamp B check measured inside a grasp search window (`arc_window`). Measurement bug, no motion. | Fixed. |
| 3 | M4 | `tm_core.clamp()` records "closed" only after the closing ramp, so the validator saw an "open" clamp at 9.24 N. | Clamp marked closed before the command, as LC did. |
| 4 | M5b | The released 215 mm tail vibrated: 65 mm range, not decaying. | Tail unloaded onto its rest line before release. |
| 5 | M5c | The 360 mm tail swung like a seesaw about the hole: KE "jump" 3.51×, a steady swing, hard stop. | Unload aimed at the measured rest shape (14° drop). |
| 6 | M5c | Grasp missed: the string sagged 5.3 mm during the 3 s descent. | Re-measure-and-follow before closing; retry on a miss. |
| 7 | M5c | Planner: no lift from the lowered pose (link3 against the frame). | 135 mm strokes; unload and retreat planned together. |
| 8 | M5d | The released 487 mm tail swung (34 mm/s RMS). Also a crash: old `settle_reach` `KeyError 'why'`. | Look-ahead rest prediction added (matches the measured shape within ~1 mm); crash fixed. |
| 9 | M5d | Same swing; the look-ahead did not help. The 300 mm beyond the fingers drops at release. | Validated slide-back regrip tried. |
| 10 | M5c | The string left the open fingers during the slide (12.2 mm). | — |

**Blocker (root cause).**
- In this model a released free tail longer than about 360 mm swings with almost no damping.
- On a copy of the swinging 487 mm tail (`diagnostics/m07_tail_rest/decay_487mm_tail.json`), 90 s of simulated time showed no decay: the tail RMS keeps beating between 5 and 41 mm/s.
- The validated settling rule needs the string within 30 mm of the next grasp below 5 mm/s. The validated check measured 4.9–10.5 mm/s there indefinitely.
- So hand-over-hand with a release between strokes cannot continue past a tail of about 360–490 mm. M07 still needs about 420 mm of loop drawn out, so the tail must reach about 830 mm.
- Every remaining fix needs a decision outside the authorization (see the report).

## Next-hole-first M07 → M06 (run `_nhf`, 2026-11-22): handoff Q1–N5 VALIDATED; M07 feed N6a stopped (grasp blocked by the loop's shape)

Runner `six_mains/nhf_test.py`; checkpoints `checkpoints/nhf/` (new folder; `checkpoints/m07/` and `checkpoints/step_L/` untouched).
Planner studies: `diagnostics/next_hole_first/` (`nhf_feasibility.json`, `nhf_long_lead.json`). Video:
`research_videos/next_hole_first/nhf_handoff.mp4` (recorded states only). All new steps open in `six_mains/replay_viewer.py` (group "NextHole").

**Start point:** `checkpoints/m07/after_M4.pkl`, not `after_M5b`. In `after_M5b` the 360 mm free tail swings without decaying, so its tip can't be grasped.

### Planner-only feasibility (before any physics)

- **Clamp A on M06 must sit ≥ 67.5 mm inside M06-head.** Clamp B holds the division on M08, 30 mm inside M08-head, and the gap between the clamps is:

  | Clamp A depth | Gap to clamp B |
  |---|---|
  | 62.5 mm | 0 (touching) |
  | 65 mm | 2.2 mm |
  | 67.5 mm | 4.7 mm |
  | 70 mm | 7.2 mm |

  The lowered clamp path from M07 to M06 stays ≥ 5.6 mm from the frame, ≥ 4.7 mm from clamp B and ≥ 5.4 mm from the string. The Panda stays 78 mm away.
- **Collision-free:** the carry to M06-head, the push, release openings of 3.5–5.6 mm at the wall, the M06 grasp beyond clamp A (3.0 mm from clamp A) and the 240 mm pull across M06.
- **String budget:** side A has 1635 mm from M08-head. With snug loops, about 535 mm is left beyond M06-throat; with 100 mm loops, about 385 mm.

### Validated physics (all checks passed)

| Step | What | Result |
|---|---|---|
| Q1 | M5a stroke from `after_M4`, 100 mm, tail unload, release with clamp A on M07 | 99.3 mm drawn for 101.9 mm of hand travel. Max pull 0.19 N, max slip 0.14 mm. Tail 68 → 168 mm, throat loop 862 → 763 mm |
| Q2 | M5b grasp 48 mm outside M07-head (settling, 13 mm rule), then keep holding | Grip 119.4 mm behind the tip, 36/42 N. Clamp A opens |
| P4 | Second pull while holding end A, heading −20°, 10° down, 250 mm | Tail 167 → 415 mm, throat loop 763 → 515 mm. Max pull 0.38 N, slip 0.01 mm |
| N2 | Carry end A around to M06-head (hand turns 180°), aim | End 6.0 mm in front of the hole, 1.7 mm off its axis (0.2 mm after aiming) |
| N3 | One push into M06-head, held throughout | Hand 121.4 mm, tip 121.4 mm (no slip). End 101.5 mm past M06-head's inner end (82.5 mm needed) |
| N4 | Clamp A opens on M07, lowers, moves to M06 at 67.5 mm, centres (+0.12 mm), rises, closes; the Panda holds | Jaw centre 0.54 mm off the M06 axis. Squeeze 28.4 N. End 31.0 mm beyond the jaws |
| N5 | The Panda lets go (5.6 mm planner-checked opening), lifts, 2 s watch | End A moved **0.0 mm** in clamp A. Head loop 296 mm, throat loop 518 mm |

Across Q1–N5 (109 s simulated, 49 min wall time):
- no robot contact with any solid;
- max string–frame overlap 0.23 mm (limit 0.625);
- division at M08 moved ≤ 0.008 mm, and the string moved ≤ 0.01 mm in clamp B;
- the robot touched loose string with at most 0.33 N, dragging it 0.18 mm;
- max finger–string force 37.5 N.

### Failed attempts (recorded, archived as `results/*_nhf_try*`)

| Try | Step | Stop | Root cause → correction |
|---|---|---|---|
| 1 | N1 (from `after_M5a`) | String near the tip of the 215 mm free tail still moving 16–17 mm/s after 3 × 10 s | Free tail ≥ ~150 mm does not settle → start from `after_M4` and never release the tip |
| 2 | N3 push 1 (lead 18 mm) | Robot on loose string 1.06 N at the slide-back | See try 3 |
| 3 | N3, wider slide opening | Same 1.06 N, at the release | **The released end sprang out of M06-head's bore** (y −161.6 → −185 mm, 25 mm up, in 0.17 s). The stiff U-loop plus its weight pull it out along the axis, and the bore gives no axial hold → the end must be held until clamp A closes on M06: one push of ~108 mm with the grip ~106 mm behind the tip (planner-checked) |
| 4 | P3 walk-back regrips along the 218 mm straight tail | Robot pressed loose string 23.7 N at the regrasp | Released tail sagged 31 mm at the grip → the long lead is taken with the validated M5a/M5b pair instead (Q1/Q2) |
| 5 | N6a, grasp descent | Hand dragged loose string 10.1 mm (0.08 N) | Loop hangs as a vertical "O" (below) |
| 6 | N6a, hand rolled by a fingertip-line clearance check | Same drag | Check ignored the hand body |
| 7 | N6a, rolls checked with the planner against real geometry, 10 mm margin | No roll keeps the robot 10 mm from the loop (best 60° roll: 3.7–5.0 mm). Stopped by hand: the remaining retries only moved the grasp search start, so they could not change the result | — |

### Where it stops: the loop's shape blocks the M07-leg grasp

After N5 the released loop **settles quickly**. Near the grasp it slowed 7.2 → 2.2 mm/s and passed the settle rule within 8 s, unlike the free tail. But it hangs as a vertical "O":
- the fixed M06 leg rises from M06-head to +26 mm above the string plane at 80–100 mm out, then curls down;
- the M07 leg forms the lower arc, 5–40 mm below the plane, about 8–10 mm sideways from it.

Every M07-leg point that meets the 13 mm open-finger rule (side B is 6.5–7.4 mm away at 12–30 mm out, so the first such point is 104 mm along the leg) has the M06 leg 40–60 mm above it, where the hand body sits at the grasp pose.

The M06 leg can't be pulled instead: its end is fixed by clamp A, so pulling it draws nothing through M07.

**Last valid checkpoint:** `checkpoints/nhf/after_N5.pkl`. End A is held in M06 by clamp A, the division is held by clamp B, and the throat loop is 518 mm. M07 is not complete; M06 has not started.

### Simplest proposed fixes (not run; decision needed)

1. **Shape the head loop before the Panda lets go (procedure only).** Carry and lower the end in N2 so the M06 leg leaves M06-head going *down* and the loop opens downward with the M07 leg reachable from above. Re-run N2–N5 from `after_P4` (~25 min), then N6. No limit, physics or hardware change.
2. **Lay the loop aside.** Grasp the M06 leg's upper arc (reachable from above) and lower it to the −x side before each M07 stroke. Adds one manipulation per stroke.
3. **Accept a 5 mm robot-to-loop planning margin** for this approach (instead of 10 mm). This loosens a validated limit, so it needs approval.

## Single moving reserve loop: M07 transfer (run `_nhf`, T steps, 2026-11-22/23)

**Strategy (user, 2026-11-22):** one reserve loop moves from main to main. After next-hole-first (end A in clamp A on M06, `after_N5`), every stroke pulls string out of M07-head. It shortens the old loop M08-throat → M07-throat and lengthens the new loop M07-head → M06-head by the same length. M07 is complete only when the measured completion condition holds, not after a fixed number of strokes. Code: `six_mains/reserve_loop.py` (a mixin; per-main configuration `RL_WORK`, `RL_NEXT`, `RL_OLD`), steps T01–T12 and TC in `nhf_test.py`.

**Completion condition** (`rl_completion`; all parts must pass; no safety limit changed):

| Part | Measure | Limit |
|---|---|---|
| Old loop taken up | old loop − straight chord between M08-throat and M07-throat (10.7 mm) | ≤ 25 mm |
| Old loop on the frame | farthest old-loop point from that chord | ≤ 8 mm |
| Transferred | old loop shortened vs new loop lengthened since `after_N5` | differ by ≤ 5 mm |
| M07 seated straight | M07 string − hole-to-hole polyline | ≤ 3 mm |
| No tension | final take-up is the validated 1 N snug only | 1 N |
| Tip held | clamp A closed and squeezing end A in M06 | — |
| Stays seated | old loop regrowth in the 3 s watch after the Panda lets go | ≤ 5 mm |

At `after_N5`: old loop 518.3 mm (slack 507.5 mm, bulge 215 mm), new loop 296.0 mm, M07 excess 1.2 mm.

**Planner finding (`diagnostics/next_hole_first/loop_access.py`):**
- Within 100 mm of M07-head every approach fails:
  - from above, the hand meets the M06 leg;
  - from the side, the fingers come 3–6 mm from side B;
  - otherwise the robot hits the frame or TF7000.
- From 120 mm along the loop, the hand clears all other string by 18–24 mm.
- A grasp at arc *s* on a loop of length *L* can feed only about *L* − 2*s* before the leg to the clamped tip straightens. A guard ends each stroke while that leg still has 20 mm of slack, so the pull never reaches clamp A.

**Validated physics:**

| Step | Grasp (along loop) | Hand | Drawn through M07 | Old loop | New loop | Max pull | Slip |
|---|---|---|---|---|---|---|---|
| T01 | 120 mm, robot ≥ 15.8 mm from all other string on the whole path | 39.8 mm | 40.7 mm | 518.3 → 465.0 mm | 296.0 → 349.7 mm | 2.21 N | 0.09 mm |

For T01, transferred 53.3 mm and gained 53.7 mm. The old loop went on shrinking by 11.6 mm after the release; it did not grow back. End A moved 0.0 mm in clamp A. Max overlap 0.447 mm. Checkpoint `checkpoints/nhf/after_T01.pkl`.

**Failed tries (all stopped by the monitors; no robot–solid contact):**

| Try | Step | What happened | Correction tried next |
|---|---|---|---|
| 8 | T01 | The joint-space approach from M06-head swept the hand past the tip leg (≈12 mm) and threw it; the follow-up correction dragged it 10.1 mm | 10 mm gap checked along the WHOLE approach; lift / high / descend variants |
| 9 | T02 | The planner found no grasp: the departure from the post-release pose (already 5.9 mm from the loop) failed the plain minimum-gap rule | Departure rule: move away monotonically, then stay ≥ 10 mm (and a pre-filter: T02 planning in 132 s instead of > 2 h) |
| 10 | T02 | Code bug: the stroke end needed 0.1 mm of tracking accuracy, so it looped 546 times (stroke itself fine: 62 mm fed for 60 mm, 1.67 N) | 1 mm end tolerance, increment cap |
| 11 | T02 | Release: 15 mm opening, straight lift, then narrowing the fingers pressed the slack tip leg (1.55 N > 1 N) | Back out along the approach axis; narrow only when ≥ 10 mm clear |
| 12 | T02 | The 15 mm opening swept the right finger into the tip leg where it leaves the grip; backing out dragged it 10.3 mm | Narrowest validated opening (3.5 mm) |
| 13 | T02 | After a 3.5 mm release and 110 mm of backing out, the tip leg still lay on the hand (−2.2 mm); the automatic re-grasp was then rejected by the planner (hand vs TF7000 bar) | — (retry limit) |

**Blocker (T02):** the leg from the grip to the clamped tip (~215 mm, slack by design) hangs from the grip and drapes over the hand and fingers during the stroke. When the Panda lets go, it rests on the hand, and every way of leaving drags or presses it. In T01 the grip was 120 mm along a 296 mm loop and the leg did not drape; in T02 it was 135 mm along 350 mm, at roll 90° (the hand approaching from the side).

**Possible fixes (not run; decision needed):**
1. **Choose grasps whose tip leg falls away from the hand.** Add a planner rule: at the stroke end, the tip leg's first 60 mm beyond the grip must hang on the side away from the hand (below the pads, opposite the approach axis), else reject the candidate. This only constrains the planner. Recommended.
2. **Hand-over-hand release:** before letting go, lay the tip leg down by moving the grip down and out until the leg rests on nothing but itself. This adds a motion.
3. Accept light touches of slack string during the release (above 1 N / 10 mm). This changes a validated limit and needs approval.

### Reserve-loop transfer continued (run `_rlT`, 2026-11-23; checkpoints `checkpoints/nhf_transfer/`)

The planner-only diagnostics `diagnostics/next_hole_first/release_geometry.py`, `release_nearest.py` and `release_piece.py` read the recordings to find the real cause of the release failures. They place the string in the hand frame and list every finger–string contact.

**Finding 1, tip leg (T02 tries 11–13).** From the moment of the grasp, the leg 30–90 mm past the grip sat 4–26 mm behind the fingertip plane and lay on a finger. The hand had come in from inside the loop's curve. T01 had the same contact; only its wide release got away with it.
- **Rule 1 (planner):** the measured tip leg 30–120 mm past the grasp must lie beyond the pad, on the fingertip side (hand frame z ≥ 0).
- **Rule 2 (planner):** the predicted tip leg at the stroke end, modelled both taut and hanging, must be ≥ 10 mm from the whole robot at the release opening and along the 110 mm back-out.
- Rule 2 alone still accepted the failing grasp (s 135, roll 90); rule 1 rejects it.
- **Check before letting go (physics):** the measured string is checked again. The back-out direction is chosen from five tilts about the string; if none keeps 10 mm, the hand keeps holding.

| Step | Grasp | Hand | Drawn through M07 | Old loop | New loop | Max pull | Slip | Leg gap at release |
|---|---|---|---|---|---|---|---|---|
| T02 | 150 mm, roll 120° (from outside the curve) | 39.8 mm | 40.1 mm | 465.0 → 368.3 mm | 349.7 → 446.3 mm | 2.12 N | 0.02 mm | 17.1 mm |

For T02, 96.7 mm left the old loop and the new loop gained 96.6 mm. After the release the old loop kept shortening (by 56.4 mm). Checkpoint `nhf_transfer/after_T02.pkl`.

**Finding 2, released piece (T03, grasp 195 mm, roll 120°).** The pull was fine (tip leg 17.8–19.8 mm from the hand), but the piece that had been gripped did not come free.

| Try (archive `results/*_rlT_try<k>_*`) | Correction | What the recording shows |
|---|---|---|
| 1 `T02ok_T03release` | — | The released piece stayed against the right pad's inner face (2 mm from the pad) for the whole 110 mm back-out; the two re-grasps were then refused by the planner. |
| 2 `T03centring` | Centre the open hand on the string | The string ran 21° across the pads and was bent round the right pad's outer end at 1.0–1.5 N; centring cannot free that. |
| 3 `T03turn` | Turn the open hand to lie along the string | The turn worked (string within 1–3° of the pads), but the string still pressed 1.5 N on the right pad and moved about 12 mm during the first 15 mm of back-out. Stopped by the new drag check. |
| 4 `T03side` | Step sideways (2 mm steps, up to 16 mm) toward the pressed side | The hand moved 12 mm; the string stayed at −2.8 mm in the hand frame, pressing 1.5–1.8 N, and moved with it. Back-out: 14.9 mm in a 15 mm move. Stopped. |
| 5 `T03unload` | Still holding, ease the pull off (pads under 0.7 N) | On opening the string again moved straight onto the right pad (≈1 N); back-out: 16.2 mm in 15 mm. Stopped. |

The force stays roughly constant over 12 mm of sideways travel, so it is neither the tension of the leg to M07 nor the string's own spring-back. The contact normal has a large component along the pad ridges (R_pad_x0 / R_pad_x1), so the released string is most likely wedged between the right pad's ridges.

That contact is 1.0–1.8 N, above the 1 N limit for the robot on loose string. The validation counted it under "fingers grip the string", so the monitor did not flag it. The drag check that measures how far the piece moves stopped every one of these tries before any further drag. There was no robot–solid contact.

**What freed the released piece.** These were added in order through the T03 tries. All are planner-checked motions; no limit changed.
1. Still holding, the hand eases back along the stroke in 2 mm steps (at most 12 mm) until the force at the grip is < 0.2 N. This is the one that made the difference: the pull dropped from 2.2–3.6 N to 0.5–0.9 N before the fingers opened.
2. The hand opens and turns about its own axis to lie along the measured string.
3. It steps sideways while a finger still touches the string. This was needed once, in T04: 0.25 N → 0 in 6 steps.
4. Two 15 mm back-out moves, each with the drag check (the released piece may move at most half the hand move while touching a finger).

T03 was then run from `after_T02` with grasp (195, 120°) excluded (`--exclude T03:195:120`); its five tries are in the table above.

**Validated strokes (run `_rlT` try 6; archive `results/*_rlT_try6_T03toT06ok_TCslack.*`):**

| Step | Grasp | Hand | Drawn through M07 | Old loop | New loop | Max pull | Slip | Pull before opening | Leg gap at release | Finger–string force in back-out | Old loop after release | Wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T03 | 195 mm, 150° | 49.8 mm | 49.6 mm | 368.3 → 319.5 | 446.3 → 495.1 | 2.24 N | 0.02 mm | 0.49 N | 18.8 mm | 0 N | +0.8 mm | 734 s |
| T04 | 195 mm, 120° | 89.6 mm | 88.6 mm | 319.5 → 231.6 | 495.1 → 582.5 | 3.61 N | 0.08 mm | 0.87 N | 17.6 mm | 0 N | +0.3 mm | 1077 s |
| T05 | 180 mm, 90° | 134.9 mm | 134.1 mm | 231.6 → 112.5 | 582.5 → 700.7 | 0.95 N | 0.02 mm | 0.15 N | 24.7 mm | 0 N | +13.7 mm | 1383 s |
| T06 (1 N snug) | 60 mm, 30° | 26.4 mm | 26.3 mm | 112.5 → 102.2 | 700.7 → 711.6 | 1.04 N (snug end) | 0.01 mm | 0.17 N | 10.7 mm | 0 N | +13.2 mm | 901 s |

- During the back-outs the released piece sometimes moved 20–47 mm while no finger touched it. That is the loop settling on its own, not drag.
- Clamp A held end A (moved 0.0 mm), and clamp B held the division throughout. No robot–solid contact and no robot touch of the string away from the grip in T02–T06.
- Deepest overlap 0.558 mm, in "T04: ease the pull off before letting go".
- Simulated time 813.6 → 1003.1 s for T02–TC. Wall time: 976 s (T02) + 4164 s (T03–TC).
- The checkpoints `after_T07` … `after_T40` are the same state as `after_T06`: those steps were skipped once the snug had ended.

**TC: M07 NOT complete.** After the 3 s watch:

| Part | Value | Limit | Result |
|---|---|---|---|
| Old loop taken up | slack 91.5 mm | 25 mm | fail |
| Old loop on the frame | bulge 42.5 mm | 8 mm | fail |
| Stays seated | regrew 13.2 mm (89.0 → 102.2 mm) | 5 mm | fail |
| Transferred | 416.1 mm left the old loop, 415.6 mm gained by the new loop (−0.5 mm) | 5 mm | pass |
| M07 seated straight | excess 1.99 mm | 3 mm | pass |
| Snug by force, not tension | 1.04 N | — | pass |
| Tip held | clamp A closed and squeezing end A | — | pass |

**Blocker (needs a decision).** With about 90 mm of slack still in the old loop, the friction of the string through the M07 holes and on the frame already resists the 1 N snug force. It also springs back by about 13 mm when the hand lets go. So the 1 N snug, which by the rule takes over once the old loop is under 150 mm, cannot take the old loop up to the 25 mm limit. Taking up the rest needs either a larger pull, i.e. string tension, which is outside the plan, or a different take-up motion. Last good state: `checkpoints/nhf_transfer/after_T06.pkl`.

### Adaptive take-up of the last old loop (run `_rlTU`, 2026-11-23; from `nhf_transfer/after_T06`)

The proposal: keep making normal strokes below 150 mm, capped by the 4 N stop, until about 10 mm of excess slack is left. This replaces the 1 N snug. It is opt-in: `nhf_test.py --takeup` uses `reserve_loop.py RL_TAKEUP_*`. The completion thresholds and safety limits are unchanged.
- Increments are (slack − 10 mm)/4, clipped to 1–5 mm. They drop to 1 mm, at half speed, above 2.5 N or under 30 mm of slack.
- The stroke ends at the target, at a 3.5 N working ceiling, or when the force rises 0.4 N over 3 increments while the loop shortens less than 1 mm.
- At most 3 take-up strokes.

**Feasibility checked first (planner and analysis only).** Diagnostics are `diagnostics/next_hole_first/old_loop_geometry.py` and `.json`, plus `rl_dry_run_after_T06.json`.
- **Geometry.** The two throat-hole entries are 10.7 mm apart. The frame surface lies on that chord, so the routing length is about the chord plus the two bends at the hole edges, a few mm. The old loop does not hang: it stands out 42.5 mm in the string plane and sags only about 4 mm. It is held up by the string's bending stiffness.
- **Force.** In T05/T06 the pull force fits F ≈ 5090/L² + 0.30 N (L = old loop in mm, rms 0.07 N), as expected for an elastic loop.
  - At 10 mm of slack (L ≈ 21 mm) the fit predicts about 12 N.
  - At the 25 mm completion limit (L ≈ 35 mm) it predicts about 4.5 N.
  - The 8 mm bulge limit needs a loop of about 22 mm or less.
  - After release, the loop springs back until its elastic push equals the hole friction, about 0.8 N, at a loop of about 100–112 mm. This was measured: T05 grew 98.8 → 112.5 mm and T06 grew 89.0 → 102.2 mm.
  - So the 10 mm target and the slack, bulge and regrowth limits were predicted to be out of reach at ≤ 4 N. One bounded stroke was run to measure this rather than extrapolate it.
- **Planner.** It accepted a grasp 75 mm from M07-head at roll 30°: 135 mm travel, robot gap 10.5 mm, tip-leg gap 23.4 mm, release 3.5 mm.

**T07 take-up stroke: FAIL, a safety stop on string–frame overlap.** In increment 15 the overlap was 0.644 mm (limit 0.625; 0.779 mm in the step), at piece 414. That piece is in the old loop near the M08-throat hole edge (`racket_col_ring_0000_mid0`). Traced from the recording with `takeup_trace.py`:

| t (s) | Old loop | Slack | Bulge | M07 excess | Deepest frame overlap |
|---|---|---|---|---|---|
| 1007.5 | 102.2 | 91.5 | 42.5 | 0.54 | 0.03 mm |
| 1010.0 | 79.4 | 68.7 | 32.5 | −0.22 | 0.19 mm |
| 1012.0 | 64.8 | 54.1 | 25.5 | −0.37 | 0.07 mm |
| 1014.5 | 54.4 | 43.6 | 19.5 | −0.42 | 0.19 mm |
| 1014.75 | — | — | — | — | 0.644 mm (stop) |

- Frame contact force on the string reached 37 N at the throat hole edges.
- Clamp A: end A at the jaws moved 33.89 → 33.87 mm. Clamp B held.
- No robot–solid contact, no robot touch on loose string, finger slip negligible.
- No checkpoint was written (`checkpoints/nhf_takeup/` is empty). The archives are `results/*_rlTU_try1_T07overlap.*`.

**Conclusion.** M07 cannot be completed by pulling within the existing limits.
- The overlap limit was reached at about 44 mm of slack, still far above the 25 mm completion limit and 4× the proposed 10 mm target.
- Pulling further raises the force roughly as 1/L².
- Each release springs back to about 100 mm.
- The cause is the string's bending stiffness in the short loop, pressed against the throat hole edges. This is physical, not a planning issue. No different grasp or pull line changes the force needed at the old loop.
- No retry was made: slower or finer moves would at most avoid the transient overlap, and could not meet the slack (25 mm), bulge (8 mm) or regrowth (5 mm) criteria at ≤ 4 N.

**Options for a decision:**
1. Accept a stiffness-limited seated loop for an untensioned main: a measured rest loop of about 100 mm. That would mean new completion criteria based on measured equilibrium, which is a criteria change.
2. Hold the loop down mechanically while it is short (a clamp or holder at the throat), which is a hardware change.
3. Leave the take-up to the tensioning step, as a real stringer does, once a tension operation is planned and validated.

Last good state: `checkpoints/nhf_transfer/after_T06.pkl`.

### Maximum safe slack transfer: M07 PARTIALLY SEATED (runs `_rlTU2`, `_rlTU3`, 2026-11-23; from `nhf_transfer/after_T06`)

The goal changed: transfer as much of the old loop as is safely possible, without forcing it to 10 mm or 0 mm. The completion thresholds are unchanged.

**What changed after T07 try 1.** A fine trace of the try-1 recording (`takeup_trace.py`) showed the overlap was not a smooth rise. The loop stopped shortening at 52 mm while the hand went on. About 0.1 s later the string jammed on the M07-throat hole edge, and overlap went 0.18 → 0.64 mm in under 60 ms. The new rules (`reserve_loop.py RL_TAKEUP_*`) are:
- 1 mm moves at a quarter of the tail speed below a 75 mm loop.
- Stop at 0.25 mm string–frame overlap (40 % of the limit), measured after every move.
- Stop when 2 moves in a row shorten the loop by less than half the hand move.
- Stop at a loop floor.

| Try (archive) | Floor | Outcome |
|---|---|---|
| 1 `results/*_rlTU_try1_T07overlap.*` | — | Safety stop: overlap 0.644 mm at a 52 mm loop (see the section above) |
| 2 `results/*_rlTU2_try2_T07jam62.*` | 60 mm | Smooth 102.2 → 61.9 mm (overlap ≤ 0.21 mm), then the loop jammed again: the pull went to 4.90 N within one 1 mm move (safety stop on pull force). No checkpoint. |
| 3 `results/*_rlTU3.*` | 72 mm, 10 mm above the higher jam | **Passed.** T07 then TC. |

**T07 (try 3).**
- Grasp 75 mm from M07-head at roll 30°, robot gap 10.2 mm. Hand 33.0 mm, 33.0 mm drawn through M07-head.
- Old loop 102.2 → 71.7 mm; new loop 711.6 → 741.7 mm.
- Max pull 2.57 N (stop 4 N), slip 0.0 mm.
- Ended at the 71.7 mm floor ("old loop ≤ 72 mm").
- The pull was eased to 0.13 N before opening.
- Back-out: tilt 0°, path gap 12.4 mm. At the stroke-end pose the right finger was 9.4 mm from string about 1 m along from the grip; the existing departure rule allows that. Finger–string force during the back-out was 0 N.
- No regrowth after release (0.0 mm).
- Deepest string–frame overlap 0.428 mm (limit 0.625). It came between the per-move checks and was caught by the every-step monitor; it sits at the M07 main's bend over the throat bridge (`racket_col_throat_0312`).
- No robot–solid contact, no robot touch on loose string, 0 mm drag. Wall time 535 s.

**TC (3 s watch, the old loop measured each second).**

| Part | Value | Limit | Result |
|---|---|---|---|
| Old loop taken up | slack 61.0 mm (loop 71.7 mm, chord 10.7 mm) | 25 mm | fail |
| Old loop on the frame | bulge 29.2 mm | 8 mm | fail |
| Stays seated after release | grew 0.0 mm; loop 71.7, 71.7, 71.7, 71.7 mm over 3 s | 5 mm | pass (stable) |
| Transferred | 446.6 mm left the old loop, 445.7 mm gained by the new loop (−0.9 mm) since after_N5 | 5 mm | pass |
| M07 seated straight | excess 2.45 mm | 3 mm | pass |
| Pull within the force rule | max 2.57 N | 4 N stop | pass |
| Tip in clamp A on M06 | closed, 28.4 N squeeze; end A at the jaws 33.89 → 33.86 mm | — | pass |
| Division | clamp B closed, 28.0 N; string at the jaws 1591.81 mm (after_T06: 1591.82) | — | held |

TC deepest overlap was 0.153 mm. Simulated time 1000.1 → 1024.6 s; wall time 604 s for the run.

**Status: three separate things.**
- **M07 threading: complete.** The string runs through M07 head to throat, M07 lies straight (2.45 mm excess), and the tip is secured in clamp A on M06.
- **Slack transfer: completed as far as safely feasible.** 446.6 mm moved. A residual old loop of 71.7 mm (61.0 mm slack, 29.2 mm bulge) is stable.
- **Original completion criteria: NOT met** (slack and bulge). The cause is the string model's stiffness: rigid pieces with elastic joints in a short loop. Taking it up further jams at the throat hole edge, at 52–62 mm and up to 4.9 N.
- **Final tensioning: not performed.** M07 is not tensioned.

Checkpoint: `checkpoints/nhf_takeup/after_M07_partially_seated.pkl` (= `after_TC.pkl`). `after_T08` … `after_T40` there are copies of `after_T07` (skipped steps). No `after_M07.pkl` was written. Replay: `replay_viewer.py --step T07` (group "TakeUp").

**Does the residual loop block M06? (planner only, `diagnostics/next_hole_first/m06_access.py`).** M06 runs head → throat: end A leaves M06-throat (10.7 mm from M07-throat) and goes into M05-throat. Grasp points on the tip's future path were checked: hand along the hole axis, 12 rolls, collision-free IK, robot ≥ 10 mm from all existing string.

| Grasp point | after_T06 (loop 102 mm) | after_M07_partially_seated (loop 72 mm) |
|---|---|---|
| 20 mm out of M06-throat | best −2.1 mm, into the old loop | best −2.1 mm, into the old loop |
| 40 / 60 / 90 mm out of M06-throat | no collision-free IK (fingers and hand on the racket throat; links on TF7000 throat posts, pads, chassis) | same |
| 120 mm out of M06-throat | 4 rolls OK, 50 mm clear | 4 rolls OK, 50 mm clear |
| 20 / 40 mm in front of M05-throat | no collision-free IK | same |
| 60 mm in front of M05-throat | 1 roll, 18.1 mm from the old loop | 1 roll, 28.0 mm from the old loop |
| 90 mm in front of M05-throat | 1 roll, 42.6 mm | 1 roll, 50 mm |

The residual loop reaches 5.3 mm toward M06 and stands 27.8 mm off the frame, so it rules out grasps within about 20–30 mm of M06-throat. The emerging tip itself will pass about 5 mm from it (string–string, not a robot contact). Most poses just outside the throat are blocked by the racket throat and the TF7000 posts whatever the loop does. That is an M06 planning problem (tilted string and hand poses, the tip pushed further out from inside the bed as M4 did at M07-head), not one caused by the loop.

**Proposal.** Proceed to an M06 planner study from `after_M07_partially_seated.pkl`, with the residual loop recorded as a simulation limitation.

## M06 planner feasibility from the partially seated M07 (2026-11-23; planner only, no physics)

Start: `checkpoints/nhf_takeup/after_M07_partially_seated.pkl` (read only).
- mj_step was disabled.
- No checkpoint or recording was written.

Scripts and JSON are in `diagnostics/m06_feasibility/`:
- `m06_feasibility.py`
- `m06_exit_grasp.py`
- `throat_corridor.py`
- `throat_probe.py`
- `old_loop_whatif.py`

M06 runs head → throat. End A has to come out of M06-throat and go into M05-throat.

**Free space in front of the throat holes** (rays from the hole entry):
- The racket's throat arm lies **48.7 mm** in front of M06-throat along its axis and **23.3 mm** in front of M05-throat.
- In-plane directions turned 10–20° toward the centre are free for about 100–130 mm.
- Directions rising more than about 20–30° above the string plane are free.

| Step | Result |
|---|---|
| G1 grasp end A beyond clamp A's jaws on M06 (A12) | OK: string 22.8 mm ahead of the pad edge; open-finger rule 24.7 mm; robot 15.2 mm from other string |
| G2 clamp A opens, pull across M06, 240 mm (A13) | OK as the validated M3; closed hand 7.9 mm from the M07 main in the bed (the neighbour main, as in M3) |
| G3 push out of M06-throat (A14) | OK; at the push end only the normal 2.1 mm opening is collision-free (3.5 / 5.6 mm hit the frame), as in M4 |
| **G4 grasp the end outside M06-throat** | **BLOCKED** by the residual old loop (detail below) |
| **G5 end into M05-throat** | **BLOCKED** along the axis and when turned in-plane; only 30°-above-plane entries pass (detail below) |
| G6 clamp A M06 → M05-throat (lowered) | OK at 20 mm inside M05-throat's inner end: racket 11.4 mm, clamp B ≥ 4.7 mm (its present distance), string ≥ 20 mm; needs 47.7 mm of insertion |
| G7 reserve-loop strokes at M06-throat | not assessed (needs G4/G5) |

**G4 detail.**
- The residual loop (71.7 mm, standing in the string plane up to 29 mm out of the frame) comes within **3.8 mm** of M06-throat's exit axis, 20 mm out.
- Every reachable grasp 8–35 mm out puts a finger in the loop or at most **3.1 mm** from it (limit 10 mm).
- The open-finger rule gives 3.8–8.6 mm against the 13 mm needed.
- From 40 mm out there is no collision-free IK, because of the throat arm.

**G5 detail.**
- Along the axis, the held string and the fingers hit the throat arm.
- Turned 10–15° in-plane toward the centre, the hand comes 3.9–7.3 mm from the old loop.
- Entries 30° above the plane are clear (hand 14–26 mm from string). They would push the end into the hole at 30° to its axis, outside the validated along-axis A10 insertion.

**What-if** (`old_loop_whatif.py`): the measured loop shape is turned rigidly about its chord.

| Loop turned | G4 at 20 / 30 mm out (robot gap, limit 10 mm) | G5 entry turned 10–15° (robot gap) |
|---|---|---|
| 0° (as now) | −2.1 / −1.0 mm | 3.9–7.3 mm |
| 60° up | 4.4 / 5.3 mm | 5.3–7.1 mm |
| 90° up | 11.8 / 17.4 mm | 7.9–12.8 mm |
| 60° down | 10.7 / 18.4 mm | 11.2–16.0 mm |

The loop's apex (29 mm out of the frame) can be reached with no other string within 10 mm of the robot. So the residual loop could be grasped there and turned out of the plane.

**Conclusion.**
- M06 is **not planner-feasible** from this state with the unchanged rules.
- Not run: no physics, no M06 checkpoint.
- Proposed fixes await approval.

### L1: tipping the residual loop out of the string plane (run `_m06`, 2026-11-24; physics) - FAILED, stopped

Code `m06_test.py` (step L1). Start `nhf_takeup/after_TC.pkl` (= after_M07_partially_seated, read only); output
`checkpoints/m06/after_L1.pkl` + `frames_after_L1.npz`; log `results/six_log_m06.json`, console
`results/run_console_m06_L1.txt`, recording `results/six_recording_m06.npz`.

Planner (`--plan-only`, `diagnostics/m06_feasibility/l1_plan.json`):
- Turning the hand together with the loop hits the racket frame at 6–42°.
- Moving the grip around the arc with the hand orientation kept fixed (the apex tangent lies along the chord) is feasible: grasp at the apex with roll 0.
- Robot to other string: 22.7 mm on the approach and 13.8 mm during the turn; release opening 3.5 mm.

Physics:

| | |
|---|---|
| grasp at the apex | 40.8 / 42.3 N, string 0.07 mm from the pad centre; settled 0.0 mm/s |
| turn | stopped after the **first 3° step**: string force on the grip **1.14 N** ≥ the 1 N "do not force" ceiling; slip 0.26 mm; frame overlap 0.168 mm (limit 0.625) |
| release, back-out | validated release, 3.5 mm opening, no finger force on the string, robot 39 mm clear at the end; no robot–solid contact; robot on loose string 0 N |
| after release (5 s watch) | apex back at **+1.3°** (was 1.1° before, −1.7° held): the loop springs back into the plane within 1 s |
| side effect | old loop **71.7 → 97.6 mm**, head loop 741.7 → 716.7 mm: disturbing the jammed short loop let it relax, and 25.9 mm of string fed back through M07. M07 stays seated (excess 1.91 mm) and clamp A still holds end A (moved 0.02 mm); the division is unchanged |

**Conclusion.**
- In this string model the residual loop is elastic and returns to its in-plane equilibrium.
- It needs more than 1 N even for a few degrees of turn.
- Releasing it also undoes about 26 mm of the transfer.
- Per the instruction (do not force it, stop if it springs back), L1 was not repeated with more force or upward.

`checkpoints/m06/after_L1.pkl` is **not** a basis for M06 (old loop 97.6 mm). Continue from `nhf_takeup/after_M07_partially_seated.pkl`, which is unchanged.

Every remaining way to clear M06-throat needs a decision:
- a passive loop retainer, which changes the hardware;
- a clearance exception for the stationary residual loop at M06-throat, which changes a rule;
- rounded throat-hole edges, so the take-up can seat the loop, which changes the racket model.

The angled entry into M05-throat is still unvalidated in any case: the throat arm is 23.3 mm out along its axis.

### M06 with the residual loop in its natural position (2026-11-24; planner only, no physics)

Scripts: `diagnostics/m06_feasibility/natural_loop_study.py` and `hole_channel.py`. Output: `natural_loop_study.json`, `console_natural_loop.txt`, `hole_channel.txt`. Start: `nhf_takeup/after_M07_partially_seated.pkl`, not `after_L1`.

All distances are from the Panda's real collision geometry (links, hand, both fingers) to the planner's string capsules.

**How the gap is measured.** The planner's string capsules have a radius of 2.125 mm, while the string has 0.625 mm. The validated rule is a planner gap of at least 10 mm (`V.PATH_MARGIN`), which means about 11.5 mm of real clearance. Real surface clearance is the planner gap plus 1.5 mm.

**G4: grasping the end outside M06-throat.** The sweep covered:
- 8 distances out of the hole (10–45 mm);
- yaw of −15, 0 and +15°;
- pitch of −15, 0, +15 and +30°;
- 12 rolls;
- 2 fingertip depths (0 and 3 mm).

| out of the hole (mm) | 10 | 15 | 20 | 25 | 30 | 35 | 40 / 45 |
|---|---|---|---|---|---|---|---|
| best planner gap to the residual loop (mm) | −0.4 | 0.5 | −1.8 | 0.7 | 1.3 | **3.7** | no pose free of solids (throat arm) |
| real clearance (mm) | 1.1 | 2.0 | −0.3 | 2.2 | 2.8 | **5.2** | – |

- 198 poses are free of solids. None reaches 5 mm planner gap, and none reaches 10 mm.
- The nearest part is always the left finger. The rest of the string stays at least 38 mm away.
- Paths for the best poses at 35 mm out (yaw +15° or 0°, roll 0):
  - 40 mm approach: minimum 3.0–3.8 mm planner gap.
  - Closing the fingers: 4.3–4.6 mm.
  - Pull-away along the approach axis or straight up: minimum 4.3–5.1 mm, rising to 15–26 mm after 30 mm.
  - Pull-away along the tail: the finger hits the racket frame within 5–30 mm.
- So the robot passes closest to the residual loop only during approach and closing, with about 5 mm of real clearance, and then moves away.

**M05-throat channel**, measured in the physics collision model:
- It is a square 4.0 × 4.0 mm channel, 12.7 mm long. M06-throat is the same; M07-throat is narrowed by the string already in it.
- Straight-pass angle for a 1.25 mm string is atan(2.75 / 12.7) = **12.2°** in-plane or vertically.
- Aiming band left over: 0.97 mm at 8°, 0.51 mm at 10°, 0.05 mm at 12°, none at 15°. At 15° the string must bend inside the channel, which is a jamming risk.
- At the mouth, the frame piece on one side leaves the channel open to 11.4 mm on that side.

**M05 entry poses** (tip 6 mm before the hole, pad 15–25 mm behind the tip, closed fingers):
- Only entries turned toward the centre are free of solids. Turned the other way, every entry is blocked.

| yaw toward centre | 8° | 10° | 12° | 15° |
|---|---|---|---|---|
| best planner gap to the residual loop (mm) | 8.7 | 7.9 | 7.2 | 6.2 |
| real clearance (mm) | 10.2 | 9.4 | 8.7 | 7.7 |

- Adding ±8° pitch changes these by 0.3 mm or less.
- Leads of 20–25 mm are mostly blocked at 8–10°.
- Not yet checked: the push stroke from these poses into the hole.

**Conclusion.** Under the existing 10 mm planner margin, M06 cannot be done with the loop in place: G4 reaches at most 3.7 mm and M05 at most 8.7 mm. Neither is blocked by actual contact. In both, the nearest robot part stays 5 mm or more (real) from the stationary residual loop.

### M06 with the local clearance exception (2026-11-24; physics) - STOPPED at G5b: tip control lost

The user approved a narrow exception: at least 3.5 mm planner gap to the residual M08–M07 loop near M06-throat and M05-throat. Every other limit stayed unchanged.

The run started from `nhf_takeup/after_M07_partially_seated.pkl` (= `after_TC`). Code: `m06_test.py` steps G1–G7. Checkpoints are in `checkpoints/m06/`. Logs are `six_log_m06g*.json` and `run_console_m06g_*.txt`; failed tries are kept under their own names.

**Residual-loop guard**, sampled in every step:
- stop if the loop moves more than 1 mm from its shape at G1;
- stop if its length changes by more than 2 mm;
- stop on any robot contact with it.

**Steps that passed.** Each saved its checkpoint. String-frame overlap stayed at 0.37 mm or less (limit 0.625). Robot force on loose string and drag were 0 in every passing step.

| Step | Result |
|---|---|
| G1 (A12 on M06) | Grip 41.9 / 36.5 N; clamp A opened; loop moved 0.005 mm |
| G2 (A13) | 216 mm drawn through M06-head (head loop 742 → 525 mm); loop 0.03 mm |
| G3 (A14) | End pushed 47.6 mm out of M06-throat (target 44; the throat arm is at 48.7); narrow 2.12 mm release; clamp A holds M06; loop 0.05 mm |
| G4a (exception grasp) | Grasp 35–37 mm outside M06-throat, planned gap to the loop 3.7–5.7 mm; lift-off draw 13.5 mm (12.2 expected), 2.3 N, slip 0.09 mm; clamp A re-closed; loop 0.05 mm |
| G4b | Not needed: the G4a grip, 12.4 mm behind the tip, was kept |
| G4c | One 200 mm draw, 30° up along the axis: tail 62 → 261 mm, 0.65 N, slip 0.03 mm; planned gap 26 mm to the loop, 50 mm to other string |
| G5a | Carry swept in from the racket-centre side; end aimed on the 8° entry line 6 mm before M05-throat, aim error 0.02 mm; loop 0.15 mm |

**Failed tries and their fixes.** Every stop is recorded, and no checkpoint was saved after a failure:
- **G4a try 1:** stopped at 6.9 N (limit 4 N). G3's overshoot left the tip on the throat arm, and the draw pushed the tip into it. Fix: when the tip is at the arm, the draw lifts it off first.
- **G4a tries 2 and 3:** two errors in my own code.
  - The tail-length check measured the tip's projection on the hole axis, which doesn't grow when the tail is lifted.
  - Clamp A was marked closed only after the close command, so its closing jaws counted as an open clamp pressing on the string at 7.6 N.
- **G4b try 1 (safety stop):** when the Panda let go of the lifted 60 mm tail to regrasp further back, the tail sprang into the throat arm. The string pressed 3.3 mm into the frame (limit 0.625 mm). Fix: no release there; G5 starts with the 12.4 mm grip.
- **G5a tries 1–4:**
  - Try 1 stopped: the right finger pressed 1.34 N (limit 1 N) on the U loop. The tail had buckled round the outer side of M05, so its M06 leg crossed under the fingers 6–13 mm above the hole line.
  - Try 2 (centre-side waypoint above the plane) was refused before any contact: the new tail-contact check found a −0.5 mm planner gap.
  - Tries 3 and 4: routes below the plane were blocked, since the hand comes down from above and hits the racket throat. Try 3 also crashed on a planner memory overflow, now handled.
  - The fix is the multi-waypoint sweep from the centre side.
  - Planner check `g5_m06leg_check.py`: the string leaving M06-throat keeps the fingers 4.7–8.6 mm (real) clear during the push strokes, whether straight or bent down.

**G5b, the angled push into M05-throat: loss of tip control.**
- **Stroke 1 was clean:** tip −6.0 → +5.0 mm, force 0.32 N, slip 0, planned gaps 11.0 mm (loop) and 2.6 mm (worked tail).
- **After the release** (2.12 mm opening, clamp A holding M06) the end sprang out of M05-throat within 0.6 s: +5.0 → −3.2 mm (0.33 s) → −35 → −70 → −120 mm (`g5b_loop_jump.py`, replay of the recording).
- **Contact:** the flying tail came within 1.2 mm of the residual loop and moved it 4.9 mm. The guard stopped the run.
- **Cause:** the curled U loop from M06-throat to M05-throat stores enough bending energy to throw out an end that is only partly inserted. This is the same springback M07's N3 tries 1–2 saw at M06-head.

**Why this is a geometric limitation of the current setup:**
- Clamp A needs the end 38.7 mm past M05-throat's entry (its 11 mm spot; 7 mm touches the racket).
- The throat arm is 23 mm in front of M05-throat on its axis, and 30–40 mm out along 8–10° lines.
- Holding the string 12–25 mm behind the tip, one hold inserts at most 5–14 mm (`g5_push_plan.py`). So the end has to be released partly inserted, and it does not stay.

**State:** `checkpoints/m06/after_G5a.pkl` is the latest valid state: the end held 6 mm in front of M05-throat on the 8° line, tail 262 mm, clamp A on M06, clamp B on M08. All earlier checkpoints are unchanged. No video was made, because M06 is not complete.

### Option 1: a longer, looser U loop for the M05-throat insertion (2026-11-24; physics) - FAILED, stopped

User-approved. The run started from `m06/after_G4c` and saved to `checkpoints/m06_long/`, so `m06/` is unchanged. Tag `_m06long`. Code: `m06_test.py` G4d, plus new checks in G5b. Baseline: `diagnostics/m06_feasibility/u_loop_baseline.py`.

**New guards in G5b before any release.** The end is never let go if:
- the U loop pushes the held end harder than 0.30 N along the entry line; or
- with the grip eased to the validated 0.5 N relax force for 1 s, the end creeps more than 0.5 mm out of the hole.

**G4d (OK):** the validated G4c draw again, one 100 mm pull 30° up and 30° sideways. The tail grew from 262 to 348 mm (0.87 N, slip 0.01 mm, robot ≥ 50 mm from other string). No second pull line was planner-accepted, so the tail stopped short of the 400 mm target.

**G5a (OK):** the centre-side sweep again. The end was aimed 6 mm before M05-throat on the 8° line.

**Measured U loop:**

| | 262 mm tail | 349 mm tail |
|---|---|---|
| Tightest bend radius | 22.0 mm | 24.5–25.3 mm |
| Mean curvature | 20.5 /m | 15.4 /m |
| Bending-energy index | 142 | 124–129 (−12 %) |
| Pull on the grip along the entry line, held before the push | −0.05 N | +0.11 N |
| Same, after stroke 1 (tip 5 mm in), before the release | +2.16 N (replayed, zero velocity) | +0.09 N (live) |

**G5b:**
- **Stroke 1:** tip −6.0 → +5.0 mm, 0.33 N, slip 0, planned gaps 11.1 mm (residual loop) and 7.6 mm (worked tail).
- **Release probe:** with the grip eased to 0.5 N the end crept 7.9 mm out of M05-throat, past its entry, slipping 5.9 mm in the fingers. So the 0.09 N reading understated the spring.
- **Result:** the release was refused and the Panda re-gripped. As the loop surged, though, the string near M06-throat pressed 1.25 mm into the racket frame (limit 0.625 mm, `racket_col_throat_0271`). That was a safety stop, with no checkpoint saved.

**Conclusion:** a third more tail lowered the bending energy by only about 12 %. The loop still springs an end that is only partly inserted straight back out, even against a 0.5 N grip. No length the planner can reach would make a release safe, so the multi-stroke insertion with regrasps is not reliable on this hardware.

**Latest valid states:** `m06_long/after_G5a.pkl` (349 mm tail) and `m06/after_G5a.pkl` (262 mm). In both, the Panda holds the end 6 mm before M05-throat; clamp A is on M06 and clamp B on M08.

### External clamp-A handoff at M05-throat (2026-11-24; planner only) - NOT FEASIBLE

Script: `diagnostics/m06_feasibility/clamp_ext_plan.py`, from `m06_long/after_G5a`; details in that folder's `RESULTS.md`.

- **Reach is not the problem:** clamp A can reach the entry line 3–30 mm outside M05-throat (rail, cross, swivel −8° all within range).
- **It does not fit:** at every spot its tower, head or jaws overlap the racket by 0.2–4.3 mm. The one exception is 10 mm out, where the clearance is +0.6 mm, below the 3 mm clamp rule. The gap between the frame wall at the hole and the full-depth throat arm (10–28 mm in front) is too narrow for the clamp head and open jaws.
- **No higher spot:** the lift only lowers the clamp, so it cannot reach the string where it crosses above the arm.
- **No working cycle:** at the 10 mm spot the Panda's open fingers cannot pass the clamp, so no release-and-regrasp cycle exists.

The passive retainer at M05-throat remains the simplest reliable option.

## M06: M05 single-stroke insertion: alternative gripper poses (2026-11-25, planner only)
Scripts (diagnostics/m06_feasibility): `single_stroke_plan.py` (search), `single_stroke_check.py` (best candidates at 1 mm steps, with clearances), `straight_span_check.py` (free string vs racket). Output: the `*_m06_long.json` files and the `console_single_stroke*.txt` / `console_straight_span.txt` consoles. Start: `m06_long/after_G5a`.

**Not feasible with the existing hand.** The deepest continuous push is **14 mm**; 38.7 mm is needed.

**What was searched.** 162 path families × 12 wrist rolls (0–330°), about 94,000 IK poses checked against the full Panda geometry:
- 32 straight entry lines inside the channel's aim cone (aim band ≥ 0.5 mm, angle 10° or less);
- 130 curved paths of constant radius (60, 100 and 160 mm) bending in eight directions around the entry line, with the hand turning continuously to stay tangent;
- pad positions 4–100 mm out of the entry, so any grasp lead from 10 to 94 mm.

For each pose: one continuous IK chain, the full Panda against solids, at least 3.5 mm planner from the residual loop and at least 10 mm from all other string. The follow-up also checks the free string itself (real radius 0.625 mm) against the racket.

**The geometric facts:**
- **Robot near the frame.** Below a pad position of 6 mm out, the fingers always hit the frame wall around the hole (133 of 162 families). One push therefore needs a lead of at least 38.7 + 6 = 44.7 mm.
- **Straight lines.** Toward the centre, the Panda's far finger hits the throat arm once the pad is more than 22–26 mm out. That is 14 mm of insertion at −10° (lead 20 mm, pad 26 → 6 mm). Away from the centre, the robot fits with the pad beyond the arm (44–100 mm out), but the string itself then passes through the arm (−1.7 to −1.8 mm).
- **The free string is the hard limit.** Every straight line from M05-throat in the entry cone meets the throat arm (`racket_col_throat_0289`–`0305`) within 17–40 mm:

  | yaw (°, − = toward centre) | −10 | −8 | −6 | −4 | −2 | 0 | +4 | +8 | +10 |
  |---|---|---|---|---|---|---|---|---|---|
  | longest straight free span (mm) | 40 | 33 | 30 | 27 | 25 | 23 | 20 | 18 | 17 |

  Pitch does not change these spans: the arm is the full frame depth. Before the tip reaches the channel, the string held by the fingers is a straight cantilever. So the lead plus the 6 mm pre-gap would have to be at least 50.7 mm, longer than the 40 mm maximum.
- **Curved paths (toward the centre, R = 100–160 mm, lead 46 mm).** These clear everything in the planner:
  - Panda to the racket: 1.2–2.6 mm;
  - Panda to the residual loop: 3.9–6.4 mm planner;
  - Panda to other string: 20 mm or more;
  - free string to the residual loop: 5.8–8.2 mm real;
  - Panda to the TF7000: 15 mm or more; to clamps A and B: more than 100 mm;
  - joint steps: 0.012 rad or less;
  - buckling load: 3.6 N at the start.

  These paths are not physically realisable. An unguided cantilever cannot hold an 18–30° bend; the string would go straight and miss the hole. A curve can only form once the channel guides the tip about 12.7 mm in. By then the pad would still have to be on the straight line 33–52 mm out, where the far finger hits the throat arm.
- **Current lead (12.3 mm).** Without regrasping, about 6 mm is the most a single push can insert.

**Conclusion.**
- No pose, grasp lead, approach or reorienting trajectory achieves 38.7 mm in one push. The limits are:
  - the frame wall, which sets a lead of at least 44.7 mm;
  - the throat arm, which allows a straight string of at most 40 mm and keeps the Panda's pad within 26 mm.
- Fingertip extensions don't help. With the 40 mm string limit the pad would have to end 5–19 mm inside the 4 mm hole.
- A different sequence without letting go of the tip needs a guide that holds the end in the hole between strokes. The passive one-way retainer at M05-throat is still the simplest reliable option: it makes the validated 5–14 mm strokes plus regrasps safe.

## M06: M05 insertion with a longer grasp and existing-surface guidance (2026-11-25, planner only)
Script: `diagnostics/m06_feasibility/guide_surface_check.py`. Output: `guide_surface_check_m06_long.json`, `console_guide_surface.txt`. Start: `m06_long/after_G5a`.

**Not feasible: no existing surface can guide the string into M05-throat.**
- **Mechanics.** The part of a pushed string beyond its last support travels straight. A surface it touches can only steer the tip along that surface. A compressed string pressed on a convex edge bows away from it; it can be guided only by a surface on the outside of the bend that it slides along. A guide therefore has to run alongside an entry line inside the channel's 12.2° cone, within about 1 mm, and lead into the mouth.
- **Measured.** 79 entry lines in the cone, in plane and out of plane, were checked against every racket and TF7000 solid, using the real string radius of 0.625 mm:
  - Every line is blocked head-on by the throat arm (`racket_col_throat_0287`–`0307`) 17–45 mm out, at 14–40° to its surface.
  - The only solid within 1 mm alongside any line is the 1–7 mm just before that hit. It is the approach to the obstacle, not a guide.
  - Nothing runs alongside the lines between the mouth (3 mm) and the arm.
  - Out of plane, the arm is full depth (±10.3 mm), so its top and bottom faces are 10 mm from the string plane.
  - The nearest TF7000 surfaces (the throat lips and pads) are 82 mm or more from the entry and 10–13 mm below the plane.
  - A surface reached by the tip can only push it along the arm, which is away from the hole.
- **Longer grasp (30–100 mm behind the tip).** Until the channel guides the tip, the string beyond the fingers is a straight cantilever of length lead + 6 mm.
  - 38.7 mm of insertion needs a lead of at least 44.7 mm, because the fingers hit the frame wall when the grip point is less than 6 mm out. That means a straight span of at least 50.7 mm.
  - The longest unobstructed straight line is 40 mm at −10°. At −12° it is 45 mm, but the aim band there is only 0.05 mm, so it can't be used.
  - The Panda's far finger hits the arm once the grip point is more than 26 mm out on those lines.
  - Continuous insertion therefore stays at 14 mm or less (lead 20 mm) at every lead, guided or not.
- **Recommendation.** The passive one-way retainer at M05-throat, which needs new hardware and your approval.

## M06: Clamp A in G1–G5 and gravity-assisted M05 insertion (2026-11-25, code, recordings and analysis only)
**Clamp A, as implemented.** Checked in `m06_test.py` and in the recordings `six_recording_m06long.npz` and `_m06g5.npz` (t = 1024.6 to 1180.9 s).
- **It never moves in G1–G5b.** Rail 0.0929, cross −0.0261, lift 0 and swivel 0 stay constant. It sits on M06, 67.5 mm inside M06-head, where N4 put it. Only the jaws open and close (0 ↔ 1.7 mm).
- **Jaw timeline:**
  - G1: opens after the Panda takes the end.
  - G2: open.
  - G3: closes on M06 for the release.
  - G4a: opens for the draw, then closes.
  - G4b: stays closed during the slide-back releases.
  - G4c/G4d: opens for the long draw, then closes.
  - G5a and G5b: closed on M06 the whole time, the anchor for the G5b releases.
  - G6 is the first step that moves it, after the insertion.
- **It doesn't restrict the Panda.** During G5 it is more than 100 mm from the robot (`single_stroke_check`).
- **Difference from the intended workflow.** It never retracts. Instead it re-closes on M06, the previous hole, at every Panda release, as the anchor for regrasps (G3, G4b, G5b). The same pattern was used in the validated N3 ("clamp A holds M07 at every regrasp").
  - Threading an end through a hole always needs a regrasp, since the fingers can't follow the end through. A literal "never release until clamp A closes on the new hole" is therefore impossible.
  - The correction: keep clamp A as the anchor on the previous hole during the threading regrasps, and require a single continuous push for the last insertion into the next hole. That last insertion is what M05 can't provide.

**Gravity-assisted insertion: not feasible.**
- **Model parameters:**
  - Effective weight: 1.985 g/m. Each piece carries about 200× the real mass, with gravcomp 0.9975.
  - Bending stiffness: EI = 4.79e-4 N m², from 0.1917 N m/rad × 2.5 mm. Using the 5.0 mm piece spacing it would be 9.59e-4.
  - The M05-throat axis is horizontal, (0, −1, 0).
- **Passive sag of a free cantilever (lower EI, which gives the most sag):**

  | free length (mm) | tip sag (mm) | tip slope | tightest bend radius (m) |
  |---|---|---|---|
  | 30 | 0.004 | 0.01° | 55 |
  | 50 | 0.03 | 0.05° | 20 |
  | 70 | 0.12 | 0.13° | 10 |
  | 100 | 0.51 | 0.39° | 4.9 |

- **What is needed.**
  - To pass over the full-depth throat arm (±10.3 mm), the string must be at least 10.9 mm above the plane where it crosses the arm, 17–40 mm out (`straight_span_check`, `guide_surface_check`). It must still enter within about 10° of the axis.
  - A free tip aimed 10° up rises only 4.06 mm at 23 mm out and 7.06 mm at 40 mm. Gravity adds 0.0005 mm and 0.004 mm respectively.
  - That would take a bend radius of about 38 mm or less near the tip. Gravity's moment is zero at a free tip and grows with the square of the distance from it, so gravity gives radii of metres.
- **Hanging the tip from above** would need a 90° turn into the horizontal channel, while the channel accepts at most 12.2°.
- **Conclusion.** The string stays straight to within about 0.5 mm, so this is the already-rejected straight-cantilever case:
  - the longest clear straight line is 40 mm, against the 50.7 mm a 38.7 mm insertion needs;
  - the fingers hit the arm with the grip more than 26 mm out;
  - the deepest continuous insertion is still about 14 mm.

## M06: Clamp A repositioned closer to M05-throat (2026-11-25, planner only, existing hardware)
Script: `diagnostics/m06_feasibility/clamp_inside_plan.py`. Output: `clamp_inside_plan.json`, `console_clamp_inside.txt`. Start: `m06/after_G5a`.

**Not feasible with the existing clamp.** Clamp A was placed inside the bed with its jaw centre 3–11 mm inside M05-throat's inner end, on M05's line. Swivel on the line and ±8°; jaws open and closed; real geometry of the tower, head and jaws.
- The clamp head overlaps the frame's bottom ring pieces (`racket_col_ring_0010/0011_bottom`) at jaw centres of 6 mm or less: −0.3 to −4.0 mm. At 7 mm it clears by 0.0 / +0.6 / −0.4 mm (swivel 0 / +8 / −8°). Clearance is 3.5 mm at the validated 11 mm spot.
- Clamp B is more than 100 mm away; the Panda at the stroke-end pose is 16 mm or more away.
- At 7 mm the tip must be 12.7 + 7 − 3 = 16.7 mm in just to reach the jaws, and 22.7 mm to fill them. It needs 31.7 mm with the validated "9 mm or more beyond the jaws" for the next regrasp.
- The longest continuous push is about 14 mm, which is 1.3 mm past the inner end.
- **Margins.** The 14 mm limit comes from real robot–solid contact: the fingers against the frame wall below a 6 mm pad, and the far finger against the throat arm above 26 mm. Planner margins are not the limit; the string gaps there are 7.4 mm (residual loop) and 19.6 mm (other string), against the 3.5 mm and 10 mm required. Relaxing margins locally therefore gains nothing, and no exception is proposed.
- **Next:** the passive-retainer branch (experimental model, below).

## EXPERIMENTAL (hardware-assisted, not baseline): passive one-way retainer at M05-throat (2026-11-25), NOT validated
Sandbox: `experimental/retainer_m05/` (`retainer_model.py`, `retainer_run.py`, `replay_probe.py`, `plan_check.json`).
- The baseline is untouched: the scene builder is patched only inside the sandbox process.
- Validated checkpoints are only read, and mapped into the larger experimental state.
- Saves go only to `checkpoints/exp_retainer/`, which is still empty because no step passed.
- Logs: `results/six_log_ret_try1.json`, `six_log_ret2.json`. Recordings: `six_recording_ret_try1.npz`, `six_recording_ret2.npz`. Consoles: `run_console_ret*_G5b_R1*.txt`.

**Design**, about 5 × 5 × 7.5 mm, on the frame face at the mouth, aligned with the 8° entry line:
- an anvil under the string and two side cheeks;
- a hinged pawl with a rounded edge (0.4 mm radius) resting on the string 2.5 mm out of the entry;
- the pivot 1.5 mm further out and 4.5 mm up, at 71.6°, which self-locks for friction above 0.33 (the pawl's is 0.8);
- an over-centre stop at 86°, a spring preload of about 0.1 N, and a release motor.

**Planner check (passed):**
- the base fits the frame face 0.47 mm deep, treated as the mount;
- 0.67 mm from the string, with no load at the start;
- the Panda is at least 1.5 mm from the retainer with the pad 9 mm or more out, fingers closed or open, so the stroke end becomes 9 mm instead of 7;
- clamp A at its M05 spot is 21 mm away.

**Physics.** Both tries start at `m06/after_G5a` and run the unchanged G5b guards. In both, stroke 1 reached 3.0 mm at 0.31 N with no slip.
- **Try 1** (retainer contacts as soft as the racket's, solref 0.02):
  - In the release probe the grip eased to about 0.4 N and the pawl closed only 0.07 rad at 0.8 N.
  - The string slid under it and out (3.3 mm → −6.7 mm), whipped and hit the fingers: robot on loose string 13.4 N (limit 1 N), drag 2.9 mm. The run stopped.
  - Cause: the contact was too soft to wedge.
- **Try 2** (string-like contact, solref 0.002):
  - The pawl locked, with a 20.6 N normal force.
  - About 0.3 s later it was forced open (−0.31 rad) and the end crept 3.83 mm out, to 0.8 mm outside the mouth.
  - The probe guard refused the release and the Panda kept holding; no safety limit was reached.
  - Likely cause: the tip is only 3 mm in, so the 5 mm end piece pivots about its joint under the pawl and levers it open. The first stroke cannot go deeper, because the retainer itself moves the stroke end out to a 9 mm pad.
- **Status:** not validated. The M05 handoff is not achieved. No video or replay step was made, because nothing succeeded.

## Side B: clamp-role exchange (run `_sideb`, 2026-11-25): VALIDATED; end B recovery BLOCKED (planner)
Runner: `six_mains/side_b_run.py`. Planner scripts: `diagnostics/side_b/`. Checkpoints: `checkpoints/side_b/after_X1..X3.pkl`. Log: `results/six_log_sideb.json`; failed tries in `_sideb_try1` / `_try2`.
- **Start:** validated `m06/after_G3`, which is baseline, not experimental.
  - The Panda is free.
  - Clamp A is closed on M06 at 27.7 N; clamp B is closed on M08, the division, at 28.0 N.
  - End A is 47.6 mm out of M06-throat; M07 is partially seated.
- **Planner (`clamp_swap_plan.py h80`).** Clamp A goes to M08, 80 mm inside M08-head (rail 0.0836).
  - The open jaws clear the string by at least 0.26 mm; clamp B by at least 4.7 mm (14 mm at the spot); the racket by more than 50 mm.
  - Clamp B's lowering clears the string by 1.3 mm and the racket by 25 mm.
  - Near M08-throat the M08 string lies 3–5 mm off the axis and 1.7–3.3 mm low, and the open jaws hit it. That spot was rejected.
- **X1, clamp A leaves M06 and closes on M08:**
  - After 1 s open on M06, side A had moved no more than 0.05 mm.
  - Lowering the clamp let the slack M06 main sag. It had rested on clamp A, 5.4 mm below the jaw centre.
  - Peak slide at M06-throat 2.26 mm, settling to a net 0.77 mm: end A went from 47.64 to 46.87 mm out. M06-head peaked at 0.15 mm.
  - Residual loop 0.06 mm or less; division 0.044 mm; string in clamp B 0.01 mm.
  - The open clamp touched the string, a minor contact. Clamp A now squeezes M08 at 27.7 N.
- **X2, clamp B opens and lowers 22 mm.** The division held by clamp A alone moved 0.36 mm net (0.38 mm maximum, limit 1 mm). Nothing moved in clamp A's jaws or on side A.
- **X3, 5 s watch:** division, clamp A jaws and M06 all moved 0.00 mm; residual loop 0.06 mm or less.
- **Totals:** no robot contact, no overlap warnings. Simulated 19.0 s; wall time 401 s.
- **Monitors added for this run.** None changes a baseline limit:
  - string at M06-head 1 mm or less, string at M06-throat 5 mm or less, end A 10 mm or less;
  - the division is checked in the jaws of whichever clamp holds it.
  - Try 1 stopped on an end-A limit of 2 mm. Try 2 stopped on a 1 mm limit at M06-throat while the string sagged off the lowering clamp. Both times the run stopped safely and saved nothing.
- **End B (`side_b_state.py`, `end_b_reach.py`):**
  - It lies on the floor at (0.528, −0.909, 0.001) m, 1.31 m horizontally from the Panda base and 0.49 m below it. About 210 mm of string is on the floor.
  - The side-B string is 1664.5 mm from M08-head to end B. It hangs from M08-head under the tray front to the floor.
  - The Panda can grasp it only from 25 to about 800 mm below M08-head, with gaps at 375–450, 600–625 and 725–775 mm. End B is about 860 mm beyond the last reachable point.
  - No validated primitive recovers it: hand-over-hand drawing needs somewhere to keep the drawn string while the single hand regrasps.
- **Side-B mains threaded:** 0. String is not the limit: 1.66 m covers M09–M11 at about 0.40 m each.

## EXPERIMENTAL (not baseline): both ends prepared at the division, end B parked unclamped in M09-head (runs `_parkB`, `_parkB_L`, 2026-11-25): end B STAYS IN; step L STOPPED (grip slip)
This is an experimental branch only. No baseline code, physics, limits, hardware or checkpoints changed.
- **Code and outputs:**
  - Runner: `experimental/park_end_b/park_run.py`. `ParkRun(StepLRun)` adds a new step K1P and reuses K1C, L2–L8 and LC unchanged.
  - Planner scripts: `park_plan.py`, `recover_plan.py`, `l2_loop_probe.py` (kinematic replay).
  - Checkpoints: `checkpoints/exp_park_b/after_K1P.pkl` and `after_K1C.pkl`.
  - Logs: `results/six_log_parkB.json` (K1P, K1C) and `six_log_parkB_L.json` (failed L2).
  - Consoles: `experimental/park_end_b/console_*.txt`.
- **Why the branch starts at `step_L/after_K1A`, not `after_LC`:**
  - At `after_LC`, end B is already on the floor, 798 mm below M09-head along the side-B string (1.31 m from the Panda base), as it is from K1C on. The planner found no validated way to reach it.
  - `after_K1A` is the last validated state with end B at M09:
    - tip 53.6 mm past M09-head's entry, i.e. 40.2 mm past the inner end of the 13.4 mm channel;
    - clamp B closed on it at 28.7 N;
    - the Panda gripping its string 23.5 mm outside the head.
  - At this point end A is already where the target setup wants it: clamp A holds end A at M07 (13.65 mm beyond the jaws).
  - The division (step L, which draws about 965 mm from side B through M08, then LC) comes after K1A. So step L is the first side-A operation that end B must survive.
- **Planner (`park_plan.py`).** Clamp B's K1C path with end B left parked (open, lower 22 mm, across to M08, along the rail to 30 mm inside M08-head):
  - at least 1.49 mm from the string with the jaws just opened around it, and at least 9.5 mm once lowered;
  - at least 6 mm from the racket and 50 mm from clamp A.
- **K1P, physics:** clamp B opens and lowers, then the Panda lets go in place with the validated wide release and 50 mm lift. There is no draw-out, and end B is watched for 3 s.
  - End B depth 53.6 → 55.5 mm when clamp B opened (it straightened). Final 54.85 mm after release, lift and watch.
  - Withdrawal −1.2 mm (it went further in). It moved 0.18 mm during the 3 s watch.
  - Robot touches on the string: none.
  - Open clamp B touched end B at 0.056 N, a minor contact (limit 2 N).
  - Peak string–frame overlap 0.532 mm at the M09-head channel top as clamp B opened (limit 0.625 mm).
  - End A did not move in clamp A (0.00 mm). Wall time 113 s.
- **K1C, physics, unchanged code:** clamp B moved under M08, 30 mm inside the head, ending 18.7 mm from the string. End B 54.86 mm, unchanged.
- **Recovery (`recover_plan.py` at `after_K1C`, planner):** the validated K1A grasp search reaches end B's string 23.5 mm outside M09-head (80 mm from end B), 18.4 mm from other string. This is the same grasp K1A validated, so end B is recoverable without manual help.
- **L2, physics, unchanged step L code: STOPPED** at t = 267.6 s on the baseline grip-slip stop. The string slipped 1.48 mm in the fingers (limit 1 mm) after 110 of 150 mm of the first pull.
  - Compared with the validated L2 (end B free, same grasp, same 30 N grip):
    - pull force per increment −0.57 to +0.58 N, reversing sign, against a smooth 0.09 to 0.36 N;
    - 3 ms spikes over 4 N (maximum 5.17 N), against 0 (maximum 2.23 N);
    - slip 1.48 mm against 0.19 mm.
  - End B was unaffected: 54.84–54.91 mm throughout L2.
  - **Cause, from the kinematic replay (`l2_loop_probe.py`):**
    - With end B anchored, side B (2.6 m) becomes a U loop hung between M08-head and M09-head, under the tray, about 400 mm wide.
    - By 257.5 s it was fully off the floor, and each pull hauls the whole U up: its bottom rose from 2 to 51 mm.
    - The loop swings at 13–30 mm/s, 2–3 times the pull speed. That oscillation is fed back through M08 into the grip.
    - With end B free (baseline), the drawn string simply slides off the floor and there is no hanging U.
  - The loop was calm at the start of L2 (kinetic energy 4e-7 J, against 5e-5 J in the baseline), so a longer pre-settle would not address the cause. No retry was made.
- **Result:**
  - Parking end B unclamped in M09-head is stable: it stays inserted, does not spring back, and stays recoverable.
  - However, the parked loop makes step L unsafe under the unchanged limits.
  - After LC, clamp B isolates side B from side-A work, so the later M07/M06 operations would no longer load it. They were not tested because the branch stopped in step L.
  - **Not a replacement** for the current preparation as it stands. No video was made.

## Side B mains after the clamp-role exchange (runs `_sbm`, `_sbm_m09`, `_sbm_m10*`, 2026-11-25/26)

This section keeps four kinds of result apart:
- **Previously validated baseline:** `side_b/after_X3`. The clamp-role exchange left clamp A holding the division on M08 (80 mm inside the head) and clamp B free. M07 is partially seated, M06 is threaded and the M05 handoff is unfinished. None of this was rerun or changed.
- **Manual end-B initialization (experimental starting condition, user-approved):** I1.
- **Newly validated autonomous side-B operations:** S9A–S9E (M09) and the M10 preparation steps of branch 1 (T10A, T10R, T10B).
- **Mains status:** M09 is threaded but untensioned. Its head loop is not taken up yet: 1255 mm after M09, 1095 mm after the M10 preparation. M10 and M11 are not threaded.

Code, checkpoints and records:
- Runner: `experimental/side_b_manual/side_b_mains.py`. Planner scripts sit beside it.
- Checkpoints: `checkpoints/side_b_manual/`. The baseline checkpoints were only read.
- Logs: `results/six_log_sbm*.json`; failed tries are kept as `*_try<n>` and `*_branch1`.
- Video: `research_videos/side_b_manual/side_b_mains.mp4`.
- Replay: `replay_viewer.py`, groups SideB-*.

All physics, the timestep, Setting A, the hardware and every limit are unchanged. Throughout, the division moved ≤ 1 mm (monitored in clamp A's jaws, and in clamp B's after T10B), side A did not move, and the robot never touched a solid.

### I1 — MANUAL end-B initialization (experimental, not a Panda action)
Checkpoint: `after_I1.pkl`, also saved as `manual_end_B_initialization.pkl`.
- **What was initialized:** only end B's first 5 pieces, `string_0`…`string_4`. A virtual hand pulled them: an external force (`xfrc_applied`) through a PD controller, capped at 0.3 N per piece (1.5 N in total), never above 0.3 N.
- **Path:** planner-checked in `init_plan.py`.
  - End B was lifted straight up from the floor, at (527, −909, 1) mm, to the string plane.
  - It was carried level to 120 mm in front of M09-head, at least 50 mm from every solid and from the Panda.
  - It then ran along M09-head's axis, 3.9 mm from `post_head_L`, and in through the head in the correct direction (head to throat).
  - The drag took 43.4 s of simulated time. End B lagged the virtual hand by at most 8.9 mm (stop limit 30 mm).
- **Everything else moved only through the string's own physics:** the other 677 pieces, including all of side B (1665 mm) and side A. No teleporting; contacts stayed on; length, pieces, material and connectivity are unchanged.
- **Peak overlap:** 0.388 mm, on side A near M06-throat as the side-B string moved (limit 0.625 mm).
- **Insertion and release:** end B reached 47.3 mm past M09-head's entry; the target was 53.6 mm, but the 0.3 N cap limited the push. The force was then ramped to zero over 0.5 s.
- **Settling:** end B settled at 45.6 mm, which is 32 mm past the channel's inner end.
- **Watch:** in a 3 s watch, end B moved 0.01 mm. No springback.
- **Hanging loop:** the remaining side-B string now hangs as a loop of 1630 mm between M08-head and M09-head. When the 30 s settling window closed it was still swinging slowly, at up to 15 mm/s.
- **Simulated / wall time:** 76.4 s / 23 min.

### M09 — autonomous Panda and clamps: VALIDATED (threaded, not tensioned)
Checkpoint: `after_S9E.pkl`. Simulated 156 s; wall time 51 min.

| Step | What happened | Result |
|---|---|---|
| S9A | Grasp outside M09-head, 31 mm out. Search = K1A's, plus a new rule: hand ≥ 6 mm from all solids, at the grasp and with the string on the axis. Then string lifted 12.5 mm onto the hole axis. | Slip 0.001 mm; 35–42 N grip. |
| S9B | Clamp B moved to M09, 11 mm inside the head (planner: ≥ 38 mm from the robot), centred and closed (28.3 N). The Panda lowered the string 3.5 mm to just above the head post, opened in place and lifted. | Arm ≤ 0.12 rad/s; jaw force ≤ 24 N; overlap 0.148 mm. |
| S9C | Regrasp in the bed beyond clamp B; clamp B opened (A12/B4). | — |
| S9D | Pull across M09 at 5 mm/s (A13/B13): ~290 mm drawn from the head loop through M09-head. Six 50 mm chunks, no regrasp. | Slip 0.0 mm; max pull 0.88 N. |
| S9E | Push out of M09-throat (A14): 4 pushes, aim error 0.02 mm. Clamp B closed on M09 before the Panda let go. End B ~65 mm out. | Slip 0.0 mm per push; overlap 0.363 mm; open-clamp contact 0.107 N (minor). |

- **Robot contacts:** 0.
- **Grasps:** 5 (33 → 38 across the run).
- **Failed tries, all stopped safely with nothing saved:**
  - **J1:** clamp B was brought up onto the parked end before any grasp. The free tip curls 2–4 mm up and up to 5 mm toward M08, and the open jaws pressed it with 2.08 N (limit 2 N).
  - **S9B try 1:** the hand touched `post_head_L` during the lift. The grasp had been 22 mm out, which left only 2 mm of hand clearance.
  - **S9B tries 2–5:** each stopped on the string–post or string–jaw overlap limit of 0.625 mm. Root cause found in my own step code: `use()` reset the commanded hand orientation, so the 17°-tilted gripping hand snapped round. Arm joints reached 10.4 rad/s and the clamp jaw saw a 282 N spike. Fixed: every holding step now keeps the hand's actual orientation.

### M10 — NOT completed (planner blocker)
String budget at `after_T10B_branch1`:
- end B is 235 mm past M09-throat;
- the head loop (M08–M09) is 1095 mm;
- M10 and M11 would need about 840 mm, so string length is not what stops it.

**Clamp limitation, and the workaround:** the clamps share one rail and cannot pass each other. Their carriages would overlap by 8.5 mm, so clamp B cannot reach M10-throat (`m10_clamp_plan.py`). The fix reverses the validated role exchange: clamp B takes the division back at its validated spot (M08, 30 mm in, as LC), and clamp A becomes side B's tip holder.

**Branch 1 (validated steps; checkpoints `*_branch1`):**
- **T10A:** 8 strokes of 20 mm along M09-throat's axis.
  - Each stroke had its own grip: clamp B closed on M09, the hand slid back open, and closed again.
  - Slip per stroke ≤ 0.002 mm; the tail grew from 75 to 226 mm out of M09-throat.
  - Simulated 66.7 s.
- **T10R:** grasp at a 75 mm lead with a 45° hand roll, planned to stay clear of the racket handle. 30 N grip.
- **T10B:** reverse clamp swap.
  - Clamp B closed on M08, 30 mm in, while clamp A still held the division.
  - Clamp A then opened and moved to M10-throat, 11 mm in, and waits open.
  - Division held; open-clamp contact 0.454 N (minor).
- **T10C:** refused by the planner before any motion. With a 75 mm lead, the carry pose (lead + 6 mm outside M10-throat) lies inside the racket handle.
  - Tilted entries (`m10_tilt_plan.py`) are blocked by the frame at ≤ 10°.
  - Only 12° clears it, but M10-throat's channel is 12.3 mm long, and at 12° the band falls below the validated aim rule (≥ 0.5 mm, about ≤ 10°).

**Why a shorter lead doesn't work:**
- String leaving M09-throat points along M09's axis, over the racket throat and handle, and a released tail springs back there.
- Top-down or rolled grasps 32–48 mm behind the tip were refused by the planner (finger against the frame or handle; T10A tries 7–8, T10R tries 1–2).
- **T10P (branch 2):** hold the tip 32 mm behind it from `after_S9E` and pull while regripping in place.
  - Straight out: the tip ran into `racket_col_throat_0229` about 120 mm out (0.636 mm overlap, 1.08 mm slip).
  - Rising at 35° (the b8 angle): 0.693 mm on M09-throat's top edge at a release.
  - Rising at 15°: 1.02 mm slip, because the released tail springs up to 10 mm back toward the axis between regrips.
- **Earlier T10A tries:**
  - b8's release after a 60 mm pull: 0.839 mm at the M09-throat ring.
  - One continuous grip: 3.9 mm slip at 20 mm/s and 4.8 mm at 5 mm/s. The creep is about 4% of the length pulled while hauling the 1.25 m head loop, and does not depend on speed.

**Decision needed (any one would unblock M10):**
- an approved entry above about 10° into M10-throat for this one insertion;
- a different M09-throat → M10-throat handoff, for example threading M10 from the head side, which needs clamp-rail and string-routing review;
- a second holding point near M09-throat so the tail never springs back between regrips (new hardware).

**Reserve transfer and residual slack:** not done. The head loop's slack was not moved into an M09–M10 link because end B never reached M10.

**Side-B mains:**
- M09 threaded autonomously (untensioned; head loop 1255 mm, 1095 mm after the M10 preparation).
- M10: 0. M11: 0.

## M10 insertion on a tilted entry line, no new hardware (runs `_m10t*`, 2026-11-26): INSERTION + CLAMP-A HANDOFF VALIDATED (experimental branch); pull across M10 BLOCKED (loop wrapped round the left throat arm)

Starting point: the validated `side_b_manual/after_T10B_branch1`. It was copied, never modified, to `checkpoints/side_b_m10/from_T10B_branch1/after_T10B.pkl`.
- Runner: `experimental/side_b_m10/m10_tilt_run.py`.
- Planner scripts:
  - `experimental/side_b_manual/m10_entry_plan.py`, output `m10_entry_plan_focus.json`;
  - `experimental/side_b_m10/carry_plan*.py`, `escape_probe.py`, `jaw_check.py`, `loop_lip_probe.py`, `arm_wrap_probe.py`.
- Outputs: only `checkpoints/side_b_m10/` and `results/six_log_m10t*.json`.

Nothing changed: physics, timestep, Setting A, hardware, racket, and every force / slip / overlap / contact limit. Throughout, the division in clamp B moved ≤ 0.01 mm, side A did not move, and the robot never touched a solid.

### 1. Geometry (planner only)
**M10-throat channel** (physics collision model, ray casts):
- 4.0 × 4.0 mm cross-section, 12.26 mm long.
- A 1.25 mm string passes straight at up to **12.64° per channel axis**.
- The validated aim rule (band ≥ 0.5 mm) allows **10.4° per axis**.

**12° downward entry: infeasible.**
- Band 0.14 mm in total.
- A straight string on the 12° line through the channel's mid-depth centre cuts the channel top (−0.017 mm).
- Its tip would end 7.45 mm below clamp A's jaw centre, outside the 12 mm-tall jaws (±6 mm), and 0.87 mm from clamp A's head.

**String clearance for a straight 75 mm cantilever** from the fingers to the tip, swept along the whole insertion:

| Entry line | Racket clearance | Clamp A clearance |
|---|---|---|
| on axis (0°) | −0.30 mm (throat arm `racket_col_throat_0258/0260`, the original T10C blocker) | — |
| ≤ 7° down | −0.25 mm | — |
| 7.5° down | 0.03 mm | — |
| **8° down** | **0.45 mm** | 1.42 mm |
| **9° down** | **0.32 mm** | — |
| 10° down | 0.21 mm | — |

Sideways tilts beyond ±2.5° put the tip into clamp A's open jaws.

**Panda.**
- Reach, the push and the wide release are possible even on the axis.
- The earlier `m10_tilt_plan` refusal came from its pre-pose, 50 mm back along the line.
- But every joint-space carry from the T10B pose pulled the 160 mm tail taut: the hand went 156–192 mm from M09-throat.
  - T10M try 2, `goto` via 120 mm up: stopped by the 0.625 mm string-support limit on `tf7000_lip_throat_L`.
- Planner-accepted Cartesian carry (`carry_plan3.py`):
  1. Back out 25 mm along the hand's approach axis (escape probe: the only free direction).
  2. Move over to 50 mm above the start pose.
  3. Turn 172° there.
  4. Lower onto the line.
- Along that carry: held string ≥ 4.7 mm from solids, hand ≤ 154.7 mm from M09-throat.
- **Chosen line:** 9° down, 2.5° sideways (toward the centre), hand roll 15°.
  - Vertical band 0.81 mm ≥ 0.5 mm (validated aim rule).
  - String ≥ 0.32 mm from the racket and 0.70 mm from clamp A.

### 2. Physics (guarded, isolated branch)

| Step | What | Result |
|---|---|---|
| T10M | Cartesian carry (above) | **ok**, 29.5 s, robot contacts 0, overlap 0.383 mm. End B 8.2 mm above the line: the held 75 mm curls about 6.5°. Checkpoint `after_T10M`. |
| T10Q | Aim by turning the hand about the grip (2 pivots, 6.3° in total). A straight shift down had been refused: finger on the frame (T10M try 3). | **ok**: tip 0.29 mm off the line (b9 tolerance 0.3 mm), tip direction 1.45° off, 4.4 mm before the entry. `after_T10Q`. |
| T10N | Guarded single push, 2 mm increments at 2 then 4 mm/s; stops on force, slip, overlap and feed ratio | **ok**: tip 42.4 mm past the entry, **16.2 mm past clamp A's jaws** (target 15). Tip advance = hand travel (no jamming or buckling). Push force ≤ 0.53 N, slip 0.0 mm, overlap 0.148 mm. `after_T10N`. |
| (planner) | `jaw_check.py` | String 2.8–4.4 mm below the jaw centre and 0.4–0.7 mm sideways across the jaw length. Underside ≥ 1.0 mm above the jaw bottom. |
| T10E | b11: clamp A closes BEFORE the fingers open, wide release, lift, watch | **ok**: clamp A squeezes 28.7 N. End B moved 0.01 mm while released (no springback). Overlap 0.293 mm. Three light finger touches of the string during the opening (validated release class; ≤ 1 N, no drag). `after_T10E`. |

**Result: M10 insertion and clamp-A handoff VALIDATED on the experimental branch.** End B is through M10-throat, 30.4 mm inside the racket, held by clamp A. Clamp B still holds the division on M08. **M10 is NOT threaded yet:** the pull across the bed and the exit at M10-head are still missing.

### 3. Pull across M10 and the reserve transfer: BLOCKED
- **T10F** (B12 regrasp beyond clamp A): ok both times (`after_T10F_noLift`, `after_T10F_wrapped`).
- **T10G** (B13 pull across, 5 mm/s), twice, without and after T10L.
  - Two 50 mm chunks went fine (slip ≤ 0.002 mm).
  - The shrinking M09–M10 throat loop (251–279 mm) was then dragged into the corner of the TF7000 throat support lip: overlap **0.639 / 0.626 mm (above the 0.625 mm limit)**, pull force rising to 2.5 / 3.4 N.
  - Both tries then stopped on a missed regrip. Nothing was saved.
- **T10L** (lift the loop 45 mm): ok, `after_T10L`. Clearance to the supports grew from 12.5–20 mm to 20.5–27 mm, but the cause remained.
- **Cause** (`arm_wrap_probe.py`): the loop is **wrapped round the racket's left throat arm**. It crosses outward over the arm (z ≈ 1059 mm) and back under it (z ≈ 1010–1030 mm). Tightening it pulls the string round the arm's underside onto the support lip.
  - At `after_T10B` the tail does not cross the arm at all; at `after_T10M` it crosses over at y 269 and under at y 239.
  - **The T10M carry created the wrap**: the hand started under the handle and backed out and up on the +x side.
- **T10U** (unwrap: carry the outside part back over the arm), 7 tries, nothing saved:
  - opening wide → 1.14 N on the loose string (> 1 N), safe stop;
  - normal opening → the springy loop came back out;
  - grasps next to the crossing → refused by the planner or missed;
  - try 7: grasped 15–20 mm out and carried over the arm. **The string pressed the frame by 0.705 mm (limit 0.625)** during the carry, and a new under-crossing appeared (y 251).
- **Monitor gap found:** the T10G pull and the T10U line moves recorded string–frame overlaps above 0.625 mm without stopping at once; they stopped later on another check. A real limit-exceedance stop (string–frame overlap > 0.625 mm, every sample) must be added to these moves before any rerun.

### 4. String budget and runtime
**At `after_T10E`:**
- head link M08–M09: 1030 mm;
- M09–M10 throat loop: 251 mm;
- end B: 35 mm past M10-throat.

**String budget.** M10 across plus the exit, the M10–M11 head link and M11 need about 750 mm; about 1.25 m is available. String length is not a limit.

**Wall time measured per step:**

| Step | Wall time |
|---|---|
| carry | 10.5 min |
| aim | 1.7 min |
| push | 7.4 min |
| handoff | 2.6 min |
| regrasp | 1.8 min |
| pull across | about 10 min |

Estimated remaining for M10 (pull across, exit, take-up): about 35–45 min per attempt. M11 would take about 2 h.

### 5. Best next step without hardware
Redo the carry from `after_T10M`'s parent, `after_T10B` (all later steps are reusable unchanged: T10Q aim, T10N push, T10E handoff), so the tail never passes under the left arm:
- **(a)** Before rising, first move the hand toward the racket under the throat (−y is free for 38 mm: `escape_probe.py`), so the tail stays inside the throat opening. Then rise and turn. The planner needs a tail-topology rule: no crossing under either throat arm.
- **(b)** If that is not reachable, a carry that passes the hand round the right (−x) side, so the tail drapes over the arm rather than under it.

Both are planner-only checks first. Neither needs hardware or a change to any limit. Do not start M11 before M10 is threaded and its reserve is taken up.

## M10 carry fix: stop the string wrapping round the throat arm (2026-11-26, planner + monitor fix; no new physics run)

Starting point checked: `checkpoints/side_b_m10/from_T10B_branch1/after_T10B.pkl`. It is a byte copy of the validated `side_b_manual/after_T10B_branch1.pkl`:
- the Panda holds end B 75 mm behind its tip;
- the pad is 26 mm below the string plane, under the handle (5.7, 325, 1019 mm);
- the tail does not cross either throat arm (`arm_wrap_probe.py`);
- clamp B holds the division on M08; clamp A is open at M10-throat.

`after_T10E.pkl` (insertion and handoff, loop wrapped) is kept as evidence and was not used.

### 1. Safety monitor fixed and verified (before any new physics)
**Fix:** `M10Tilt._watched` (`experimental/side_b_m10/m10_tilt_run.py`) now checks after EVERY physics step:
- string–frame overlap (`S.max_pen`) > 0.625 mm → immediate `Failure`;
- string–machine overlap (`S.max_pen_machine`) > 0.625 mm → immediate `Failure`.

Before, the 0.625 mm limit was enforced only inside the push loops and after a step (`six_run.check_step_overlap`). Steps that failed first on something else (missed regrips in T10G, a planner refusal in T10U) never raised it. No limit changed.

**Verification on a recorded failure** (`monitor_verify.py`, scratch save directory): T10G try 2 replayed deterministically from its start state, `after_T10F_wrapped`.
- **Before:** overlap 0.626 mm logged at t = 1574.525 s; the run continued to a missed regrip.
- **Now:** "physics-step stop: string-frame overlap 0.631 mm > 0.625 mm at t = 1574.5205 s". It stops at the first physics step past the limit.

### 2. Topology rule and carry search (`experimental/side_b_m10/carry_plan4.py`, planner only)
**New rule.** The tail's taut limit is the straight segment from the M09-throat entry to the fingers. A slack tail can wrap an arm only if this segment passes through it. At every sample it must stay ≥ 2 mm from every racket geom (both throat arms, the handle, the bridge) and every TF7000 part. Plus:
- full Panda vs solids (closed fingers);
- IK continuity;
- pad ≤ 158 mm from M09-throat (tail about 160 mm);
- the held string clear of all solids. From round 3 on, that string is the REAL curled one (up to 4.5 mm off straight), carried rigidly with the hand.

**Sanity check:** the old T10M route fails the rule at its 4th sample (tail 0.8 mm from `racket_col_throat_0246`).

**Search:** about 216 route candidates in 6 rounds (`carry_plan4*.json`), all from `after_T10B`, all ending on the validated 9° down / 2.5° sideways / roll 15° entry pose.

| Route family | Result |
|---|---|
| slide toward the racket under the throat (15–38 mm, the free −y room), then turn (slerp 0–100 %) and rise | the slide passes (tail ≥ 7.5 mm from both arms); every turn or rise puts a **finger or the hand onto the frame**, or the hand onto `tf7000_post_throat_L` |
| same, hand shifted 6 mm toward the opening's centre (−x) | fails during the slide (finger on the frame) |
| slide, then **flip** the hand 120–180° about its own approach axis (string reverses), then rise | best: held string within **2.9 mm** of the throat bridge; with a 2 mm margin it runs into the bridge (0.5 to −0.2 mm). A 75 mm held string turning under the throat sweeps a circle about 150 mm across, which does not fit between the arms and the bridge. |
| slide, **pitch** the held string down 45–75°, turn 180° about vertical | the hand body hits the frame in the first degrees of the pitch |
| go 20–40 mm **deeper**, then slide 50–80 mm to the wide part of the opening (41–55 mm), turn, rise | the hand body hits the frame after about 18 mm of lowering |

**Result: no carry from `after_T10B` satisfies the topology rule. No physics was run.**

**Why** (geometry, from the failures above):
- T10R's grasp (75 mm lead, 45° roll from the +x side) has the fingers reaching under the handle's edge, with the hand body above and outside it.
- The tail lies in the throat opening, below the racket (z 1032–1040 mm at y 206–256 mm).
- An unlinked route needs the pad to rise inside the opening, between the arms.
- But the hand is hooked round the handle and left arm:
  - rising, turning or rolling sweeps a finger or the hand through the arm;
  - lowering drops the hand body onto the handle;
  - moving out (+x / back along the approach) drags the tail under the left arm, which is the T10M wrap.

### 3. What would fix it (not run; needs a decision because it re-opens validated M10 preparation)
The fix lies upstream of T10B, in where the M09-throat tail lies when it is grasped.
- **(a)** From `after_S9E`, redo T10A so its strokes end with the tail lying ABOVE the handle, not under it. Possible strokes: flat strokes plus a small rise of 5–10° (flat is validated; 15° slipped 1.02 mm, 35° overloaded the M09-throat edge), or a short lift of the free tail over the handle's throat end. T10R would then grasp from above inside the throat opening, and the carry rises without crossing an arm.
- **(b)** Keep T10A and T10R, but before T10B move the clamp-held tail (clamp B on M09 at that time) over the handle with a separate grasp.

Both are planner-first. Neither needs hardware or a limit change. The validated aim, push and clamp-A handoff (T10Q / T10N / T10E) are reusable once the carry starts from a tail lying above the handle.

**Not done:** the reserve transfer and M11. The string budget is unchanged (about 1.25 m available, about 750 mm needed).

**Wall time (all planner except the monitor replay):**

| Item | Wall time |
|---|---|
| monitor replay | 7.9 min |
| carry search (6 rounds) | about 40 min |

## M10 string routing BEFORE the carry (2026-11-26, runs `_m10r*`, branch `checkpoints/side_b_m10r/`): tail now routed ABOVE the handle and arms (VALIDATED T10A′); grasp at the insertion lead BLOCKED

**Starting points** (both only read):
- `side_b_manual/after_T10B_branch1`, checked byte-identical to `side_b_m10/from_T10B_branch1/after_T10B`;
- `side_b_manual/after_S9E`, copied to `side_b_m10r/from_S9E/`.

**Code:**
- runner: `experimental/side_b_m10/m10_route_run.py` (class `M10Route`, subclass of `M10Tilt`);
- planners: `t10a_plan.py`, `t10r_leads_probe.py`.

Unchanged: the physics-step 0.625 mm overlap stop (string–frame and string–machine) from `M10Tilt._watched`, and every limit and hardware setting.

### 1. Repositioning the tail at `after_T10B_branch1`: infeasible (no new search)
The tail that wraps runs from M09-throat to the fingers. It can be moved only by the hand, and that is exactly the carry problem:
- `carry_plan4`'s ~216 routes found no topology-safe path: the hand is hooked under the handle and the left arm.
- Letting go of end B to regrasp would leave side B's end uncontrolled: at that point clamp B holds the division on M08 and M09 is unclamped.

### 2. T10A redesigned (only T10A; clamp roles and the division unchanged)
**T10A′** keeps branch 1's validated strokes (20 mm strokes; clamp B closes on M09 at each regrip; the open hand slides back and closes). The only change: the stroke line RISES out of M09-throat, with the hand turned onto it slowly (pose chain of 1°/1 mm per sample).

**Planner (`t10a_plan.py`)** for 8, 9 and 10°, all feasible on paper:
- stroke poses collision-free;
- free tail ≥ 5.5 / 7.1 / 8.6 mm from the handle and both arms;
- top grasp at lead 75 mm with the hand 6.6–12.2 mm from solids;
- carry: back 40 mm along the tail toward M09 plus 15 mm up (slack), over to 40 mm above the validated 9° entry pose, turn, lower. It passes the topology rule (taut tail ≥ 5.8–6.1 mm from the arms), held string ≥ 4.7 mm, and the hand never farther from M09 than at the grasp.

| Try | Line | Result |
|---|---|---|
| 1 | 9°, pivot at the channel's mid-depth | **stopped** at stroke 5: clamp B's regrip closure pressed the string into the M09-head ring, **0.653 mm** (string–racket limit 0.625). The string tilted inside the channel bent the M09 main. Nothing saved. |
| 2 | 9°, pivot at the channel's OUTER face | **ok**: 8 strokes, slip ≤ 0.043 mm, overlap ≤ 0.497 mm, robot contacts 0, tail 228 mm out. Routing check: **0 tail pieces below an arm or the handle top**. Saved as `side_b_m10r/after_T10A_up9.pkl`. |
| 3 | 14° | **stopped by the new physics-step monitor**: string–machine overlap **0.632 mm** in clamp B's jaw (t = 1425.8 s). Nothing saved. |
| 4 | 12° | **ok**: 8 strokes, slip ≤ 0.123 mm, overlap ≤ 0.547 mm, robot contacts 0, tail 229.7 mm out, 0 pieces below an arm or the handle top. Saved as `side_b_m10r/after_T10A.pkl`. |

**Routing corrected.** The tail now runs from M09-throat ABOVE the throat opening and the handle. No piece is outside an arm or below a solid's top.

**But the released tail settles at only about 5.3–6°**, whatever the commanded angle (it springs back toward the hole's axis):
- it is only 1.4 mm (lowest point) to 7.9 mm (near the tip) above the handle;
- at the 75 mm insertion lead it is 4.0 mm above the handle top.

### 3. Grasp for the validated insertion: BLOCKED
T10R′ (the unchanged search, lead 75 mm, rolls 0/±30) was planner-refused both times: a finger hit the handle.

`t10r_leads_probe.py` at `after_T10A` (12°), leads 25–130 mm × rolls 0/±30/±60:

| Lead | Where | Result |
|---|---|---|
| 25–90 mm | over the handle, 2.8–7.9 mm above its top | **no accepted grasp**: the fingertips reach about 9 mm below the string |
| 110–130 mm | over the open throat | **no accepted grasp**: the opening there is 22–30 mm wide between the arms |

**Not reached in this branch:** T10B, carry, insertion and handoff, reserve transfer. The validated insertion and handoff on the other branch (`side_b_m10/after_T10E`, loop wrapped) remain evidence that T10Q / T10N / T10E work.

### 4. Options (each needs a decision; no hardware, no limit change)
- **(a)** Grasp near the tip (lead about 25–40 mm, the highest part of the tail, 7–8 mm above the handle). The planner still refuses rolls 0/±30/±60, so this also needs a hand tilted along the string (fingers angled toward the tip), checked by the planner. Insert with a short lead in several push strokes. That is not validated at M10, and at M05 the released, partly inserted end sprang back (G5b).
- **(b)** Lift the tail by its far end before the grasp: pull at 9–12° as now, and in the last stroke keep the hand holding near the tip region and lift it so the tail lies higher. That needs a new grasp-while-held sequence.
- **(c)** Accept a light, monitored contact of the open fingertips with the handle top during the grasp. That is a rule change: robot–solid contact is not allowed today.

**Runtime:**

| Item | Wall time |
|---|---|
| T10A′ tries | 15–25 min each (4 tries ≈ 85 min) |
| planners | ≈ 15 min |

## M10 hold-and-lift (T10K) and the final demonstration video (2026-11-26)
**Start:** the validated `side_b_manual/after_S9E`, copied as `side_b_m10r/from_S9E/after_S9E.pkl`.

**Planner (`experimental/side_b_m10/t10k_plan.py`).** At the end of the last 9° T10A′ stroke, still gripping, the sequence is:
1. lift the held line to 12° (+10 mm);
2. roll −75° about the string (rolls of ±90° hit the robot itself or `post_throat_R`);
3. clamp B closes; release to the normal opening, so the lower finger carries the string;
4. open slide to the 75 mm lead (hand ≥ 6.8 mm from solids; string 46.6 mm above the handle at the grasp);
5. carry: back toward M09 and up, over, turn above, lower. Taut tail ≥ 6.1 mm from both arms; held string ≥ 4.7 mm; the hand never farther from M09 than at the grasp.

The planner accepted the whole sequence. A held-string direction bug in an earlier version of the planner was fixed.

**Physics (`m10_route_run.py`, `M10R_HOLD_LIFT=1`, run `_m10r_k1`).**
- 8 strokes, then the lift, roll and release onto the lower finger: all ok.
- During the open slide, the **per-physics-step monitor stopped the run at t = 1466.42 s**: string–frame overlap **0.661 mm** at (9, 407, 1060) mm. The free end of the tail, beyond the fingers, was pressed onto the racket grip.
- Robot contacts 0. Nothing saved; the 12° checkpoint was renamed to `after_T10A_up12` beforehand.
- **Not rerun:** any variant is physically near-equivalent (the free end beyond the fingers is unsupported). Per the user's stop rule, M10 stays NOT COMPLETED.

**Video.** `research_videos/final_mains_demo/final_mains_demo.mp4` with screenshots, `VIDEO_CAPTIONS.md` and `DEMO_SUMMARY.md`.
- Chronological, from recorded states only.
- Every segment carries its status label: VALIDATED / ASSISTED / DIAGNOSTIC / NOT COMPLETED.
- Final status: **4 threaded mains (M06, M07 partially seated, M08, M09), none tensioned. M05 and M10 not completed.**

`replay_viewer.py` gains the group SideB-M10-route (T10A_up9, T10A_up12).

## Coordinated throat-access planning: C10 for M10 (2026-11-26, runs `_m10c*`, branch `checkpoints/side_b_m10r/`): reaches the clamp swap with correct routing; carry NOT completed. M05 not attempted.

`final_mains_demo.mp4` is unchanged.

### Strategy (new) and why it differs
Every earlier M10 attempt pulled the whole tail out (~230 mm), let it settle, and only then tried to grasp at the 75 mm insertion lead. By then the free tail lay on or over the handle, and the grasp, the slide or the carry hit it.

**C10 instead fixes the final grip FIRST, while the tail is short and accessible, then makes the slack without letting go.** The release / regrasp states are planned together with clamp B:
1. **C1:** 2 validated rising strokes (9°, pivot at the outer face). Tail 105.9 mm, tip over the open throat.
2. **C2:** grasp from above AT the insertion lead (31.2 mm out of M09-throat): lead **75.1 mm**.
3. **C3:** one continuous grip, 20 mm strokes along the rising line. Between strokes clamp B closes on M09 (the Panda keeps holding) so the head loop relaxes, then opens.
4. **T10B:** swap.
5. **T10M′:** carry with a live routing check after every leg, then T10Q / T10N / T10E unchanged.

Planner (`experimental/side_b_m10/c10_plan.py`) for the whole sequence:
- grasp: hand 20.9 mm from solids;
- strokes: hand ≥ 3.05 mm, held 75 mm ≥ 6.3 mm;
- carry: taut tail ≥ 6.1 mm from both arms, held string ≥ 4.7 mm.

### Physics (from the copied `side_b_manual/after_S9E`; runner `m10_route_run.py`, `M10R_C10=1`)

| Try | Change | Result |
|---|---|---|
| 1 | C3 with in-place regrips | after stroke 2's opening the 145 mm of free string sprang 29.7 mm away from the fingers: guard stop |
| 2 | C3 one continuous grip | slip 0.001–0.05 mm per stroke, lead constant. Stroke 5: the head loop under tension pressed tf7000_housing, **0.825 mm**: per-step monitor stop |
| 3–4 | + clamp B closes / opens between strokes | my clamp-state bookkeeping (`S.closed`) flagged a normal squeeze as an open clamp (8.6 / 54.5 N); code fixed (as m06_test) |
| 5 | fixed | strokes 1–4 ok; stroke 5 (pad 110 → 130 mm): the held end, curled down, on the handle top edge, **0.822 mm**: monitor stop |
| 6–7 | C3 ends at pad 110 mm | C3 ok. End check: the held end had folded straight down in FRONT of the handle's throat-end bridge (geometry dump `c10_end_geometry.json`). The routing rule was refined: the tail stays strict; the held end must never be UNDER an arm or the handle |
| 8 | full chain | **T10A (C10) ok, T10R ok, T10B ok, all saved.** Carry leg 1 (back + up together) swung the hanging tip under the bridge: routing stop, Panda holding |
| 9 | + slow pre-lift straight up (63.7 mm) | held end lifted clear (lowest point 1103.8 mm, 48 mm over the bridge); legs 1–2 ok (tail ≥ 14 mm over the arms). 172° turn: the short tail (~95–110 mm) bent at M09-throat's inner exit, **0.688 mm**: monitor stop |
| 10 | + slack draw to 170 mm before the turn | pre-lift, draw, legs 1–2 and the **turn all ok** (tail ≥ 9 mm over the arms). Lowering onto the entry line: 12 tail pieces dropped below an arm top beside it (−52 mm): routing stop. **During the steep draw only 13.2 mm came through M09 while the string slid ~20 mm through the fingers** (lead 75 → ~55 mm; capstan friction at M09-throat's edge). My draw leg had no slip guard; added to the open issues. |

**Saved, validated experimental states (`checkpoints/side_b_m10r/`):**
- **`after_T10A`:** C10. Lead 75.1 mm, slip ≤ 0.04 mm per stroke, overlap ≤ 0.351 mm, robot contacts 0, tail 185.5 mm out of M09-throat, routed over the throat opening; clamp B closed on M09.
- **`after_T10R`:** no-op, end B already held.
- **`after_T10B`:** reverse clamp swap. Clamp B back on M08 30 mm (division), clamp A open at M10-throat; overlap 0.134 mm.
- Frames for all three.

All failed tries were stopped by the per-physics-step monitor, the routing check or a guard. Robot contacts 0 throughout; nothing was saved after a failure.

### Remaining limitation (M10)
After C10 the routing and the grip are right. But the hole-to-fingers tail is only ~110 mm, and the validated carry turn needs ~160 mm.
- Drawing the extra string steeply through M09 loses grip (capstan friction).
- Drawing it at a low angle runs the held end into the handle.
- Slack drawn high droops below the arm tops when the hand comes down to the entry line.

**Next candidates (not run):**
- draw the slack along the low rising line before T10B, with clamp-B relax pauses and a slip guard, stopping before the held end reaches the handle face;
- or carry and turn with the tail kept taut and short: turn about the M09 → pad axis instead of the vertical.

### M05
Not attempted. The task makes the M05 study conditional on M10 succeeding. The measured blocker is unchanged:
- one Panda push reaches ≤ 14 mm;
- clamp A needs ≥ 16.7 mm even at its closest position;
- a released, partly inserted tip springs back.

No existing-hardware sequence evaluated so far gives continuous tip control across a release at M05. (Clamp A at M06 does not hold the free tip, as noted.)

### Smallest hardware changes that would resolve the measured blockers (NOT implemented; for approval)
- **M05:** extend clamp A's jaw nose about 3–5 mm toward the frame (or a thinner jaw head), so the jaws reach a tip pushed ≤ 14 mm. The single validated push could then be clamped before the release, and the springback never happens.
- **M10:** a smooth, passive tail rest on the TF7000 throat support, about 10 mm above the handle top and touching nothing on the racket. The rising-pull tail (T10A′, settling 1–8 mm over the handle) would then sit high enough for the validated 75 mm top grasp (planner: 9.4 mm hand clearance at that height). The rest of the validated chain (T10B, carry, insertion, handoff) is unchanged.

## M10: Option 2 (axial wrist rotation) and Option 1 (low-angle slack draw), 2026-11-26: BOTH INFEASIBLE, no physics run

**Start checked:** `side_b_m10r/after_T10B.pkl` (C10 + swap).
- The Panda holds end B, lead 74.8 mm; pad at (5.5, 284.2, 1062.2) mm.
- Hole-to-fingers tail ~110 mm; the held end hangs straight down in front of the handle's throat-end bridge to z 996.6 mm.
- Clamp B is on M08 (division), clamp A open at M10-throat, M09 unclamped.

`final_mains_demo.mp4` is unchanged. No checkpoint was written.

### Option 2: infeasible by geometry
- The string runs straight through the fingers: the held end leaves one side, the tail enters the other. At the validated M10 start pose the held end points back toward M10, so the tail must enter the fingers from the FAR side, running out past the pad and looping back.
- A roll about the M09 → grip axis never reverses the held end's direction, so it cannot reach that pose.
- Any route needs tail ≥ |M09-throat → pad| (~80 mm at the pose) + πR. With 110.5 mm available, R ≤ ~6–9 mm, far below a bend the string tolerates without large contact forces.
- Physics agrees: C10 try 9's turn with ~110 mm of tail pressed M09's inner exit to 0.688 mm. The 160 mm tail that turned cleanly corresponds to R ≈ 25 mm.

### Option 1: infeasible (planner `experimental/side_b_m10/opt1_plan.py`)
Route checked: pre-lift → draw along a 14–18° line to 150–160 mm → over the entry pose (60 / 90 mm up) → a flip in the vertical plane (held end up and over, so the extra loop stays between the arms, unlike the vertical-axis turn that wrapped it) → lower.

| Finding | Detail |
|---|---|
| The draw cannot be low-angle | Freeing the folded held end needs the validated 64 mm pre-lift, which alone sets the tail at **35.9° at M09-throat**. Drawing from there is physically equivalent to C10 try 10 (steep draw: ~20 mm slip in the fingers, only 13 mm drawn through M09), so the 1 mm slip limit would stop it; not rerun. A draw from a low hand position pushes the hanging end into the bridge face (C10 try 5: 0.822 mm). |
| The flip | 60 mm above the pose: the held 75 mm sweeps the throat geoms by the handle start (−1.9 / −0.6 / 0.9 mm, `racket_col_throat_0230-0232`). 90 mm up: IK fails in the second half of the flip. |

### Stop
Both M10 options fail. Per the task, M10 is stopped and M05 is not attempted.

**Best states available (VALIDATED experimental steps):**
- `side_b_m10r/after_T10A` (C10 grip at the 75 mm lead, tail routed above the arms);
- `side_b_m10r/after_T10B` (swap);
- `side_b_m10/after_T10E` (diagnostic: 9° insertion + clamp-A handoff work, on a wrapped loop).

**Exact blocker.** The validated insertion needs the held end pointing back at M10 with a 75 mm lead. That forces a tail loop of ≥ ~160 mm between M09-throat and the fingers. Every existing-hardware way of providing that loop either:
- sends the loop round an arm (vertical-axis turn), or
- loses grip (steep draw), or
- jams the held end against the handle (low draw).

**Recommended next steps (needing a decision):**
1. Clamp-assisted feed. A clamp closed on M09 just inside M09-throat and moved a few mm along the rail toward the frame, repeated (close – move – open – return), would feed tail slack with zero grip slip and no hand motion. This is an unvalidated TF7000 action, not new hardware.
2. The smallest hardware option already identified: a passive tail rest ~10 mm above the handle, enabling the T10A′ + top-grasp route.

## EXPERIMENTAL: autonomous tennis tie-off knot, short string (2026-11-26, `experimental/knot_short_string/`): wrap formed while held; knot NOT completed (released end springs out)

Isolated experiment.
- **Code:** `experimental/knot_short_string/knot_scene.py`, `knot_run.py`.
- **Checkpoints:** `checkpoints/knot_short_string/`.
- **Logs:** `results/knot_log_knot_t*.json`.
- **Unchanged:** the main-stringing model, checkpoints, recordings, `final_mains_demo.mp4`, physics, Setting A and every limit.

### Scene and MANUAL / EXPERIMENTAL initialization
The existing machine scene (racket, TF7000, Panda with the slim V-groove fingertips), WITHOUT the 3.3 m string, plus two strings built with the SAME string model and material (`string_model.add_string_pieces`: 5 mm capsule pieces, E 4 GPa, r 0.625 mm, friction 0.25, solref/solimp, bending spring E·I/l, 200× mass with gravity compensation). Six-mains physics: dt 0.5 ms, noslip 10, Newton; Setting A on the finger geoms.

| String | Setup |
|---|---|
| anchor | 200 mm along x at z 1.140 m (95 mm above the string plane, over the bed), both ends welded to the world (stands in for a tensioned string) |
| tail | **300 mm**, base piece welded to the world 30 mm beside the anchor (stands in for the string exiting a grommet), free tip = Sim end B |

Placed by the scene; nothing is cut or prepared by the Panda.

Two scene corrections during the work:
- **Anchor height:** at z 1.100 m the released loop hit the racket frame (0.626 mm), so it was raised to 1.140 m.
- **Weld anchor bug (my code):** with world as body2, the weld point sat at the world origin, ~1.14 m away, and the "fixed" base drifted 100+ mm under a 0.2 N push. All runs before the fix are invalid (checkpoints moved to `invalid_loose_base_weld/`). After the fix: base ≤ 0.02 mm under the same push.

### Knot choice and topology (planner level)
- **Parnell tie-off** ≈ two half hitches around the anchor string next to the grommet.
- **Half hitch** = one wrap around the anchor + a tuck under the own standing part.
- **Single-gripper constraint:** the string can encircle the anchor, the hand / arm cannot. The arm here reaches in from +y above the anchor, so the hand can carry the end OVER the anchor while holding, but every passage UNDER the anchor or the standing part needs a poke → release → regrasp.
- One half hitch therefore needs 2 releases (under the anchor, under the standing part); the Parnell needs 4.
- **Tail length:** base→anchor ~30 mm + wrap ~50 mm + tuck ~30 mm + held lead (50→70 mm) + U-turn ~40 mm ≈ 220–240 mm. **300 mm suffices for one half hitch**; two need ~350–400 mm (estimate; 250 mm is too short with a 70 mm lead).

### Physics (fixed scene)

| Stage | Result |
|---|---|
| K0 settle | tail at rest within the watch; the free tail keeps swinging at 3–47 mm/s (the model string's damping is tiny) |
| K1 grasp at the lead | plain top grasp and an open-hand slide failed on the swinging tail. **Tracking grasp** (wide open, follow with 40 ms moves, close when centred): ok, lead 70.5 mm (86 moves, 4.0 s) |
| K2 U-turn back toward the anchor | ok, slip 0.002–0.008 mm |
| K3 carry the end OVER the anchor and down on the far side, holding | ok, slip ≤ 0.007 mm, winding −201° |
| K4 poke UNDER the anchor | **full wrap while held: winding −339°**, slip 0.005–0.013 mm, string–string overlap 0.0 mm |
| K4 release (unload ≤ 0.4 N, ease the grip, open wide slowly, centre, lift) | the release primitive itself works (earlier tries: 2.15 / 5.56 / 3.38 N on the loose tail, fixed by unload / release order / centring). **But the released end springs out from under the anchor**, from (40, −45, 1113) to (23, 144, 1210) mm: the wrap does not hold without the hand |

**Validated checkpoints (experimental):**
- `after_K0` (fixed scene, settled);
- `after_K1` (tracking grasp, lead 70.5 mm);
- `after_K2` (U-turn);
- `after_K3` (over the anchor, held).

**Not reached:** tuck, tightening, stability watch. **No knot is formed; nothing is tightened.**

Throughout the fixed-scene runs: robot–solid contacts 0, robot–anchor 0 N, string–racket overlap 0, string–string overlap ≤ 0.008 mm.

### Blocker and simplest existing-hardware alternative
- **Blocker:** with one gripper the end must be let go after the under-passage. The 1.25 mm polyester string (realistic E·I = 4.8e-4 N·m²), bent round the anchor and back in a hairpin, stores enough elastic energy to unwind a single wrap when nothing holds the end.
- **Simplest existing-hardware alternative (not run):** coordinate with a TF7000 clamp, exactly as in the main stringing. Tie the knot just above the string plane inside the bed, with the end poked under the anchor and on into an open clamp. The clamp closes before the Panda lets go; the Panda regrasps beyond the clamp; the clamp opens for the pull. This needs a new scene placement (anchor at ~1.05–1.06 m over a clamp position), not new hardware.

No video (the knot did not succeed). `replay_viewer.py` builds the six-mains model and cannot replay this different scene; the knot checkpoints' frames are kept for a dedicated viewer.

## EXPERIMENTAL: clamp-assisted tie-off knot (2026-11-26, `experimental/knot_short_string/knot_clamp_run.py`, `KNOT_MODE=clamp`): clamp position verified; handoff NOT reached (blocked at the first grasp of the free tail)

**Unchanged:** the main-stringing model, its checkpoints, `final_mains_demo.mp4`, string physics, Setting A and every limit.
**Not used:** the earlier invalid (loose-weld) checkpoints.

### Clamp feasibility (measured in the knot scene)
- TF7000 clamp A: rail joint = world −y, range −160 … +215 mm; cross = world +x, ±170 mm; lift = jaw centre at z 1.020–1.045 m (the string plane); jaws 12 mm tall, closing along x on a string running along **y** (the main direction).
- **Chosen layout:**
  - anchor along x at y −30 mm, z 1.054 m (9 mm above the plane, clear of the jaw tops at 1.051 m), inside the empty bed, away from the frame;
  - clamp A open at (40, −55) mm, jaw centre at z 1044.5 mm: 25 mm past the anchor on the −y side, where the poked end emerges heading −y;
  - tail base at (0, −60, 1050) mm.
- Clamp A reached its spot (lowered, across, along, raised) with no contacts.
- An earlier layout at y +50 mm was rejected: the poke-preparation turn put the hand into the racket's throat frame (planner).
- **Topology:** both "under" passages of a Parnell (two half hitches round the anchor) pass under the anchor along y, so one clamp line serves both handoffs.

### Where it stopped: the first grasp of the free 300 mm tail
In a clamp-reachable layout (anchor near the string plane), the free tail must rise from its base without crossing the frame or clamp B, and must stay out of the arm's path.

| Tail layout (manual initialization) | Behaviour |
|---|---|
| straight up | inverted pendulum: toppled ~45° TOWARD the robot; link7 brushed it (1.22 N > 1 N) |
| 10° off vertical (away) | inverted pendulum, whipping at 100–190 mm/s |
| 30° rising (away), unchanged physics | rings persistently (7–42 mm/s); the swinging tail hit the open fingers during tracking (1.09 / 1.75 / 18.65 N) |
| 30° rising + **initialization drag** (as hang_start_test: tail velocities × 0.98 per ms for 3 s, then unchanged physics) | at rest (0.9 mm/s), but it rests ACROSS the racket's side frame; the 90 mm grasp point lies on the frame's outer slope and slid 50.7 mm when the fingers touched it (0.17 N) |
| 60° rising + drag | at rest (0.0 mm/s) in free air, straight; the grasp point is too high for a top grasp (IK); a side grasp toppled it (moved 124 mm) |
| 45° rising + drag | at rest, but the grasp point is out of reach (IK) |

All stops came from the planner or the monitors (loose string > 1 N, follow > 20 mm). Robot–solid contacts 0; string–string overlap 0.

**Kept checkpoint:** `clamp/after_C0` (45° tail at rest; clamp A open at its spot). Earlier layouts are kept under `clamp/standing_tail/` and `clamp/anchor_y50/`.

**Not reached:** wrap, clamp handoff, half hitch, tightening.

### Exact blocker and simplest existing-hardware alternative
- **Blocker:** the model string is stiff (E·I 4.8e-4 N·m²), almost weightless (gravity-compensated except the real weight) and nearly undamped. A free 300 mm cantilever is therefore either ringing, precariously balanced, or resting on the frame. None of these is graspable at the 90 mm lead within the 1 N loose-string limit in the clamp-reachable layout.
- In the first (free-anchor) experiment the horizontal tail was graspable by tracking, but that anchor is out of the clamp's reach.
- **Simplest alternative (existing hardware, new manual initialization):** start with the tail's END already held by TF7000 **clamp B**, as a string end is held during stringing, so the tail is calm and fixed. The Panda grasps 90 mm behind the tip; clamp B opens after the grip is verified; then the clamp-A handoff sequence runs as planned (C2–C6).
- Alternatively, start the knot from the validated free-scene K3 state, lowered: anchor at 1.054 m with the tail rising over the frame, and the tracking grasp done while the tail is still horizontal.
- No hardware change is needed for either.

## EXPERIMENTAL: knot-physics validation, Phase 1 (2026-11-27, `experimental/knot_physics_validation/`): **B, PHYSICS INCONCLUSIVE**. Phases 2 and 3 not started.

All knots here were **placed by hand before physics** (Phase 1 initialization). Nothing was tied by the robot, and the Panda stayed parked throughout. String model, Setting A, the 0.5 ms time step, contact parameters and safety limits are all unchanged. Main-stringing checkpoints and `final_mains_demo.mp4` are untouched.

### Setup (`kpv_scene.py`, `kpv_geom.py`, `kpv_build.py`, `kpv_test.py`)
- **Scene:** the four_mains machine + racket scene without the long string, plus two strings from `string_model.add_string_pieces`: 5 mm pieces, r 0.625 mm, E 4 GPa, friction 0.25, damping 2e-4, ×200 mass with gravity compensation, a stiff weld every 10 pieces.
- **Location:** knot outside the frame on the +x side of the head.
  - Anchor: the outside loop between C16+y and C17+y, 15 mm long, both ends welded to the world, standing proud of the frame (4.5–13 mm).
  - Tail: exits C15+y, 350 mm outside the frame. Its inner end is welded (stand-in for the TF7000 clamp); that weld is switched off for the holding-load stage.
  - Rejected sites: C10-y lies inside the TF7000 side pad; on C15-y the parked Panda is within reach of the free tail.
- **Initialization:** each string is built straight (its rest shape) and placed on a polyline that follows a designed knot curve. Vertices lie on the curve with 5 mm chords. At the stiff 10th joints, which are straight in the rest shape, a straight 10 mm chord is used. A search over the inner length shifts where those joints fall. Every start was checked for the designed crossings (view from outside, over/under) and surface gaps: tail-tail ≥ 0.9 mm, tail-anchor ≥ 0.9 mm, frame ≥ 0.1 mm. No weld, force or parameter acts on the knot.
- **Knots:**
  - half hitch v1: S over the anchor, wrap, end under S;
  - half hitch v2 (mechanically correct nip, loops entered tangentially, max bend 55° per joint): S under the anchor, 360° wrap, end over S, i.e. between S and the anchor.
- **Protocol:**
  - S0: settle 1 s;
  - S1: tip pull 5 → 10 → 20 N;
  - S2: release + 1 s watch;
  - S3: clamp weld off, inner-end load 5 / 10 N;
  - S4: 2 s watch.
- **Per-step monitor:** string-string, string-racket and string-machine overlap ≤ 0.625 mm; robot contact; NaN; energy.

### Results: no valid run got past the first 50 ms of S0

| Run | Variant | Result |
|---|---|---|
| try1 | v1 at C10-y, standoff 4.5 mm | string vs TF7000 side pad 2.69 mm at t=0+ (site rejected) |
| try2–3 | v1 at C15-y | free tail reaches the parked Panda (link2 / link4) |
| try4 | v1 at C15+y, ρ 4 mm | **t = 2.5 ms:** tucked end driven 0.878 mm into the frame |
| so15 | v1, standoff 15 mm | **t = 5 ms:** piece at the hole mouth 0.80 mm into the rim |
| loose12 / free30 | loose loops ρ 8–12 mm, straight lead-out 7–20 mm | **t = 4–5 ms:** piece at the mouth / inner hole exit 0.64–0.72 mm into the rim |
| r8 | v2, ρ 8, standoff 13 | **t = 3.5 ms:** mouth piece 0.918 mm into the rim |
| r8m | v2, base weld at the mouth | **t = 5 ms:** the welded base piece rotated 0.783 mm into the hole wall |
| r8air | v2, base welded in free air 27 mm off the frame | all crossings lost < 50 ms with zero string-string contact; tail still at 1.1–2.6 m/s at t = 1–3 s. **Setup flaw:** the loop slid off the free end of the 15 mm anchor |
| r8airL | + 60 mm anchor | **t < 50 ms:** the springing loop hits the anchor, string-string overlap 0.889 mm |
| r8airL_qs | **DIAGNOSTIC, not physics** (tail velocities zeroed after every step for 0.3 s) | the loose knot unwinds by its own bending energy without touching the anchor: only 1 of 4 crossings left |
| r8airL_qs_hold5 | same + 5 N tip pull | contacts the anchor (overlap 0.031 mm) but still spills: 1 crossing left |

Checkpoints are in `checkpoints/knot_physics_validation/` (init / after_S0q / at_stop for each run). Logs: `experimental/knot_physics_validation/results/kpv_*.json`. Screenshots (outside and top views): `results/*_init_*.png` and `results/*_at_stop_*.png`. No video: Phase 1 did not pass.

### Decision: B, inconclusive (not C)
A correctly formed knot never reached a valid tightened state, so its retention was never tested. What stopped every run was the start-up release of the hand-placed shape's bending energy, through penetration at the frame, the rims, the weld or the anchor. That says nothing about friction holding a seated knot. Only one knot family was tried (half hitch); Parnell and double half hitch were not attempted.

### Diagnosis
1. **Stiffness / no plasticity (main cause).**
   - Knot curvatures (R 2–8 mm) mean 8–30 % surface strain, while polyester yields at about 2–3 % (R ≈ 20–30 mm).
   - The linear-elastic joints (EI/l = 0.096 N·m/rad) therefore carry 2–10× the plastic moment of a real string, M_p ≈ (4/3)·σ_y·r³ ≈ 0.04 N·m.
   - A real tie-off takes a permanent set. The model stores the energy and releases it at 1–2.6 m/s.
2. **Damping.** With damping 2e-4 and ×200 mass, the released energy keeps the tail whipping for seconds; no settling occurs.
3. **Segment resolution.**
   - A wrap around a 1.25 mm anchor needs 70–110° per 5 mm joint.
   - The stiff straight joint every 50 mm must fall outside the knot; it gave kinks of up to 99–160° until the placement search was added.
4. **Contact.** Impacts at m/s produce 0.64–0.92 mm overlaps (string-frame, rim, string-string) with solref 0.002 at 0.5 ms; the limit is 0.625 mm.
5. **Topology / setup.** The anchor must not end in free space; model it with its two legs into the holes.

### Smallest physically justified model changes (NOT made; need approval)
- **(a) Elastic–perfectly-plastic bending** in the ball joints: cap the joint moment at M_p ≈ 0.04 N·m and move the spring reference when it is exceeded. One per-step callback; no change to tension, friction or contact.
- **(b) Locally finer pieces (1–2 mm) over the last ~80 mm of the tail.** `add_string_pieces` already accepts variable piece lengths.
- **(c) Polyester-like internal bending damping**, to be calibrated.
- **(d) Anchor as a staple into its two holes.**

With (a) alone, a hand-placed knot could be seated without the start-up snap. (a)+(b) is the expected minimum for a valid retention test.

### CORRECTION to the Phase-1 section above (found 2026-11-27 during the refined study)
`knot_physics_validation/kpv_scene.py` took the machine's actuator targets from the keyframe, and those are all zero. The turntable servo therefore turned the racket from 270° toward 0° from the first step, moving the frame by about 2 mm in 5 ms.

- **Invalid:** the Phase-1 stops "string driven 0.7–0.9 mm into the frame / hole rim at t = 2.5–5 ms" (try4, so15, loose12, free30, r8, r8m).
- **Unaffected:** the free-air runs (r8air*, no frame contact).
- **Re-tested** with the racket held (refined study, `base_5mm_try4`): the elastic knot still fails at t = 2.5 ms, with a 0.835 mm frame overlap driven by its own initial bending moments (0.19 N·m). The Phase-1 conclusion (elastic snap, B) therefore stands, now with valid evidence.

## EXPERIMENTAL: refined knot-scale string physics (2026-11-27, `experimental/knot_physics_refined/`): half hitch retained at 5 N; overall **INCONCLUSIVE**. Parnell not attempted.

**ASSISTED INITIALIZATION:** every knot here was placed by hand for physics validation only. The Panda stayed parked and did nothing.

**Baseline protection:** SHA-256 of 687 baseline files (shared string/scene code, racket data, all checkpoints, all MP4s) was recorded before the work in `knot_physics_refined/baseline_hashes.sha256`. All 687 re-verified unchanged afterwards (`sha256sum -c`: OK). The experiment uses verbatim copies (`kpr_string_base.py` = `two_mains/string_model.py`, `kpr_geom.py`) and only *reads* `four_mains/scene_fc.py`. No shared file, default or global parameter was changed. Outputs:
- checkpoints: `checkpoints/knot_physics_refined/`
- logs and screenshots: `experimental/knot_physics_refined/results/`
- video: `research_videos/knot_physics_refined/`

### Model (`kpr_model.py`)
Unchanged from the baseline: capsule r 0.625 mm, E 4 GPa, friction 0.25, solref/solimp, armature, per-piece mass rule with gravity compensation, 0.5 ms time step, noslip 10, all monitors and limits.

- **A. Plastic bending.** Each ball joint is an elastic–perfectly-plastic hinge.
  - Fully plastic moment of a solid round section: M_p = (4/3)·σ_y·r³ = **0.0358 N·m**, with σ_y = 110 MPa. This is an estimate: about 2.75 % yield strain at E 4 GPa, typical of PET/polyester monofilament; not measured on this string.
  - The joint is elastic up to θ_p = M_p/k: 21° at 5 mm, 6.4° at 1.5 mm, i.e. R ≈ 13 mm.
  - Beyond θ_p, the joint's rest orientation (`qpos_spring`) is moved after every step so that the elastic part stays at θ_p.
  - Tracked per joint: plastic rotation, permanent curvature, and dissipated energy M_p·|Δθ_p|. There is no stiffness reduction and no knot-specific term.
- **B. Finer pieces.**
  - 1.5 mm pieces from 3 mm before the tail's hole mouth to 100 mm past it (66 pieces), 5 mm elsewhere; tail 404 mm, 127 pieces.
  - Joint stiffness k = EI/l_mean (0.096–0.320 N·m/rad; k·l_mean = EI exactly).
  - Damping c = τ·k, so the material time constant τ = 2.086 ms equals the baseline's.
  - Sub-chains of 20 pieces in the fine region; their welds hold the built pose.
  - The per-piece mass rule is unchanged (each piece 1.7 g inertial). Net weight is 0.86 g vs 0.68 g for a cylinder because of the capsule end caps, as in the baseline.
  - The 0.5 ms time step was stable in every run (no NaN, no warnings).
- **C. Damping: not changed.**
  - Polyester's loss factor is η ≈ 0.02–0.05, a literature-typical estimate for PET; no measurement of this string was available.
  - Hysteretic damping c(ω) = η·k/ω equals the baseline joint damping at ω ≈ 14 rad/s (about 2 Hz). So the baseline already damps more than the material does for every mode above about 2 Hz, and an increase is not justified.
  - The remaining dissipation is contact/friction and, under A, plastic work.
- **Initial state.**
  - With A, the hand-formed knot starts stress-free: the plastic set left after springback, which is the real state of a hand-formed polyester bend.
  - Elastic variants use a straight rest shape, i.e. the baseline's full stress.

### Scene (`kpr_scene.py`)
- Racket at 270°, every machine servo held at its current position (the fix above). Panda parked.
- **Anchor:** a staple routed through C16+y and C17+y (20 mm into the bed on each side, 3.5 mm proud on the outside, 2 mm pieces). Its inner ends are welded, standing in for its tension held in the bed.
- **Tail:** from 40 mm inside the bed through C15+y. The inner end is welded (TF7000-clamp stand-in) until the holding test.
- **Knot:** half hitch with the nip. The standing part runs under the anchor, a 360° wrap follows, and the end crosses back over the standing part, between it and the anchor. Gaps at t0: 0.25 mm string-string, 0.40 mm tail-anchor, 1.04 mm to the frame; no overlap.

### Protocol
1. S0: settle 1 s.
2. S1: end pull, 0.3 s ramp + 0.4 s hold, with the standing part held.
3. S2: release + 1 s watch.
4. S3: clamp weld off; pull on the standing part into the bed.
5. S4: unload + 2 s watch.

Per-step monitor as before: overlap limit 0.625 mm, robot contact, NaN.

### Ablation (same knot, same protocol: tighten 5 N, hold 5/10/20 N)

| Variant | Initial moment | Result |
|---|---|---|
| base_5mm (elastic, straight rest) | 0.186 N·m (5× M_p) | **t = 2.5 ms:** frame overlap 0.835 mm. Invalid start: this stress is impossible for real polyester |
| fine_el (B only, straight rest) | 0.386 N·m (11× M_p) | **t = 3.0 ms:** frame overlap 0.625 mm, same snap |
| damping only (C) | – | not run: no justified change (see C) |
| plastic_5mm (A only) | 0 | settles; seats at 5 N; stable after release. **5 N load: 4.3 mm slip into the hole, wrap rearranged; 10 N: 4.9 mm total.** 20 N: stopped, mouth overlap 0.741 mm |
| **combined (A+B)** | 0 | settles with topology intact; seats at 5 N; stable after release. **5 N load: 0.26 mm slip, topology exact.** 10 N: stopped at the hole mouth, 0.924 mm (`combined_try3`) |
| combined, end pull 5/10/20 N (`try2`) | 0 | at 10 N the end yields plastically (0.066 J by 20 N); at 20 N **the half hitch capsizes**: the end pulls through the nip, leaving only wraps. Monitor stop at 20 N hold: anchor pressed 0.630 mm into the frame |

Also run, then renamed `*_STRESSFREE_mislabelled`: two "elastic" runs that actually started stress-free. They behaved like the plastic runs, because nothing yielded at 5 N.

**Conclusions from the ablation:**
- A is what makes a physically valid start possible.
- B is what makes retention good: slip at 5 N is 0.26 mm vs 4.3 mm.
- C is not needed.

### Final run `combined_final5N` (tighten 5 N, hold 5 N): full protocol completed
- **Settle 1 s:** crossings exact (T− A− A+ T+).
- **Tighten 5 N:** peak string-string force 4.95 N, overlap 0.091 mm; frame overlap 0.218 mm; peak elastic moment 0.028 N·m (below M_p, no yielding).
- **Release + 1 s:** the knot stays seated (one extra over-anchor crossing from seating).
- **5 N on the standing part (clamp released) for 1 s:** slip through the hole 0.26 mm; crossings exact; frame overlap 0.527 mm, the highest of the run, at the tail's hole mouth.
- **Unload + 2 s watch:** the knot stays on the anchor (wrap and nip crossings present) but loosens.
  - The standing part creeps 1.2–1.6 mm back out of the now-unclamped hole.
  - Extra crossings appear and disappear as the loose loop shifts.
  - The 300 mm free tail never comes fully to rest (40–110 mm/s).
- No NaN, no robot contact; plastic work 0.
- Runtime 146 s with recording; the other runs took 2–22 s each.

### Classification
**Half hitch with the refined model (A+B): retained at 5 N; INCONCLUSIVE for a full PASS.**
1. Holding loads of 10–20 N could not be tested. The tensioned string bending over the sharp edge of the collision mesh at its own hole mouth (the racket model has no grommet) exceeds 0.625 mm. The contact compliance is about 0.065 mm/N per contact, i.e. roughly 10 N per contact. This is a contact-geometry/resolution limit, not knot slip.
2. After unloading, the knot loosens and its crossings rearrange, and the free tail never settles in the watch window.
3. One geometry and one knot only. A single half hitch also capsizes under a 20 N end pull, which is real half-hitch behaviour and why tennis uses double half hitch or Parnell knots.

**Parnell: not attempted.** The task makes it conditional on the half hitch passing.

**Phase 2 (single-Panda planner study): not started.**

### Video
`research_videos/knot_physics_refined/knot_combined_final5N.mp4` (12.8 s, 1280×480, 0.5× speed, two views). Diagnostic only: labelled ASSISTED INITIALIZATION / refined experimental model, NOT robot-tied. It shows seating, release, the 5 N hold and the loosening after unload.

### Recommended next step (each isolated and bounded)
1. Add a **rounded grommet lip at the tie-off hole mouths**: scene-only experimental geometry, matching the grommets on the real racket. This lets the 10–20 N holding loads be tested within the 0.625 mm limit. Alternatively, approve a review of that limit for string-on-grommet contact.
2. Then test the **double half hitch and the Parnell** with the A+B model, same protocol.
3. Only after that, the Phase-2 planner study.
4. σ_y and the loss factor are estimates; a bend test on the actual string would pin both down.

## EXPERIMENTAL: tie-off grommet + knot validation (2026-11-27, `experimental/knot_physics_refined/`): half hitch, double half hitch and Parnell all held 20 N; single Panda NOT feasible (planner)

**ASSISTED INITIALIZATION:** every knot here was placed by hand for physics validation only; the Panda did nothing.

**Baseline protection:** the 687-file SHA-256 manifest was verified before and after (OK). The grommet is added in memory to the racket body, scene-only; the racket mesh and hole data are unchanged. Main checkpoints and all existing videos are untouched; the new video has a new name.

### 1. Grommet (`kpr_grommet.py`)
- **Measured:** C15+y is a 4.0 × 4.0 mm square channel, 9.51 mm long, axis 19° off the outer-surface normal, with sharp mesh edges at both ends.
- **Estimated** (typical tennis grommet; no measurement of this racket's grommets available):
  - bore Ø2.2 mm, wall 0.9 mm (OD 4.0 mm, a snug fit in the channel);
  - outer head: a torus lying flat on the surface, entrance radius 0.7 mm, 1.52 mm proud;
  - inner exit rounded to 0.45 mm.
- **Construction:** 48 capsules (12 barrel staves that overlap into a closed tube, 20 head chords, 16 exit chords). Fixed to the racket body, so no contact with the frame and it moves with it.
- **Material:** nylon-type plastic (estimate). Contact uses the project's validated string contact parameters through priority 1 (the Setting-A convention), i.e. a hard plastic surface; friction 0.25 (estimate).
- **Frame contact for comparison:** solref 0.02 averaged with the string's 0.002 gives 0.011, about 30× softer. This is why the bare sharp mouth gave 0.924 mm at 10 N.

### 2. Geometry and contact checks (`kpr_grommet_check.py`, `results/grommet_check.json`)
- Grommet vs frame: 0.0 mm (seated, no overlap). Grommet vs machine and Panda: ≥ 10 mm. Anchor vs grommet: ≥ 10 mm.
- At t0: tail vs grommet 0.14 mm, tail vs frame 1.04 mm, no overlap.
- **During all runs:** the string loads the grommet (peak 25.8–34.5 N, overlap ≤ 0.232 mm). Frame overlap stayed ≤ 0.231 mm, and none was at the old sharp mouth edge. The 0.625 mm limit was unchanged and never reached.

### 3. Knots
Same model throughout: plastic hinge M_p 0.0358 N·m, 1.5 mm pieces in the knot region, baseline damping, friction, mass, time step and per-step monitor. Same protocol: settle 1 s; seat with a 5 N end pull; release; clamp off; hold 5 → 10 → 20 N on the standing part; unload; 2 s watch.

**Knot designs:**
- **Half hitch:** the standing part S goes under the anchor; one 360° wrap; the end crosses over S, so S pinches it against the anchor.
- **Double half hitch:** that hitch, then a second identical hitch on the hole side, tied with the end.
- **Parnell, as defined here** from the usual description "under the anchor, back over itself, under again, back through both loops": wrap 1 = the half hitch; wrap 2 on the hole side, wound toward the hole; the end then runs back through both loops, over its own incoming leg and over S, so both standing strands pinch it against the anchor. Treat this construction as one reasonable reading of the Parnell, not an authoritative definition.

The crossings below are measured on the **knot core** (`kpr_core_analysis.py`): the tail from the grommet mouth to 4 pieces past the last designed crossing. The 250 mm free end swings across the knot in projection and is excluded.

| | Half hitch (`combined_g_hh1`) | Double half hitch (`dhh_g_2`) | Parnell (`parnell_g_1`) |
|---|---|---|---|
| Core crossings (design) | 4 | 8 | 10 |
| After settle | match | match | match |
| Under the 5 N end pull | nip lifted (end pulled), wraps intact | match | final nip lifted, wraps intact |
| After release | match | match | transient extra crossing |
| **Under 20 N hold** | **match** | **match** | **match** |
| **After unload + 2 s** | **match** | **match** | **match** |
| Draw-in through the grommet at 5 / 10 / 20 N | 1.28 / 1.55 / 2.36 mm | 1.28 / 1.41 / 2.55 mm | 1.27 / 1.41 / 3.08 mm |
| Residual after unload (clamp released) | 0.60 mm | 1.14 mm | 2.15 mm |
| Core speed at the end | 2.7 mm/s | 10.2 mm/s | 2.4 mm/s |
| Free-end speed at the end | 140 mm/s | 419 mm/s | 331 mm/s |
| Peak grommet contact / overlap | 25.8 N / 0.221 mm | 27.7 N / 0.232 mm | 34.5 N / 0.220 mm |
| Peak string-string force / overlap | 4.9 N / 0.094 mm | 4.8 N / 0.089 mm | 5.0 N / 0.100 mm |
| Peak frame overlap | 0.170 mm | 0.231 mm | 0.168 mm |
| Plastic work / max new permanent bend | 0.005 J / 7.6° | 0.009 J / 13.6° | 0.018 J / 29.4° |
| Numerics | no NaN, no robot contact | same | same |

- **Draw-in** is the knot seating: more string pulled into the grommet as the load rises. It does not grow during a hold.
- **"Residual"** is measured with the clamp released and nothing loading the standing part, the strictest case; in a racket the string tension stays on it.
- **Runtimes:** 47–61 s per run. Video run 250 s.

**Classification:**
- **Knot core:** PASS for all three knots at 5, 10 and 20 N within this test. Topology was retained under load and after unloading, with no limit exceeded and no instability.
- **Most consistent:** the double half hitch (core matched at every stage).
- **Parnell:** most draw-in and residual slip, and most plastic work.
- **Caveats:**
  - one geometry per knot, hand-placed;
  - σ_y, the grommet dimensions and the friction are estimates;
  - the free end never settles. The core is quiet, but with the baseline damping the 250 mm free tail keeps swinging at 140–420 mm/s.

**Video:** `research_videos/knot_physics_refined/knot_dhh_g_video.mp4` (18 s, 1280×480, 0.5× speed). Double half hitch: settle, 5 N seating, release, 5/10/20 N hold, unload, watch. Labelled ASSISTED INITIALIZATION, not robot-tied.

### 4. Single-Panda feasibility: planner only (`kpr_panda_plan.py`, `results/panda_plan*.json`)
- **Method:**
  - IK (pad site) plus full arm and hand collision, in the knot physics model with the racket at 270°, the machine at its keyframe, the grommet and the anchor in place;
  - slim V-groove fingers;
  - approach sampled every 15° around the held string, leads 40/60/80 mm.
- **Passage tested:** the only confined one in these knots, the tail going **under the anchor** (between the anchor and the frame/grommet). The over-the-top wraps and the crossings over S are laid in free space when the knot is loose.

| Step | +x site (C15+y) | Robot-side site (C15-y, mirrored) |
|---|---|---|
| Poke down from above, 40 mm lead (held lead ≥ 1.1 mm from the frame) | feasible at both hitches (horizontal approach from outside) | feasible at both hitches |
| Retrieve the poked tip below the string plane (tip 12 / 18 / 25 mm past the anchor) | **blocked** at both hitches | **blocked** at both hitches |
| Poke up from below (40/60/80 mm leads) | blocked | blocked |
| Regrasp above the plane after an upward poke | possible only at hitch 1, 25 mm | blocked |

**Missing capability:** retrieving (regrasping) a tip that has just passed under the anchor, just below the frame's edge. The fingers, hand and arm collide with the lower edge of the frame, the TF7000 side, head and throat pads, the chassis and the string tray. Every hitch needs this once (the DHH and Parnell twice), so **one Panda with the current fingers cannot form these knots at either site.**
- TF7000 clamps cannot help: they cannot reach outside the frame.
- Not evaluated (needs physics): springback of the released tip after the poke. Earlier elastic experiments lost the tip; the plastic model should reduce it.

**What would address it (not implemented; needs approval):**
1. **Most direct:** longer, slimmer fingertip extensions (tweezer-like, ≥ 40 mm), so the fingertips reach a few mm below the frame edge while the hand stays outside. This mirrors the pliers or awl a human stringer uses.
2. A second Panda would only help if it can reach under the frame edge. Its hand meets the same pads and tray, so it is not obviously better. A planner check is needed before considering it.
3. An awl-like tool held by the Panda to lift the anchor wider does not remove the regrasp below the plane.

### 5. Remaining blockers and next step
1. **Robot:** the below-plane regrasp; option 1 above is the smallest change. Next: a planner-only check of fingertip-extension lengths. With approval, a physics test of the poke, release and springback with the refined string.
2. **Physics realism:** the undamped free tail; σ_y and the grommet values are estimates (a bend test and the racket's actual grommet dimensions would fix them); more than one geometry per knot.
3. **Parnell:** the definition used here should be checked against a stringing reference.

## EXPERIMENTAL: single-Panda tip recovery with the existing gripper (2026-11-27, `experimental/knot_tip_recovery/`): push-through and regrasp reachable at the robot-side site, but the released tip springs back out of the passage. No robotic knot.

**Scope.**
- One Panda, existing slim V-groove fingertips.
- Refined string model (plastic hinges, 1.5 mm pieces in the knot region) and experimental grommet, both reused read-only from `knot_physics_refined/`.
- Setting A on the finger geoms, 0.5 ms time step, noslip 10.
- Per-step monitor:
  - string-string, string-frame, string-grommet and string-machine overlap: limit 0.625 mm;
  - NaN;
  - robot contact with frame or machine;
  - robot on the anchor: limit 1 N;
  - open hand on the tail: limit 1 N;
  - grip slip: limit 1 mm.
- **Not used:** no new hardware, no clamps outside the frame, no limit changes.
- **Baseline:** the 687-file SHA-256 manifest was re-verified after the work (OK). `final_mains_demo.mp4` and all checkpoints are untouched.

**ASSISTED INITIALIZATION:** the tail leaves the grommet and stands in a stress-free loop whose last part hangs straight down above the passage, between the Panda's open fingers. Everything after that (close, push, bend, release, retreat, regrasp, pull) is the robot.

### 1. Planner (`ktr_probe.py`, `ktr_diag.py`, `ktr_reach.py`, `ktr_plan.py`; `results/plan_minus_*.json`)
**Geometry below the passage (`ktr_probe.py`).**
- The frame wall at the tie-off is flat, from V = −11 to +11 mm.
- Below V ≈ −45 mm there is no solid within 30 mm of the push line.
- So a longer push does put the tip in open space below the frame.

**+x site (C15+y).** No collision-free open-finger pose at a regrasp point 50 or 90 mm below the anchor, for any approach. The Panda base is on the other side of the racket (W −389 mm, V −550 mm), so links 3–6 hit the racket or TF7000 for every approach. A longer push does not help here.

**Robot-side site (C15−y, base W +177 mm).** Regrasp poses exist once the pad is at least 30 mm below the anchor. Earlier, at 4–17 mm, they were blocked by the frame edge.

**Reach map (`ktr_reach.py`).** The hand can hold the string (string radial from the passage, string line clear of solids) over V = +60 … −160 mm and W = 0 … 250 mm outside the frame.

**Full planned sequences** (string modelled as its straight line):
1. Push.
2. Optional 40° bend over the anchor.
3. Release and retreat.
4. Transfer, approach and regrasp.
5. Pull 200 mm down and out.
6. Release and regrasp 80 mm from the passage.
7. Wrap round the outside of the anchor (radius 80 mm).
8. Cross over S and tighten.

| Push depth (tip below anchor) | Bend before release | Planner result | Lead held | Min robot–frame/machine clearance |
|---|---|---|---|---|
| 45 mm | none | **feasible** (regrasp 10 mm above tip) | 75 mm | 5.5 mm (hand – throat, at regrasp) |
| 60 mm | none | **feasible** (regrasp 10 / 20 mm) | 90 mm | 17.2 / 10.5 mm |
| 45 mm | 40° | blocked (transfer to regrasp: links on tray/pedestal) | – | – |
| 60 mm | 40° | **feasible** | 100 mm | 20.4 mm (behind 10) / 10.5 mm (behind 20) |
| 45 / 60 / 80 mm | 100° | blocked: swing ≥ 80° → link 6 on TF7000 housing; 35–40° self-collision on some branches | – | – |

Min robot-to-anchor clearance in the feasible plans: ≥ 26.9 mm.

### 2. Physics (`ktr_run.py`, logs `results/run_*.json`, screenshots `results/robot_hh_*.png`)

| Run | What | Result |
|---|---|---|
| `_t1` | grasp; push 45 mm; release; retreat | grasp 39.7 / 37.9 N; **push OK** (tip at V −44.8 mm, topology A−, slip 0.002 mm, string on hand 0.56 N). **Release: the tip sprang back ~60 mm**, out of the passage; stop when the open hand was pressed 3.07 N by the moving string |
| `_k1`–`_k4` | bend the lead over the anchor before the release | k1: translating the pad pulled 25 mm back up the slot; k2: orientation bug (hand x flipped, fixed); k3/k4: no continuous IK, joint 4 at −2.96 rad (limit −3.07). Led to planning the bend inside the push (40° rows above) |
| `_k5` | 40°-bend plan: push 60 mm; bend 40° over the anchor; release | **push OK** (tip at V −59.9 mm, slip 0.004 mm); bend OK (string on hand 0.87 N, frame overlap 0.059 mm). The bend stayed **elastic** (peak moment 0.0185 N·m = 0.52 M_p, plastic work 0). **Release: springback 60.7 mm**; the tip went back to V −3.6 mm, outside the passage (topology empty). Stop: not recoverable. Peak frame overlap 0.457 mm, during the recoil |

**Why it springs back.** Pushing 60 mm through the slot takes 60 mm out of the closed loop between the grommet and the hand. With a stiff string this bows the loop elastically (moments up to 0.48 M_p, no yield). Once the fingers open, that 0.4–0.9 N recoil pulls the tail back up through the slot within about 1 s. Nothing in the existing geometry resists it:
- the slot is a loose 2.1 mm gap with essentially no normal force;
- a bend under 90° just lifts off the anchor;
- a ≥ 80° hook (which would have to slide plastically to move) is out of reach for the arm.

**Diagnostic only** (`_diag_setloop`, `_diag_setloop2`). This is a counterfactual, NOT a robot action and NOT a result. From the `_k5` push checkpoint, the tail's rest shape was set to its pushed shape just before release, removing the loop recoil (0.0162 N·m of elastic moment). It shows what holds once springback is removed:
- **Release:** the tip stays (1.6 mm motion).
- **Regrasp below the frame works in physics:** 30 / 30 N, pad 0.57 mm from the target string point, no contact over limits.
- **Pull-through works:** 200 mm down and out, S loop 249 → 95 mm, pull 1.15 N, slip 0.034 mm, frame overlap 0.375 mm.
- **The next release (to shorten the grasp) recoils again:** the tail struck the frame's lower edge at 0.646 mm overlap (stop).

So every single-gripper release of the bent, elastic tail recoils, not only the first one.

### 3. Deliverables
1. **Maximum push-through:** 60 mm below the anchor (49 mm below the frame's lower edge), verified in planner and physics. Deeper pushes were not tested; the reach map suggests they are reachable, but they do not change the outcome.
2. **Best tip emergence:** robot-side site (C15−y), U −0.6 mm, W −1.65 mm (in the slot plane), V −60 mm.
3. **Minimum Panda-to-frame clearance:** 5.5 mm in the planned sequences (hand to throat, at the regrasp; 10.5–20 mm in the 60 mm plans).
4. **Release and regrasp:**
   - Release: **fails**, springback 60.7 mm out of the passage.
   - Regrasp: reachable (planner); works in physics only in the no-recoil diagnostic.
5. **Knot stages completed:** none robotically. The under-anchor passage was achieved while held (topology A−) and lost at release.
6. **Forces etc.:**
   - grip 37–41 N per finger;
   - string on hand 0.44 N after the push, 0.87 N after the bend;
   - slip ≤ 0.004 mm;
   - frame overlap ≤ 0.457 mm (0.646 mm only in the diagnostic, which was stopped);
   - grommet ≤ 0.044 mm, string-string ≤ 0.199 mm;
   - robot on anchor 0 N;
   - plastic work 0.
7. **Checkpoints** (`checkpoints/knot_tip_recovery/`):
   - `robot_hh_t1_after_R0/R1`, `robot_hh_k5_after_R0/R1`;
   - `*_at_stop`;
   - diagnostic `robot_hh_diag_setloop*` (labelled counterfactual).
8. **Runtime:** physics 65 s (`_t1`), 115 s (`_k5`), 81 + 132 s (diagnostic); planner 50–300 s per run.

**No MP4:** no knot succeeded. Nothing existing was overwritten.

### 4. Missing capability and comparison
**Missing capability:** holding the pushed tail in place while the single gripper changes sides. The string's elastic recoil, 0.4–0.9 N along the string, has to be resisted at some point that is not the hand, at every grasp change.

- **Slimmer or longer fingertips:** **do not solve it.** The regrasp region is already reachable at the robot-side site with the existing fingers; the failure is the release, which any single gripper must do.
- **A second Panda (or any second holding point):** **would remove this blocker.**
  - One hand keeps the lead after the push while the other regrasps below. The regrasp region at C15−y is reachable from the existing Panda's side; a second arm must reach either the push pose above or the regrasp pose below.
  - The diagnostic shows that, without recoil, the regrasp and pull-through work in physics.
  - Every later grasp change (after the pull-through, around the wrap) needs the same handover.
- **Not tried, and needs approval or a new physical assumption:**
  - a plastically pre-formed tail loop (the robot creasing the tail to the release shape, a manipulation not demonstrated);
  - a passive retainer or clip (new hardware).

**Next step (needs approval):** a planner-only two-Panda handover study at C15−y. Check the second arm's base placement and reach for (a) holding the pushed lead above the anchor and (b) regrasping 10–50 mm above the tip below the frame. Then a guarded physics handover with the refined string.

## EXPERIMENTAL: real Parnell knot with one Panda, human stringer method (2026-11-27). Planner and analysis only: no feasible sequence with the current model. No physics run, no MP4.

### 1. Verified human Parnell procedure
The written source is Stringerbud (https://help.stringerbud.com/extra/parnell). "Standing end" means the string coming from the work; the anchor is the fixed outside string.
1. **Hitch 1:** "go over and across the main, return under and through the loop, cinch down to a small loop, **not tight**."
2. **Wrap 2:** "Go behind the anchor and across, return up **through your loosely cinched first loop**. Keep this second loop large."
3. **Tighten the standing end:** "Hold the loose end in one hand (so you don't lose it), and take the large loop and pull up on the standing end." Then cinch further "with successive tugs, up and down the anchor string."
4. **Tighten the end:** "pull the loose end tight", then trim to about 3 mm.

Supporting sources:
- Talk Tennis thread (https://tt.tennis-warehouse.com/index.php?threads/parnell-knot.751797/):
  - the end goes "over the anchor string again, under the anchor string again, and through both the first and second loops before you tighten the first loop";
  - "the important loop to go through with the end of the string is the first loop you make."
- Racket Surgery, Wilson pro knot (https://www.theracketsurgery.com/blog/4-wilson-pro-knot), for the tightening practice:
  - pull the first loop taut toward the frame;
  - finish with a **starting clamp** on the loose end, "only pull towards frame";
  - "never use your machine to pull knots."
- Background (origin, Wimbledon knot, protects the anchor):
  - https://www.head.com/tennis/how-tos/how-to-string-a-tennis-racquet (returned 429 on fetch, so only the search snippet was used);
  - https://tennis-lessons.wonderhowto.com/how-to/tie-parnell-knot-for-stringing-your-tennis-racket-244003 (video only).
- **Not verified:**
  - The professional videos (Tennis Warehouse, Talk Tennis embeds) could not be read, only their text.
  - No written source gives the direction of each pass (toward or away from the hole), or says whether pliers are used.
  - The Stringforum thread URL redirects to an unrelated page.

**Parnell vs double half hitch.**
- In the double half hitch, the second hitch's end passes through its own (second) loop, and each hitch is tightened in turn.
- In the Parnell, the end of wrap 2 goes back through the first loop, which was deliberately left loose. The standing end is drawn up through the large loop before the end is pulled.
- Per the forum, leaving the first loop to be tightened last is what forms the buffer that protects the anchor.

**Earlier simulated Parnell (`kpr_scene.parnell_wp`).**
- Its topology agrees: hitch 1, wrap 2 on the hole side, then the end back through both loops.
- It was hand-initialised already tight, so it does not show the procedure: loose first loop, large second loop, standing end drawn first.

### 2. Exact topology at the tie-off (knot frame: U along the anchor, V up, W out of the frame)
**Hoops the end must pass.** The anchor's outside span (C16 to C17, 15.6 mm) is fixed to the frame at both ends, so the anchor and the frame form a closed hoop.

| Pass | Through what | Hoop type |
|---|---|---|
| P1 | under the anchor (the hitch's "return under") | anchor–frame |
| P2 | through loop 1, between the standing part S and the anchor | closed, through the anchor–frame hoop |
| P3 | "behind the anchor" for wrap 2 | anchor–frame |
| P4 | back up through loop 1 (and loop 2) | closed |

P1+P2 and P3+P4 can each be done as one motion, but each motion crosses a closed hoop.

**Topological constraint for one gripper.**
- A gripper that never lets go cannot carry its grasp point through a closed hoop: its fingers and arm would have to pass through the 1–2 mm gap.
- So each hoop crossing needs: push the tip through, release, regrasp beyond, pull.
- The Parnell therefore needs at least **2 release–regrasp handovers** (P1/P2 and P3/P4). In practice it needs 3–4, because the pull-through (about 200 mm) and the wrap need shorter grasps, as found in the tip-recovery work.

### 3. Translating the human technique to one Panda
**What the human hand does.** The human keeps the loose end in one hand at every handover, and the other hand (or pliers) takes it beyond the hoop. No written source describes a one-handed Parnell.

**What could hold the string at each release.** Each candidate was checked against the existing evidence:

| Mechanism | Holds the end at a release? | Evidence |
|---|---|---|
| Free tip left in the anchor–frame gap | **No** | Physics (`knot_tip_recovery` `_t1`, `_k5`): springback of 60 mm within 1 s; the pushed loop recoils at 0.4–0.9 N |
| Bending the lead over the anchor before the release | **No** | A 40° bend stays elastic (0.52 M_p); a bend of 80° or more is unreachable (link6 on the TF7000 housing) |
| Friction between existing tail segments (loop 1 nip) | **Not before loop 1 exists.** Loop 1 only exists after P1/P2, which already needs a handover. At P3/P4 the procedure keeps loop 1 loose, so it gives no nip | Topology |
| Standing-string tension | **No.** The tension acts on S (grommet to TF7000 clamp), not on the free end, so it cannot stop the end's recoil | Model |
| Wrist reorientation while held, a different order, a different site | **No.** None of these changes the hoop count. C15+y regrasp is unreachable (base on the far side); C15−y is reachable but has the same release | Planner (`ktr_diag`, `ktr_reach`) |
| **Pinch under a tensioned anchor** (the real anchor lies on the grommet at full string tension) | **Probably yes, but NOT in the current model** | See below |

**The pinch under a tensioned anchor.**
- In the current experimental model the anchor is welded stress-free with a 3.5 mm standoff. That leaves a loose 2.1 mm gap with about 0 N normal force.
- Estimate, assuming T ≈ 220 N (no project value found), a 15.6 mm span and a 1.25 mm string at mid-span:
  - lift angle ≈ 1.25 / 7.8 = 0.16 rad, so the normal force is about 2Tθ ≈ 70 N;
  - holding friction (μ 0.1–0.2 at each of two contacts) ≈ 10–25 N, well above the 0.9 N recoil.
- **But wedging the tip in costs about as much force or more.** Buckling of the free stub is about π²EI/(4L²) = 12 N at 10 mm and 47 N at 5 mm.
- So, as human stringers do, the gap must be opened with an **awl**, or the tip must be cut sharp and pushed with a very short stub.
- Pulling 200 mm through the pinch then needs about 10–25 N. Whether the 30 N V-groove grip holds that axially (slip limit 1 mm) is unverified.

### 4. Feasibility of every grasp, release and regrasp, with the current model and the existing gripper (C15−y)

| Step | Feasibility | Basis |
|---|---|---|
| G0: grasp the tail 30–100 mm from the tip | OK | Physics: grip 37–41 N |
| P1: push under the anchor (60 mm) | OK | Physics: slip 0.004 mm |
| P1: release | **FAILS: springback 60.7 mm** | Physics `_k5` |
| P1: regrasp below the frame | Reachable (clearance ≥ 5.5 mm); works in physics only in the no-recoil counterfactual | Planner, diagnostic |
| Pull-through 200 mm | OK (1.15 N) in the counterfactual | Diagnostic |
| Release to shorten the grasp | **FAILS: recoil, frame overlap 0.646 mm** | Diagnostic |
| P2/P3/P4 and wrap 2 | Not reachable without passing the failing releases | – |
| Tightening: pull up the large loop, then the loose end toward the frame | Pulling the large loop is plausible (it lies in open space); not planned further | – |

**Exact blocking step:** the first release after P1, and every later handover. Nothing in the modelled geometry holds the free end against its elastic recoil.

**Physics was not attempted.** Physics runs only if the complete manipulation is plausible, and this failure is already established (`knot_tip_recovery`).

### 5. Comparison at planner level (nothing implemented)
- **A. A single-Panda technique using existing contact and tension.**
  - The only candidate is the tensioned-anchor pinch.
  - It is realistic for a real racket, but the experimental anchor does not model it, so it is unvalidated.
  - Entry may need an awl (see B).
  - It needs about 3–4 pinch-held handovers at C15−y, each of them a push, release, regrasp and pull already shown reachable.
- **B. A conventional stringing tool operated by the Panda.**
  - **Pliers** do not remove the release: they are still one gripper.
  - An **awl** opens the pinch for entry. With one arm, though, the awl must be left wedged under the anchor (held by the pinch) while the gripper switches back to the string. That is a tool change on one hand, i.e. new tooling, and needs approval.
  - A **starting clamp** applied by the Panda to the tail as a temporary holder would remove the recoil. But it is a second holding point, effectively a retainer, and is not allowed without approval.
- **C. A different single-gripper design.**
  - Only a gripper with two independent holding points (an in-hand regrasp finger) avoids the release. That is functionally a second hand in one tool.
  - Slimmer or longer fingers do not help, because reach is not the blocker.

### 6. Recommended simplest realistic next step
Needs approval: it changes the experimental anchor's boundary condition, though no baseline files.

A string-only model check in an isolated copy, with no robot:
1. Pretension the anchor (for example 220 N, or the project's main tension) and seat it on the grommet without the 2.1 mm gap.
2. Measure (a) the force to wedge a cut tip under it, against the buckling limits, and (b) the holding force on a poked tail, against the 0.9 N recoil.
3. Only if both are acceptable, re-plan the pinch-held Parnell at C15−y.

### 7. Runtime and paths
- **Runtime:** web research and analysis only, plus one geometry query (anchor span 15.6 mm on both sides).
- **No new code, checkpoints, physics runs or videos.**
- Evidence reused: `experimental/knot_tip_recovery/results/` and `experimental/knot_physics_refined/kpr_scene.py`.

## EXPERIMENTAL: tensioned-anchor pinch for a single-Panda Parnell (2026-11-27, `experimental/knot_anchor_pinch/`). Phase A (string only): FAIL. Phase B not started. No video.

### Setup (isolated; earlier code only read)
- **Code:** `kap_model.py` and `kap_phaseA.py`. The string model, plasticity, contact and friction parameters, the 0.5 ms time step and the per-step monitor (0.625 mm overlap, NaN, robot contact) are all unchanged from `knot_physics_refined`.
- **Site:** robot-side tie-off. The tail runs through C15−y; the anchor is the outside span C16−y → C17−y (15.6 mm).
- **Anchor holes:** the same estimated experimental grommet (`kpr_grommet.add`, unchanged) is added at C16−y and C17−y. Without it, a tensioned anchor would bend over the bare, sharp mesh edge.
- **Anchor tension:** both inner legs are pulled into the bed along their hole axes with a constant force T_bed (the two bed strings), ramped in steps. The anchor slides and seats itself; it is not welded.
- **Tension values.** The Wilson Blade 98 16x19 recommended range is 50–60 lb (22–27 kg), per Tennis Warehouse and Merchant of Tennis.
  - **245 N** = 55 lb, mid-range. The measured span tension was 223–229 N, after friction at the grommet bends.
  - **155 N** = 50 lb with about 30% loss, a low-end case.
- **Test actuator (diagnostic only, not a robot):** a mocap body welded to one tail piece as a grasp stand-in.
  - Push strokes of 20 mm at 10 mm/s, re-grasping 20 mm higher after each stroke. Each re-grasp is a release, so it doubles as a retention check.
  - Lowest grasp point **27 mm above the anchor**, which is Panda-relevant: the planner's minimum hand–anchor clearance in the feasible push plans was 26.9 mm. An optimistic 12 mm grasp was also run.
  - The tail is otherwise free. The Panda is parked at least 50 mm away.

**Assumption that matters.** No grommet-strip measurement exists for this racket. Real strips carry the anchor between the barrels. Three strip geometries were therefore tested:

| Geometry | What is under the anchor span | Gap at the passage (string 1.25 mm) |
|---|---|---|
| **H** (as modelled) | grommet heads only; frame wall underneath | 1.68 mm |
| **S** | flush strip; the anchor rests on it | 0 mm |
| **M** | strip set so the anchor stands 1.06 mm above it | 1.06 mm (0.19 mm interference) |

### Results

| Run | Tension | Geometry | A1: anchor seat | A2: insertion (actuator) | A3: retention | A4: pull-through |
|---|---|---|---|---|---|---|
| `_T245h` | 245 N | H | span 223 N, 725 N on grommets, grommet overlap 0.083 mm, plastic rotation 9° | stroke 1: tip under the anchor at **0.61 N** (no pinch) | **springback 34.9 mm** on release; no contact hold (0.45 N on the anchor) | – |
| `_T245s27` | 245 N | S | span 229 N | **no entry**: round tip butts against the anchor flank (both strings rest on the same surface, so contact is head-on), 25.4 N cap | – | – |
| `_T245s12` | 245 N | S | as above | **no entry at 62.9 N**, even with a 15 mm stub | – | – |
| `_T245m27` | 245 N | M | span 223 N | stroke 1: **entered the nip at 12.5 N** (tip V −0.15 mm, 36.6 N normal on the anchor). Stroke 2: **stub buckled at 6.2 N** (3 mm lateral) | springback 0.05 / 0.14 mm after the two releases | – |
| `_T245m12` | 245 N | M | span 223 N | stroke 1 entered at 14.1 N. Stroke 2: the push dragged the anchor into the C17 grommet barrel, **0.692 mm overlap (stop)** | 0.02 mm | – |
| `_T245m27r` | 245 N | M | from `_T245m27` | – | 2 s watch: **0.01 mm**. Normal force 38 N on the anchor and 38.5 N on the strip. Extra pull-back to slip 1 mm: **4.5 N** | actuator on the tip piece, pulled forward: **24.6 N mean, 30.5 N peak (cap)** for only 4.2 mm |
| `_T155m27`(b) | 155 N | M | **stopped while tensioning**: anchor 0.630 / 0.722 mm into the C17 grommet head (0.4 s and 1.2 s ramps; one retry) | – | – | – |

String-string overlap ≤ 0.155 mm and frame overlap 0 throughout, apart from the stops listed.

### Interpretation
**One friction drives both retention and insertion.** The normal force that holds the tail against the 0.44–0.87 N recoil resists insertion and pull-through in the same way. The pinch therefore has to fall in a narrow window.
- **Too loose (H):** the tensioned anchor seats on the grommet heads 1.68 mm off the frame, wider than the string. There is no pinch, and the tail springs back as before.
- **Too tight (S):** a round 1.25 mm tip cannot get under a 1.25 mm anchor lying on the same surface. Humans lift it with an awl, or cut the tip to a point. The model's capsule tip cannot represent a cut tip, and changing the string's geometry is not allowed.
- **Intermediate (M):**
  - Retention works: 0.01 mm creep, 4.5 N extra holding force on top of the recoil.
  - But sliding the tail further under the anchor needs about 19–25 N: μ 0.25 × (38 + 38) N normal.
  - At the Panda-relevant grasp the stub buckles at 6 N. Euler for a 27 mm clamped–pinned stub is about 13 N.
  - With an optimistic 12 mm grasp, the push drags the anchor into its grommet past the 0.625 mm limit.
  - Pulling through needs at least 25–30 N. The V-groove grip (37–41 N per finger, friction 0.25) holds only about 20–30 N axially, and a pull-through is about 200 mm.
- **The working window is too small to trust.** By estimate, retention ≥ 0.87 N and insertion ≤ the 13 N buckling limit need an interference of about 0.03–0.4 mm along the whole 45–60 mm passage.
  - That depends on an unmeasured strip height.
  - It is at the scale of the contact resolution (grommet overlaps 0.08–0.17 mm).
  - The tested M point, at 0.19 mm, already fails insertion.

**Classification: FAIL.**
- In no tested Panda-relevant condition could the tail be inserted 45–60 mm safely: no pinch (H), no entry (S), buckling or anchor-grommet overlap (M).
- The pinch that retains the tail (M) blocks controlled pull-through within the grip's capacity.
- 155 N is INCONCLUSIVE: the anchor would not seat within the grommet-head contact limit, a contact-representation limit of the estimated head torus.

**Phase B was not started (rule).** No robot motion, no knot stages, no video. Nothing existing was changed. The baseline manifest was re-verified: 687 files, 0 mismatches.

### Deliverables
1. **Tensions tested:** 245 N (span 223–229 N); 155 N (did not seat, inconclusive).
2. **Gap and contact:**
   - H: 1.43–1.68 mm gap, 725 N on the grommets, 0 N on the frame.
   - S: 0 mm.
   - M: 1.06 mm.
3. **Insertion:**
   - H: 0.6 N.
   - S: no entry up to 63 N.
   - M: 12.5–14 N to enter the nip. Further sliding needs more than 6 N (buckled at the 27 mm grasp), and with a 12 mm grasp the anchor reached 0.692 mm into the C17 barrel.
4. **Retention and springback:**
   - H: 34.9 mm springback.
   - M: 0.01–0.14 mm creep, 4.5 N extra pull-back to slip.
5. **Extraction:** M: at least 25–30 N forward (30.5 N cap after 4.2 mm).
6. **Natural pinch:** it forms only in the estimated geometries S and M, and nowhere is it usable.
7. **Single-Panda exploitation:** no. Phase B was not started.
8. **Knot stages completed:** none.
9. **Forces, slip, penetration, stability:**
   - Grommet overlap ≤ 0.171 mm except at the two stops (0.692 mm in `_T245m12`, 0.722 mm in `_T155m27b`).
   - String-string overlap ≤ 0.155 mm; frame overlap 0.
   - No NaN.
10. **Paths and runtime:**
    - Checkpoints: `checkpoints/knot_anchor_pinch/pinch_<tag>_{after_A1,after_A3_watch,after_A3,after_A4,at_stop}.pkl`.
    - Logs and screenshots: `experimental/knot_anchor_pinch/results/phaseA_<tag>_*.json` and `pinch_<tag>_*.png`.
    - Runtime: 6–41 s per run, 9 runs.

**Remaining blocker.** Single-gripper releases need a holding point whose friction is above about 1 N but whose sliding resistance stays under about 6–13 N over the whole 45–60 mm insertion. The realistic anchor and grommet geometries do not provide that. Short of a measured strip geometry falling exactly into the 0.03–0.4 mm window, the next options are tools or grippers (needs approval):
- an awl-like lifter;
- a pointed or cut tail end;
- a gripper with a second holding point.

## EXPERIMENTAL: two-Panda tie-off at C15−y (2026-11-27, `experimental/knot_dual_panda/`). The handoff without springback is validated in physics; the pull-through is blocked. No Parnell stages were done and there is no knot video.

### Setup (isolated; shared files only read)
- **Scene (`kdp_core.py`):** the unchanged machine, racket and Panda 1 (`scene_fc.build_spec`), the experimental grommet on C15−y, and the refined string model.
  - The tail goes through C15−y. The anchor staple C16−y/C17−y is welded in the bed, as in `knot_physics_refined`.
- **Panda 2:** a robot-only copy of the same spec (Panda, slim V-groove fingers, actuators, finger tendon and coupling), flattened and attached with the prefix `p2_`.
  - Independent joints, actuators, controllers and collision geometry.
  - On its own floor pedestal (0.30 × 0.30 m box); no floating base.
  - Setting A on both hands.
- **Monitor:** the per-physics-step monitor from the earlier runs, unchanged (limits 0.625 mm overlap, 1 N open hand, 1 N on the anchor, 1 mm grip slip), plus a new Panda–Panda contact stop.
- **Planner:** IK on a string-free dual model. Every planned pose is collision-checked on the live string state, including robot–tail contacts, against the other arm's pose.
- **New primitive:** a synchronized two-arm Cartesian move (`carts2`).

### 1. Placement (planner only)

| Search | Roles | Result |
|---|---|---|
| `kdp_place.py`: 76 floor bases, Panda 1 on its single-Panda push plan | P1 pushes, P2 receives below | **0 feasible**: P1 and P2 wrists collide (both hands come horizontally from the +U/+W quadrant); TF7000 side post and pads |
| `kdp_place2.py`: P1 push pose re-planned (5 options), depth 60/80 mm; P2 pedestal 0.495, 0.70, 0.85 m; depth 120/150 mm | same | **0 feasible**: P2 meets P1's arm (link1/2/5/6; P1 stands 0.18 m outside the tie-off), the TF7000 side post and the housing |
| `kdp_place5.py`: roles swapped | **P2 pushes from above, P1 receives below** (its validated single-Panda region) | **10 of 16 feasible** |

**Selected Panda 2 base (`placement5.json`):**
- (0.35, 0.10) m, on the +x side directly across the racket from Panda 1.
- Pedestal top / link0 at 0.70 m.
- Yaw −176.9°.
- Push approach local (0.45, −0.77, −0.45): the hand above and outside, pointing about 50° down.
- Panda 1's receive approach (−0.65, 0, −0.76), 10 mm above the tip at V −60 mm.

**Planner clearances at the handoff:**
- P1–P2: 25.5 mm.
- Robot–anchor: 26.9 mm.
- P2 hand–frame: 2.0 mm. In physics the push was ended 5 mm higher (lead 95 mm), which gave 7.5 mm.

`kdp_place5.py` with the fingertips-outward constraint (Panda 2 over the racket): **0 feasible**; Panda 2's wrist lands on the frame top and the TF7000 pads.

### 2. Physics: coordinated handoff (`kdp_run.py`)

| Stage | Result |
|---|---|
| H0: Panda 2 grasps the hanging tail (assisted initialization) | 38.8 / 39.4 N |
| H1: Panda 2 pushes the tip under the anchor | tip at V −59.9 mm (topology A−); slip 0.005 mm; string on hand 0.46 N |
| H2: Panda 1 plans a live grasp below the frame, transfers, approaches, closes | 38.8 / 39.4 N, pad at V −40 mm; Panda 1 – Panda 2 clearance **31.3 mm**, robot–anchor 32.4 mm, Panda 2 hand–frame 7.5 mm |
| Panda 2 releases **only after** Panda 1's grip is verified (H3 / F3, 4 runs) | **tip moved 0.03–0.05 mm; receiver slip 0.001–0.024 mm. No springback.** |
| F3: Panda 2 regrasps the grommet-side leg 70 mm from the mouth (live plan) | 39.0 / 37.7 N (`dual_f3_after_F3`) |

**Pull-through (Panda 1 pulls the loop down through the slot): NOT achieved.** When Panda 2 lets go of the pushed lead, the elastically bowed loop (bent by the push) springs inward and toward +U. It lands on the frame's top edge at U +12…+20 mm, V +10 mm, W −4 mm. Pulling the strand around that edge then jams.

Bounded corrections tried:

| Run | Correction | Result |
|---|---|---|
| `_h1c` | taller loop (+60 mm), plain release | pulled 75 mm, then 15.5 N stop; 80 N on the frame edge (overlap 0.41 mm) |
| `_h2` | standard loop | the released loop hit the frame top edge: **0.635 mm (stop)** |
| `_h2b` | Panda 2 opens to a sliding guide (0.4 mm gap) | pulled 30 mm, then 10.7 N stop; the strand left the guide off the fingertips |
| `_h3`–`_h6` | loop pre-formed leaning 30 mm out of the frame | not runnable: the grommet-side leg (U −25) passes through Panda 2's fingers in the initial pose (stopped at t = 0) |
| `_f1`–`_f3` | loop control: release, settle, back off, regrasp the grommet-side leg, synchronized feed | release and regrasp OK; feed: **Panda 1 slip 1.75 mm** (64 N on the frame edge) |
| `_f4` | lift the loop grip outward first | 161 N on the frame edge, Panda 2 slip 3.9 mm |
| `_f5` / `_f6` | swing the held lead outward about the anchor top before release | 20° blocked (Panda 1 / Panda 2 hands); after 15° the loop still flopped onto the frame edge and Panda 2's open finger (1.33 N > 1 N) |

### 3. Status
- **Planner-feasible:** the full handoff (push, receive, release, pull path) at the selected placement.
- **Physically executed:**
  - push;
  - secure receive below the frame;
  - release with no springback;
  - controlled regrasp of the loop by the second arm.
- **Partially completed:** pull-through; at most 75 mm of the roughly 200 mm needed.
- **Not attempted (rule: no full knot before a validated handoff):** Parnell stages, tightening, the 5/10/20 N tests.
- **Forces and limits in executed stages:**
  - grip 36–43 N;
  - slip ≤ 0.024 mm through the handoff;
  - string–string overlap ≤ 0.09 mm, grommet ≤ 0.22 mm;
  - frame ≤ 0.62 mm except the 0.635 mm stop;
  - robot on anchor 0 N;
  - no Panda–Panda contact;
  - no NaN.

### 4. Remaining blocker
The tail loop between the grommet and the slot (about 250 mm, plastically set) stores elastic bending energy from the push. Once released, it is uncontrolled and drapes over the frame's top edge. With the TF7000 posts and housing, Panda 1's base 0.18 m outside the tie-off and Panda 2's pushing pose, neither arm can keep that loop off the edge while the other pulls. The limits found:
- fingertips-outward guide: wrist on the frame;
- 20° swing: hand–hand collision;
- loop lean: through Panda 2's fingers.

**Most promising next steps (not run):**
1. A shorter pre-formed loop, i.e. the tail cut closer to the length needed, so there is less stored bending and a smaller sweep.
2. A different documented initialization, with the loop already passing outside the anchor's far end, so a recoil cannot cross the frame top.
3. A tie-off site with more free space around it than C15−y next to Panda 1's base.

### 5. Future cross weaving (`kdp_cross.py`, planner only, open bed)
- **Hole feed** (open-finger pose 30 mm outside each cross hole, string along the hole axis):
  - Panda 1: C..−y 19/19, C..+y 16/19.
  - Panda 2: 19/19 on both sides.
- **Over the bed** (closed pose 20 mm above the plane, string along x): Panda 1 reaches 11 of 25 grid points, Panda 2 all 25.
- **Cooperative grip of one cross with the hands 40 mm apart over the bed:** 0 of 11; the hands collide. A wider spacing was not checked.
- The +x placement gives each arm its own side of the head. A bed handoff needs larger hand spacing or staggered approach directions.

### 6. Paths and runtime
- **Code:** `experimental/knot_dual_panda/`:
  - `kdp_core.py`, `kdp_run.py`, `kdp_place.py`, `kdp_place2.py`, `kdp_place5.py`, `kdp_cross.py`, `kdp_video.py`;
  - placement results `results/placement*.json`, `cross_feasibility.json`;
  - logs `run_*.json` and screenshots.
- **Checkpoints** (`checkpoints/knot_dual_panda/`):
  - `dual_h2_after_H0/H1/H2` (both hold after the push);
  - `dual_f3_after_F3` (Panda 1 holds the end below, Panda 2 holds the loop);
  - `dual_h1c_after_H3/H4`;
  - recorded states `states_*.pkl`.
- **Video:** `research_videos/knot_dual_panda/dual_handoff_diagnostic.mp4`, rendered afterwards from recorded states and labelled "DIAGNOSTIC (partial)". Nothing existing was overwritten.
- **Runtime:**
  - placement searches 9.5–20 min each (5 runs);
  - physics 35–280 s per run (16 runs);
  - cross check 3.7 min.
- **Baseline:** the 687-file manifest was verified before and after: 0 mismatches.

## EXPERIMENTAL: dual-Panda tie-off with the shortest free tail (2026-11-27, `experimental/knot_dual_panda/kdp_short.py`). Push, handoff and a guided pull-through are VALIDATED. No knot formed.

### 1. Tail length (planner and geometry)
The free-tail length is set by the push geometry, not chosen freely:
- Panda 2 holds the tail with the tip pointing down above the passage, so the grommet-side strand leaves its grip upward and must loop over and down to the mouth.
- The tail runs from the mouth (V 0) up to the loop top and down to the tip. The loop top is the grip height plus 40 mm (the hanging part must be straight under the fingers).
- The grip height is the tip start height (≥ 8 mm above the anchor) plus the lead.
- The lead is at least the push depth plus 30 mm. The push depth is 60 mm: at 45 mm, Panda 1's receive pose meets Panda 2's wrist (`placement_short.json`, 0 of 8).

| Tail out of the mouth | Feasible? |
|---|---|
| 200 mm / 250 mm | **infeasible**: the strand cannot reach Panda 2's grip (the loop alone needs ~190 mm) |
| **287 mm** (lead 90, tip start +8 mm) | **shortest feasible**; selected |
| ~340 mm | earlier reference run |

**Parnell material budget at 287 mm** (estimate, not executed):
- 50 mm snug standing part;
- about 40 mm loose wrap 1;
- 90 mm push stub for pass 2;
- about 40 mm wrap 2;
- about 40 mm graspable end for tightening.

That totals about 260 mm, so 287 mm is enough on paper. 250 mm would have failed this budget even if the push allowed it.

**Tie-off site:** C15−y (unchanged).

**Placement:** Panda 2 at the same base, (0.35, 0.10) m on the 0.70 m pedestal. Its push pose was re-planned with the hand on the +U side (approach (−0.24, −0.34, −0.91)):
- the released loop springs toward +U, i.e. into the guide's palm rather than off the fingertips;
- planner clearances: robot–frame 11.2 mm, robot–anchor 26.8 mm, Panda 1–Panda 2 only 4.5 mm.

### 2. Physics (run `_s1`, one continuous execution; per-step monitor)

| Stage | Result | Status |
|---|---|---|
| H0: Panda 2 grasps the tail (assisted initialization before) | 38.5 / 39.6 N | VALIDATED |
| H1: push under the anchor | tip at V −59.9 mm, topology A−, string on hand 0.51 N | VALIDATED |
| H2: Panda 1 grasps below the frame | 39.0 / 39.2 N at V −50 mm; Panda 1 – Panda 2 5.5 mm, robot–frame 10.7 mm, robot–anchor 27.3 mm | VALIDATED |
| H3: Panda 2 eases to a sliding guide only after Panda 1 holds | **tip moved 0.04 mm, Panda 1 slip 0.002 mm**; guide 1.5 / 1.0 N | VALIDATED |
| H4: Panda 1 pulls through, Panda 2 guides the loop | **strand mouth→passage 227 → 105 mm (122 mm pulled)** at ≤ 6.0 N; guide 5.5 / 5.0 N; slip ≤ 0.033 mm; frame overlap ≤ 0.29 mm | VALIDATED (partial pull-through; snug target 50 mm) |
| H5: Panda 2 opens the guide | the strand bears on the opening finger at 1.05 N (> 1 N limit) | FAILED (safety stop) |

**Bounded corrections for freeing the strand from the guide** (all from validated checkpoints):

| Run | Correction | Result |
|---|---|---|
| `_s2` | Panda 1 gives 8 mm slack before opening | guide stayed at 5.5 / 4.9 N; 1.03 N on back-off |
| `_s3` | guided pull to 86.7 mm (pull up to 9.9 N), fast back-off | guide 7–12.6 N; 1.02 N on opening |
| `_s4` / `_s5` | follow the strand with the guide to unload it | `_s4`: wrong sign, Panda 1 slip 1.03 mm. `_s5`: guide stayed at 15–21 N (the "guide" pinches the strand); on opening the strand snapped over the frame top edge (270 N peak, 0.40 mm) and hit the finger at 2.6 N |
| `_s6` | close the guide into a grip, walk the strand down in 4 mm steps with 3 N force-limited take-up | **Panda–Panda contact** (link6 / p2_link6), stopped |

**Knot:** none formed (no hitch, no Parnell, no double half hitch), so there was no tightening and no load test.

**Monitor maxima over the validated stages:**
- string–string overlap 0.084 mm;
- frame 0.29 mm;
- grommet 0.031 mm;
- grip slip 0.033 mm;
- robot on anchor 0 N;
- no Panda–Panda contact;
- no NaN.

### 3. Blocker and next steps
**Blocker.** Once the loop is pulled down to about 100 mm, the strand runs mouth → guide → slot under tension and is deflected around Panda 2's fingers right next to the frame's top edge. Opening the fingers lets it spring onto a finger (over 1 N) or over the frame edge. Walking it down while gripped brings the two wrists into contact: they are only 4.5–5.5 mm apart in this placement.

**Next steps, one each:**
1. A Panda 2 base or pose with a larger wrist gap at the handoff, then repeat the grip-and-walk (`_s6`), which removes the deflection before release.
2. Let the receiver pull at an angle that lays the strand along the frame wall before the guide opens.
3. A tie-off hole with more free space (planner first).

### 4. Paths and runtime
- **Validated checkpoints** (`checkpoints/knot_dual_panda_short/`):
  - `dual_s1_after_H0`…`H4`;
  - stage-named copies `stage_01_grasp`, `stage_02_push_under_anchor`, `stage_03_both_grip_handoff`, `stage_04_handoff_released_no_springback`, `stage_05_pull_through_partial_guided`;
  - `stage_00_initial_setup_recorded_state` (recorded qpos only);
  - `dual_s3_after_H4` (guided pull to 86.7 mm).
- **Failed states:** `*_at_stop` only.
- **Recorded states:** `states_s*.pkl`, every 33.5 ms.
- **Video: NOT YET RENDERED.** The 1920×1080 / 30 fps render (`kdp_demo_video.py`, recorded states of `_s1` only) was stopped by the system for low memory; the script now streams frames to disk. Output will be `research_videos/knot_dual_panda_short/` (`dual_panda_knot_demo.mp4`, `DEMO_SUMMARY.md`, `screenshots/`).
- **Runtime:**
  - placement 3–4 min (2 runs);
  - physics `_s1` 386 s, corrections 37–257 s each;
  - video render: stopped (low memory), not completed.

## EXPERIMENTAL: demo video rendered; guide release still blocked after strategies A, B and C (2026-11-27)

### Part 1: video (no new physics)
`research_videos/knot_dual_panda_short/dual_panda_knot_demo.mp4`
- 1920×1080, 30 fps, 2048 frames, 68.3 s.
- Decoded completely (imageio check).
- Rendered only from the recorded states of run `_s1`.
- Labels: ASSISTED INITIALIZATION / VALIDATED / FAILED / REPLAY, plus a persistent "PARTIAL - NO KNOT COMPLETED" badge.
- Frames streamed to the encoder; free RAM stayed ≥ 6.3 GB.
- With it: `DEMO_SUMMARY.md` and `screenshots/` (11 PNG).
- The first render attempt had been stopped by the system for low memory: the script then kept all frames in RAM. It now streams them.

### Part 2: guide-release blocker

**Strategy A: Panda 2 base / pose** (`kdp_spacing.py`, planner only, 24 bases).
- Bases tried: x 0.30–0.45, y 0.0–0.2, pedestal 0.70 / 0.85 m; push approaches with the hand on the +U side.
- Score: the minimum Panda 1–Panda 2 clearance over the handoff, the guided pull and the walk-down.
- **Best: 5.4 mm** (reference base: 4.5 mm). x = 0.40–0.45 at 0.70 m: no pose.
- The handoff itself fixes the wrists 2.4–5.5 mm apart at every base. **No useful gain.**

**Strategy B: Panda 1's pull direction.**
- Planner: pulling to (V −150, W 60) raises the clearance in the guided pull and walk-down to 21–25 mm.
- Physics, from the validated `stage_04` checkpoint (`dual_s1_after_H3`, same base):

| Run | Pull to (V, W) | Result |
|---|---|---|
| `_b1` | (−150, 60) | the loop above the guide pressed Panda 2's hand (palm) at **1.45 N > 1 N**; stopped during the pull |
| `_b2` | (−150, 100) | pulled to 104 mm at 4.3 N, but the strand **left the guide** and flopped over the frame top edge (88 N, 0.47 mm); then nothing to grip |

The guide keeps the strand only with the original pull direction (−141, 141), where the wrists are 5 mm apart.

**Strategy C: another legitimate tie-off hole** (planner only).
- The Wilson 2019 instructions for the Blade 98 16x19 give: mains tie-off **5H**, crosses tie-off **6T** (one-piece; 9H and 6T for two-piece).
- **C15−y, used in all knot experiments so far, is not one of them.**
- Checked with the existing Panda 1 and Panda 2 bases on rings of 0.45 and 0.6 m around each site (`placement_site_*.json`):

| Wilson hole | Model hole (anchor span) | Result |
|---|---|---|
| 5H | M04-head (M05/M06-head) | **Panda 1 has no receive pose below the frame** |
| 5H | M13-head (M12/M11-head) | same |
| 6T | M14-throat (M13/M12-throat) | same |
| 6T | M03-throat (M04/M05-throat) | Panda 1: 1 receive pose; **Panda 2: no push pose** (TF7000 throat posts and pads, racket, Panda 1–Panda 2) |

0 of 20 bases feasible.

### Part 3: knot
**Not attempted.** The pull-through and guide release never succeeded, so the furthest validated stage is still `stage_05_pull_through_partial_guided` (227 → 105 mm). There is no updated video, because there were no new validated stages.

### Status and blocker
- **Furthest validated:** push, handoff without springback, guided pull-through 122 mm.
- **Blocker at C15−y:** the strand can only be held and kept off the frame edge by a guide whose wrist is 4.5–5.5 mm from Panda 1's wrist. Every way of freeing it either overloads the open finger or palm (> 1 N), lets it spring over the frame edge, or brings the wrists into contact.
- **At the official tie-off holes 5H / 6T:** the current Panda 1 base cannot even reach below the frame.

**Next steps (need a decision):**
1. Move the robots to suit an official tie-off hole (5H or 6T). That means a new Panda 1 position in the experimental scene; the original single-Panda scene stays untouched.
2. A gripper or guide with a closed eyelet (new hardware).

### Paths and runtime
- **Planner results:** `results/spacing.json`, `results/placement_site_*.json`.
- **Physics:** `run_b1.json`, `run_b2.json`; only `*_at_stop` checkpoints (`dual_b1/b2_at_stop`).
- **Runtime:** render 26 min; spacing planner 23.5 min; physics 102 s and 181 s; site planner 6.5 min.

## EXPERIMENTAL: dual-Panda knot at the official 5H tie-off, both Pandas repositioned (2026-11-28)

Code: `six_mains/experimental/knot_dual_panda_official/` (`kdo_core.py`, `kdo_place.py`, `kdo_run.py`). It reuses `kdp_core` / `kdp_run` stages unchanged. All changes are made in memory on imported objects and compiled models; no shared or earlier file is modified.

### 1. Official tie-off hole: verified
- **Source:** Wilson's 2019 sheet for the Blade 98 16x19 (`racket_v3/reference/wilson_blade98_16x19_2019.pdf`): *"Mains skip 8T and 8H. Tie off mains at 5H. If one-piece stringing: Start X's at top at 8H. Tie off X's at 6T."*
- **Mapping:** `racket_v3/validation/summary.md` gives **5H = M04-head (left) / M13-head (right)** and **6T = M03-throat / M14-throat**. The head is numbered from the centre: mains 1H–7H, C01 at 8H, outermost main at 9H.
- **Cross-check:** the sheet's green tie-off markers sit on the right side, at M13-head and M14-throat.
- **Site chosen: 5H right, M13-head** (the mains tie-off). The free space there is tight but usable:
  - TF7000 head posts 38 mm away; clamp B tower about 45 mm;
  - the four-mains string tray (`fc_tray_top`, at racket height) starts about 55 mm beyond the frame.
- **Anchor:** the outside head loop M12-head → M13-head (centre-out routing, start at the head). This is the string that enters the tie-off hole.
  - The tail and the anchor therefore share the M13-head bore, as on the real racket.
  - The experimental grommet gets a two-string bore here: radius 1.45 mm instead of 1.1, wall 0.5 mm, same outer radius. The tail runs 0.7 mm above the bore axis and the anchor loop 0.7 mm below.
  - Initial overlap 0; after settling 0.001 mm.
- **Assumption:** the exact path of the free end from 9H to 5H (`sixteen_mains/string_length_study`) is simplified. As in every earlier knot test, the tail comes out of the tie-off hole from inside the bed, with its inner end welded (clamp).

### 2. Placement: both bases free (planner only, `kdo_place.py`, 11.7 min)
- **Panda 1:** 12 base options (6 positions × 2 pedestal heights). **Panda 2:** 12 options.
- **Checks:** the full sequence, with the robots, frame, TF7000, table, anchor and Panda 1 – Panda 2 all checked:
  - push (Panda 2) and receive (Panda 1);
  - 200 mm pull-through;
  - guide release and retreat;
  - Parnell wrap 2: carry-up, second push and second receive;
  - tuck and tightening reach.
- **Per-robot results:**
  - Panda 1 bases under or near the table fail (link3/5/6 hit `fc_tray_body`).
  - Panda 2 works only from (−0.55, 0.05) at 0.85 m, or from (0.55, −0.20).
- **Feasible pairs: 3 of 4 tested.** Selected (score 37 mm):
  - **Panda 1** (receiver): base (0.55, −0.20) m, pedestal 0.495 m, yaw 176.6°. Moved from (−0.30, 0.10).
  - **Panda 2** (pusher): base (−0.55, 0.05) m, pedestal 0.85 m, yaw −20.3°. It reaches over the racket from the −x side.
  - Planned Panda 1 – Panda 2 clearance: handoff 42 mm, pull 42 mm, release 50 mm, wrap 2: 37 mm (C15−y: 4.5–5.5 mm).

### 3. Physics (guarded, per-step monitor, unchanged limits)
**Validated** (`_o8`, lead 130 mm, free tail 350 mm; `_o10` continues from `_o8` after_H3):

| Stage | Result |
|---|---|
| H0 grasp (assisted init) | Panda 2 at 39.9 / 37.8 N |
| H1 push | tip 59.8 mm under the anchor |
| H2 receive | Panda 1 at 37.2 / 40.6 N; Panda 1 – Panda 2 > 50 mm |
| H3 sliding guide | tip moved 0.06 mm, slip 0.002 mm (no springback) |
| **H5r guide release** | **solved.** Panda 2 opens (guide at 0.7 / 1.1 N), backs off 50 mm along its approach and lifts 60 mm; Panda 1 slip 0.0 mm, tip moved 0.02 mm, open hand ≤ 0.51 N |

**Failed:** the pull-through after the release.
- **Unguided:**
  - `_o10`: 58 mm (S 291 → 233 mm), then 9 N. The released loop relaxes into a ring in the plane of the frame face, U −43…+38 mm. Its +U half lies on the frame top edge past the anchor's M12 end. As it shrinks it levers the anchor into the M12 hole mouth: 66–70 N, overlap 0.53 mm.
  - `_o13` (pull toward −U): the same, 55 mm.
  - `_o11` / `_o12`: Panda 1's wrist hits the table, or its finger hits clamp B's base.
- **Guided:**
  - `_o2` (lead 100): 196 mm at 11.6 N.
  - `_o15` (lead 130): S 290 → 255 mm at 9 N, with 8.7 N on the guide finger. The loop enters the guide at about 90°. Opening a loaded guide then puts 6 N on the open hand.
- **Corrections on the way:**
  - lead 90 → 100 → 130: Panda 2's hand touched the frame top during the pull at lead 90; at lead 100 its wrist sat about 30 mm above the frame;
  - a multi-segment planned retreat (5 tries).
- **Overall worst values:**
  - frame overlap 0.533 mm (anchor, `_o10` H6);
  - string–string overlap 0.09 mm;
  - slip 0.089 mm;
  - Panda 1 – Panda 2 contacts: 0.

### 4. Knot
**Not reached.** No half hitch, Parnell or double half hitch, no tightening, no load test. A double half hitch would need the same first pull-through, so it is blocked the same way.

### Status and blocker
- **New:**
  - official 5H site verified and modelled (shared bore);
  - both Pandas relocated, with wrist clearance > 37 mm over the planned sequence;
  - the previous blocker (guide release) is solved.
- **Blocker:** loop control during the pull-through at 5H.
  - Guided: the loop binds in the guide (8.7–15 N).
  - Released early: the loop wraps the anchor's far end over the frame top edge and binds (9 N pull, 70 N on the frame).
- **Possible next steps** (not tried):
  - Panda 2 regrasps the released loop and feeds it down outside the frame while Panda 1 takes up force-limited;
  - a guide oriented along the loop's entry direction.

### Paths and runtime
- **Planner:** `knot_dual_panda_official/results/place_5H_right.json`. **Physics:** `results/run_o1…o15.json`.
- **Checkpoints** (`six_mains/checkpoints/knot_dual_panda_official/`):
  - `stage_01_grasp_after_assisted_init`, `stage_02_push_under_anchor`, `stage_03_both_grip_handoff`, `stage_04_sliding_guide_no_springback`, `stage_05_guide_released_panda2_clear`;
  - `partial_unguided_pull_58mm_force_stop`;
  - failures `*_at_stop`; recordings `states_o*.pkl`.
- **No video:** no knot was completed.
- **Runtime:** planner 11.7 min; 15 physics runs, 0.4–6 min each (about 45 min in total).
- **Baseline:** 687 / 687 hashes unchanged (checked before and after).

## EXPERIMENTAL: active dual-Panda loop feed at the official 5H tie-off (2026-11-28)

Code: `six_mains/experimental/knot_dual_panda_official/`. New scripts (all new files; nothing shared or earlier is modified):
- `kdo_feed_plan.py`: planner;
- `kdo_feed.py`: physics, feed cycles;
- `kdo_feed_cont.py`: continuation of the same physics branch (Panda 1 regrasp, carry finish, release/guide).

All runs resume the validated `stage_05` (`_o10 after_H5r`). Limits unchanged.

### Strategy
The earlier C15-y feed (`_f1`–`_f4` there) gripped the hole-side leg, and the take-up dragged the passage-side leg over the frame edge (64–161 N). This time **Panda 2 grips the passage-side leg**, the strand that actually enters the passage, hand over hand:
1. grasp on the live string;
2. carry the grip outward, off the frame top, then down toward the passage;
3. after each 4 mm increment, Panda 1 takes up only the slack created (force-limited at 2.5 N);
4. release and regrasp further back.

### Planner (`results/feed_plan_5H_right.json`, `feed_plan_c1b.json`; about 1–2 min each)
- **Checks:**
  - IK for both arms;
  - robot vs. racket, TF7000, table and anchor;
  - Panda 1 – Panda 2 clearance at 13 synchronized samples;
  - the predicted strand (grip → passage) against the frame top / M12 box;
  - slack (the carry may never tension the strand);
  - the open-hand retreat.
- **Corrections needed:**
  - Panda 1's take-up along the old pull line (−141, 141) hits `fc_tray_body`, so take-up goes along (V, W) = (−1, 0.35);
  - the first carry family moved the grip away from the passage. The 91 mm leg was already almost straight (≈ 90 mm chord), so it went taut: `_f1`, Panda 1 slip 1.35 mm, stop. Hence the slack rule.
- **Cycle 1 feasible:**
  - grasp at 170 mm from the mouth (U 60, V 75, W −21), approach (0.54, −0.46, 0.71);
  - waypoints (−3, 45, 25) → (−3, 22, 16);
  - planned feed 80.6 mm;
  - Panda 1 – Panda 2 clearance ≥ 50 mm, robot – solids ≥ 3.6 mm.
- **Cycles 2+:** could not be planned ahead. A free 170–200 mm bight is not predictable with the circular-arc model, so later cycles were to be planned on the live string.

### Physics
| Run | What | Result |
|---|---|---|
| `_f1` | cycle 1, first carry family | grip taut: Panda 1 slip 1.35 mm, stop |
| `_f2` | cycle 1, slack-preserving carry | **active feed works: S 290.9 → 219.6 mm (71 mm)**; Panda 2 grip 39 N, Panda 1 slip ≤ 0.22 mm; the hole-side bight lies OUTSIDE the frame (W +5…+43 mm); one 84.6 N spike on the frame top edge at U +10.6 mm (carry step 4, 0.26 mm overlap). Stop: Panda 1 out of reach (pad 117 mm below the hole) |
| `_f2c` | same branch: **Panda 1 regrasp** while Panda 2 holds the loop | **OK**: Panda 1 releases (tip moves 3.4 mm, Panda 2 slip 0.0 mm), settles, regrasps 90 mm below the passage at 30 / 30 N (`after_P1R`). Carry finished (S 210.9 mm). **Release fails**: the freed passage-side leg springs ~25 mm toward +U onto the frame top at the M12 end (U +16…+23, W −4.6); open hand 3.73 N, anchor into the M12 hole 65.9 N / 0.531 mm |
| `_f3` | §5 alternative, tangential: carry ends on the −U side outside the frame (−25, 12, 14), release under light tension | carry OK (frame ≤ 22.8 N, 0.22 mm); release: the leg springs ~36 mm back to +U onto the frame top (U +10…+15), strand into Panda 2's palm 1.70 N, the bight crosses the tail (signature T-T-T+T+A-) |
| `_f4` | aligned sliding guide instead of the release (strand along the hand axis), Panda 1 pulls | only 201.7 → 185.4 mm, then 8.4 N; anchor into the M12 hole 63.6 N / 0.519 mm; opening the loaded guide 4.75 N on the open hand |

**Worst values:**
- frame overlap 0.531 mm (anchor at the M12 hole);
- frame force 84.6 N;
- string–string overlap 0.133 mm;
- slip 1.35 mm (`_f1`, the stop) / 0.81 mm (`_f4`);
- Panda 1 – Panda 2 contacts: 0.

### Result and blocker
- **Feasible:** active feeding while Panda 2 holds the loop. 71–88 mm was fed, the hole-side bight was kept outside the frame, and a hand-over-hand **Panda 1 regrasp** below the passage was validated.
- **Not achieved:** the first pull-through (needs S ≈ 50 mm; best 202.8 mm at a stop, 210.9 mm before the release). No half hitch, Parnell, tightening or load test; no video.
- **Exact blocker:** the tail crosses under the anchor at U ≈ +4.5 mm, beside the anchor's M12 end (h1 at U +5.8 mm), not at its centre (U −0.6). This is set by the push and the permanent bend from H1.
  - Whenever Panda 2 lets go (release, or guide opening), the bent leg springs back toward +U onto the frame top at the M12 end.
  - Whenever Panda 1 pulls with tension, the tail wedges the anchor into the M12 hole mouth (63–70 N, 0.52–0.53 mm).
  - It holds for every carry end-point tried (+U, centre, −U tangential) and with the aligned guide.
- **Untried idea, outside this task's bounds:** move the under-anchor crossing to the anchor's centre or M13 end before the pull. That means re-planning the push (H1) itself: a different push lateral offset or angle, so the tail goes under the anchor away from M12. This changes the validated stages H1–H5r.

### Paths and runtime
- **Checkpoints** (`six_mains/checkpoints/knot_dual_panda_official/`):
  - `stage_06_active_feed_71mm_then_panda1_regrasp` (= `dual_f2c_after_P1R`; branch `_o8` → `_o10` → `_f2` stop (reach) → `_f2c`, one continuous simulation);
  - failures `dual_f1…f4_at_stop`;
  - recordings `states_f1…f4.pkl`.
- **Results:** `results/run_f1.json`, `run_f2.json`, `run_f2c.json`, `run_f3.json`, `run_f4.json`.
- **Runtime:** planner ≈ 5 min in total; physics ≈ 40 min (`_f1` 5.3, `_f2` 13.7, `_f2c` 1.2 + 4.4 + 8.3, `_f3` 2.9, `_f4` 4.1).
- **Baseline:** 687 / 687 hashes OK after the runs.

## EXPERIMENTAL: moving the under-anchor crossing at 5H (2026-11-28)

New env knobs, experiment-only (default behaviour unchanged):
- `kdo_core.py` `KDO_UA_SHIFT`: push / passage U;
- `kdo_place.py` `KDO_SELONLY` / `KDO_FINEZ`: selected pair only / fine orientation ring; output `place_5H_right_ua<U>.json`;
- `kdo_feed_cont.py` stage `G1`: no-release grip; `KDO_AUTO_P1R`; carry end-pose pre-check.

New probes: `probe_cross.py` (crossing per checkpoint), `probe_cross_t.py` (crossing over recorded states), `plan_carry.py` (carry end-pose grid).

### Measured: where the crossing comes from
| State | Crossing U (descending leg at V = 0) |
|---|---|
| `_o8` after_H1 (push) | **−0.7 mm** (anchor centre −0.6) |
| `_o8` after_H2 (receive) | −0.8 mm |
| `_o8` after_H3 (sliding guide) | −1.8 mm |
| `_o10` H5r, while Panda 2's open fingers still touch the strand during the back-off | −2.0 … −2.2 mm |
| `_o10` H5r, the instant the strand leaves the fingertips (t = 22.0 s) | **+4.6 mm** |
| `_o10` H6 unguided pull | +3.6 … +3.9 mm |

**The push already crosses at the anchor centre.** The +4.5 mm crossing is the free-strand rest position: the 291 mm loop relaxes into a ring toward +U and drags the descending leg 6.7 mm toward M12 when it is released. Moving the push alone therefore cannot remove it.

### Candidate crossings toward M13 (planner)
| Candidate | Result |
|---|---|
| U −2.0, −3.0, −4.0 mm, selected pair, fine ring (9 tilts × 15°) | **0 push poses** (IK, or `p2_link6` on `tf7000_pad_side_L` / `fc_tray_body` / racket ring); centre (U −0.6) calibration: 4 poses, pair OK (37 mm) |
| U −3.0 mm, full base search (`place_ua-3.0.log`, 11.5 min, 12 Panda 2 options) | **0 bases can push** (`push1` 0 everywhere; Panda 1 receive still OK at 3 bases) |

Toward M13 the push is unreachable: Panda 2's reach-over arm meets the TF7000 pad, the tray or the frame. The rising tail leg also leaves the M13 bore at U −5.8 mm, so the space is ≤ 3 mm.

### Keeping the crossing centred without a release (physics `_g1`, from `stage_04` = `_o8 after_H3`)
- **G1:** Panda 2 closes its sliding guide into a grip on the passage-side leg (no release).
  - 29.99 / 30.18 N, tip moved 0.01 mm, slip 0, overlap ≤ 0.021 mm;
  - **crossing U −0.76 mm** (`stage_07_noreleasegrip_crossing_centred`).
- **Carry (planner on `after_G1`, `plan_carry.py`):** 36 end points × 37 hand orientations. Only 23 end points are feasible, all with the unturned hand and V ≥ 40 mm (≥ 41 mm from the passage). Lower, the hand or link6/7 rest on the frame top (reach-over arm).
  - Planned feed is about 17 mm before Panda 2 must let go.
  - That release frees a bent leg again (→ the +U spring, `_f2c` / `_f3`), and the 220 mm hole-side bight stays.
  - The guided alternative from this grip, with the crossing near the centre, was already run as `_o15` / `_o2` (9–15 N, loop entering the guide at 90°).

### Status
- **Not achieved:** the first pull-through; no Parnell stages, no knot, no video.
- **Blocker, measured:** the jam is set by where the free strand comes to rest (U +4.5 mm, 1.3 mm from M12), not by where the push crosses (U −0.7 mm).
  - Every free state of the long loop drives the crossing to M12.
  - Every hold that prevents it (guide, grip) is limited by Panda 2's reach-over arm. It cannot bring the strand within about 40 mm of the passage, nor along the outside below the frame top, without a release.
  - Pushes toward M13 are unreachable for all Panda 2 bases.
- **Remaining options (none tried; each changes the setup more than this task allows):**
  - a Panda 2 base on the OUTSIDE of the frame (+W), which the placement search excluded because of the string tray at racket height;
  - a much shorter free loop at the push: lead / tail-length change, which means re-running H0–H5r;
  - a different tie-off site where the anchor runs the other way, so the ring springs away from the far hole.
- **Runtime:** planner ≈ 25 min (3 × 1 min selected pair, 4 × 2.6 min fine ring, 11.5 min full search, 3 min carry grid); physics ≈ 1 min (`_g1`).
- **Baseline:** 687 / 687 hashes OK.

## EXPERIMENTAL: alternative tie-off site and shorter loop (2026-11-28)

New env knobs (experiment folder only; defaults unchanged):
- `kdo_place.py`: `KDO_MIRROR_Y` (base layout mirrored to the throat), `KDO_P1B` / `KDO_P2B` (explicit base lists);
- `kdo_run.py`: `KDO_EXTRA` (loop-top height of the assisted shape), `KDO_UNLOAD` (validated `kdp_run` H5 follow-to-unload before the guide opens), `KDO_ESC_W` (horizontal back-off first).

New probe: `probe_sites.py`.

### Strategy A: official tie-off sites (Wilson Blade 98 16x19 2019 sheet: mains at 5H; one-piece crosses at 6T)
| Site | Hole / anchor | Bore leaving the hole (local U; + = toward the anchor's far hole) | Anchor span | Assessment |
|---|---|---|---|---|
| 5H right | M13-head / M12→M13 head loop | **+0.37** (22° toward M12) | 11.6 mm | current; the free loop rests with the crossing at +4.5 mm (M12) |
| 5H left | M04-head / M05→M04 | **+0.37** (exact mirror, toward M05) | 11.6 mm | same mechanism predicted → rejected |
| 6T right | M14-throat / M13→M14 throat loop | **−0.09** (≈ straight out) | 25 mm | cross tie-off (final knot of a one-piece job): geometry favourable |

**6T right planner:**
- `place_6T_right.log`: 24 options, layout mirrored to the throat.
- Second search with Panda 1 on the −x side: 10 options.
- **0 feasible pairs.**
- Panda 2 can push only from (0.55, 0.20) or (0.55, −0.05) at 0.70 m (4 poses each).
- Panda 1 receives from 6 bases, but every pairing collides arm against arm at the handoff (link5/6 vs. p2_link5/6, 10 + 2 pairs).
- No Panda 1 tuck pose at any 6T base.

### Strategy B: shorter loop at 5H right (validated pair, lead 130 kept for the wrist-clearance release)
| Run | Loop | Result |
|---|---|---|
| `_b1` | loop top 10 mm above the grip (extra −30): tail out of the mouth 292.8 mm, **S 233 mm** (was 291) | H0 grasp 30 / 30 N; H1 tip −59.7 mm; H2 receive 36.4 / 41.4 N, Panda 1 – Panda 2 50 mm; H3 tip 0.09 mm, slip 0.003 mm (**validated: `stage_08_short_loop_233mm_handoff_guide`**). But the stiffer loop loads the guide **2.2 N** (was ≈ 1 N). H5r back-off: open hand 1.01 N → stop |
| `_b2` | same, follow-to-unload before opening | back-off 1.17 N → stop |
| `_b3` | same, horizontal (−W) back-off first | 1.17 N → stop: springback into the opened fingers regardless of direction |
| `_b4` | intermediate (extra −15), tail 319.8 mm | H1 push: the tip lands on the frame top, overlap 0.679 mm → stop |

**Trade-off, measured:**
- the 291 mm loop releases cleanly but rests on M12 and jams;
- the 233 mm loop pushes harder on the guide and cannot be released within 1 N;
- the intermediate loop failed its push.

### Status
- **Not achieved:** the first pull-through. No knot, no video.
- **Worst values in these runs:**
  - open hand 1.17 N (stop);
  - frame overlap 0.679 mm (the `_b4` stop);
  - otherwise ≤ 0.032 mm;
  - slip ≤ 0.071 mm;
  - Panda – Panda contacts: 0.
- **Remaining blockers:**
  1. At the main tie-offs (5H) the bore tilts the tail 22° toward the anchor's far hole: the free loop rests on it.
  2. At 6T, which has the right geometry, the two arms cannot share the handoff space.
  3. Shortening the loop trades the jam for a release springback above 1 N.
- **Runtime:** planner 17 min; physics about 12 min.
- **Baseline:** 687 / 687 OK.

## EXPERIMENTAL: dual-Panda knot at the official 6T cross-string tie-off, new robot layouts (2026-11-29/30)

Code: `six_mains/experimental/knot_dual_panda_6T/` (`k6_core.py`, `k6_place.py`, `k6_run.py`, `probe_*.py`). It reuses `knot_dual_panda_official/kdo_core` (site `6T_right`) and the `kdp_*` stages unchanged; no shared or earlier file was modified. This is an isolated knot experiment and is **not** part of the four-main stringing sequence.

### 1. Site
- **Source:** the Wilson sheet ("Tie off X's at 6T"); 6T = M14-throat on the right side.
- **Anchor:** the throat loop M13-throat → M14-throat. The tail and the anchor share the M14-throat bore, using the two-string experimental grommet bore.

### 2. Layout search (planner only, live string ignored, full robot geometry)
New layout classes, none of them covered by the earlier 6T study:
- receiver on a low pedestal (0.25/0.35 m);
- pusher on a tall pedestal (0.85/1.0 m), from the head side, from beyond the machine head (+y) and from far +x;
- roles swapped (push up from below);
- base yaw offset by ±45°.

Parnell checks added: a sequential wrap-2 hand-back, a tuck that threads the end along +U and is received 40 mm past the loops, and tightening reach.

| Run | Pairs feasible | Main finding |
|---|---|---|
| Low/tall, swapped, ±45° yaw (216 pairs) | 0 | 142 pairs pass push, handoff, pull-through and release; every pair fails wrap 2, and the tuck can't be received (throat bars) |
| Tuck received at U+40, wrap 2 handed back in sequence | 0 | wrap 2 still blocked (arm-against-arm at the hand-back) |
| Hand-back with the end held farther out (W 90) | 23 pass every check, but robot gap ≤ 5.3 mm (< 20 mm required) | |
| 90 mm push depth (receiver grasps lower) | **5 pass with ≥ 30 mm** (best 34.7 mm) | P1 (0.50, 0.05) on 0.35 m, P2 (0.38, 0.85) on 0.85 m |
| Finer orientations (60 mm push) | 0 (best 17 mm) | |
| Finer + 90 mm push | stopped by request after 13/36 pairs in 19.7 h; best 39.4 mm (log only, not saved) | |

### 3. Physics: blocked at initialisation by the site geometry
- **`_t1`** (pair 19, 90 mm push, lead 130 mm, tip 8 mm above the passage): the hand-placed tail tip started 0.688 mm into the top of the throat bridge (`racket_col_throat_0328_top`). It stopped at t = 0.5 ms, before any robot motion.
- **`_t2`** (tip 25 mm above): the **anchor** started 1.598 mm inside the throat-shaft root (`racket_col_throat_0328_mid0`).
- **Ray casts** (`probe_profile6.py`, `probe_holes6.py`):
  - The right throat shaft leaves the bridge between the two anchor holes. Its outer surface sits at W −0.3 mm at U −8 mm, +6.1 mm at U +1, and +15 mm at U +13.
  - The M13-throat hole's outward bore hits the shaft 14.6 mm out.
  - So the planned passage behind the anchor (U −0.6, W −1.65) is about 6 mm inside solid racket. The only free span along the frame face is U −12.5 to −8 mm, right beside the tie-off hole.
- **Consequence:** the "25 mm under the anchor" used by both 6T studies came from the hole positions alone. In the MuJoCo racket, the M13 → M14 throat loop cannot run straight across the outside of the frame, and no robot layout changes that.
- **Values:** no robot motion; worst overlaps were the two initialisation stops; Panda–Panda contacts 0.

### 4. Knot
Not reached at 6T: no push, handoff, half hitch or Parnell.

### 5. Smallest assisted intervention (planner reasoning only, nothing executed)
- **6T:** an intervention cannot help. The blocker is the site geometry; a valid 6T knot first needs a 6T-specific anchor path checked against the throat-shaft surface.
- **5H**, where push, handoff, sliding guide and guide release are all physically validated:
  - **When:** after the guide release (stage_05) and during the first pull-through.
  - **What:** a human hand holds the free loop clear of the frame top edge near the M12 end of the anchor, until S falls below about 50 mm, then lets go.
  - **Why it would work:** the robots' operations and the knot topology are unchanged. It removes the jam measured at 5H (loop on the frame edge, 9 N pull, 63–70 N on the anchor).
  - **Continuation:** the 5H planner already passed wrap 2, tuck and tightening (37 mm clearance), but none of those steps has been run in physics.
  - **Labelling:** any such run must be labelled "human-assisted loop hold".

### Paths and runtime
- **Planner results:** `knot_dual_panda_6T/results/place6_*.json`; logs in `place6_*.log`.
- **Checkpoints:** `six_mains/checkpoints/knot_dual_panda_6T/dual_t1_at_stop.pkl`, `dual_t2_at_stop.pkl` (initialisation failures only). No video.
- **Runtime:** about 4 h of planner wall time for the useful runs (0.5–3.7 h each, run in parallel), plus the stopped 19.7 h run; physics under 1 minute.
- **Baseline:** 687/687 hashes unchanged.

## EXPERIMENTAL: human-assisted dual-Panda Parnell at the official 5H tie-off (2026-11-30). Assisted pull-through NOT achieved; no knot, no video.

Code: `six_mains/experimental/knot_dual_panda_assisted_5H/` (`ka_core.py`, `ka_run.py`, planner scans `plan_assist.py`, `scan_hold.py`, `scan_guard.py`, probes `probe_loop5.py`, `probe_stop.py`, `probe_rest.py`). It imports `knot_dual_panda_official` and `knot_dual_panda` unchanged; every change is on imported objects or the compiled model in memory.

### Human-assistance model (one temporary, labelled intervention)
- **Fingertip:** a capsule, radius 8 mm, half-length 30 mm, on a mocap body positioned like a hand.
  - Acts on the string only through normal MuJoCo contact: string solref/solimp, skin friction 0.5.
  - No weld, no applied force; string coordinates are never written.
  - String stiffness, damping, friction, timestep, Setting A and all limits unchanged.
- **Hand behind the finger:** a visual-only capsule (r 30 mm) used for clearance checks.
- **Per-step monitoring:**
  - finger–string force, contact point and duration;
  - stop at 10 N;
  - stop on finger–robot or finger–racket contact;
  - stop if the hand proxy comes within 5 mm of a robot or 2 mm of the racket.
- **Planner:** sees the live fingertip, so robots must avoid it.
- **Pre-physics checks:**
  - Panda 1 can make the whole pull-through in one straight stroke: 248–266 mm, enough for S 291 → 50 mm, no regrasp (`plan_assist.py`);
  - fingertip and hand clearance along every path (`scan_hold.py`, `scan_guard.py`).
- **Resume point:** validated `stage_04` (`_o8 after_H3`, Panda 2's sliding guide still on the loop, crossing −1.8 mm), i.e. before the loop-release failure.

### Physics (guarded; limits unchanged)
| Run | Support | Result |
|---|---|---|
| `_a1` | fingertip enters the free loop along its normal | **A1 OK**: string clearance 20 mm, robots 24 mm. Stopped at the A2 pre-check: hand proxy 4.3 mm from the string tray (no motion) |
| `_a2` | loop-top hold, loop drawn out 30° from vertical, finger along the frame (tip toward M13), follows the shrinking loop | **A2–A4 OK**: Panda 2 opens and retreats with the finger in place (open hand 0.34 N, Panda 1 slip 0.002 mm); loop held in front of the frame, 0 points over the frame top, crossing −1.7 mm, finger 2.6 N. **Assisted pull S 290 → 200 mm** at 1.2–2.0 N, then 10.5 N force stop: the loop crept to the fingertip, slipped off and the anchor was wedged into the M12 hole (74.9 N, 0.513 mm) |
| `_a3` | same, fingertip raised 35° | pre-check stop: hand proxy on the machine (−3.7 mm), no motion |
| `_a4` | loop 40°, fingertip raised 15° (scanned pose), hold point 20 mm toward M13 | A2–A4 OK (crossing −0.3 mm). Pull S 290 → 211 mm, then 9.4 N: the raised finger pushed the loop toward M12; anchor at the M12 hole 67.2 N / 0.518 mm |
| `_a5` | loop 30°, no tilt, hold point 20 mm toward M13 | A2–A4 OK (crossing −2.4 mm); the loop stayed centred on the finger. Pull S 290 → 207 mm, then 10.6 N: **the passage-side leg itself** swings to +U and lies on the frame top at U +12…+20 mm, 20 mm before the passage (165 N, 0.499 mm) |
| `_g1` | fingertip laid across the frame top beside the anchor's M12 end, pointing in | pre-check stop: hand on the string tray (−9.5 mm), no motion |
| `_g2` | same guard, hand raised 20° (scanned pose; finger 2.4 mm above the frame top at U +6…+22) | Panda 2 releases onto the guard (finger 0.25 N). Pull S 290 → 198 mm at 0.9–2.0 N, finger ≤ 1.75 N. Then the leg slips past the guard on the anchor side (U +3.4 mm) onto the frame top: 185.6 N, 0.551 mm. A measurement glitch (the S gauge picked the other strand near the passage, reading 4.4 mm) ended the pull; the finger's horizontal withdrawal then touched the frame top and the monitor stopped the run |

**Measured mechanism (`probe_stop.py`, `probe_rest.py`):**
- At S ≈ 200–211 mm, the leg entering the passage cannot turn from the front of the frame over the anchor into the 1.65 mm passage. It overshoots onto the frame top beside the anchor's M12 end (U +3…+20 mm, W −4 to −8 mm) and wedges the anchor into the M12 hole mouth.
- **The tail has no plastic kink.** Rest angles are ≤ 1.4° everywhere, so this is the leg's elastic and torsional shape.
- It happens at the same S whether the loop is held at its top (3 runs) or the frame top is guarded beside M12 (1 run). Earlier unassisted and guided pulls also stopped at S 196–255 mm.

### Assistance actually applied
| Run | Contact location (knot frame, mm) | Max force | Contact time / impulse |
|---|---|---|---|
| `_a2` | loop top, (−21, 103, 55) → (−26, 67, 35) | 4.06 N | 30.4 s / 32.4 N·s |
| `_a4` | loop top, around (−8, 91, 74) | 4.16 N | 28.3 s / 32.1 N·s |
| `_a5` | loop top, around (−24, 99, 55) | 4.22 N | 27.6 s / 29.3 N·s |
| `_g2` | frame-top guard, (8, 21, −5) | 1.75 N | 12.0 s / 3.4 N·s |

- Fingertip–robot clearance ≥ 20.4 mm; hand proxy to robots ≥ 17.8 mm and to the racket ≥ 20.4 mm.
- Finger–string overlap ≤ 0.05 mm.

### Worst values (all runs)
- **Racket:** overlap 0.551 mm (< 0.625), contact force 185.6 N at the jam.
- **String–string:** overlap 0.099 mm.
- **Grommet:** overlap 0.048 mm.
- **Slip:** 0.237 mm.
- **Open hand:** 0.502 N.
- **Robot on anchor:** 0 N.
- **Panda–Panda contacts:** 0.
- No NaN.

### Status (as labelled by the task)
- **Assisted pull-through:** NOT achieved; best S 198 mm (target ≤ 50 mm). The M12 jam is not resolved.
- **Validated:** a human fingertip can hold the released loop in front of the frame, away from M12, while Panda 2 releases its guide and retreats (`stage_09_human_hold_loop_out_panda2_released` = `dual_a5_after_A4`). The assisted pull is clean down to S ≈ 210 mm.
- **Not reached:** no Parnell stages (half hitch, wrap 2, tuck, tightening, release, load tests); no knot, no video.
- **Stopped after 4 physics attempts** (bounded), as the task requires. Every further option needs a different or second human contact, which needs approval. Candidates (not tried):
  1. a human fingertip at the passage mouth that guides the leg over the anchor top during the last ~20 mm before the passage;
  2. a second simultaneous contact (loop top and M12 guard);
  3. checking against a real racket whether the 5H anchor loop really sits flush with the frame-top edge, as modelled.

### Paths and runtime
- **Checkpoints** (`six_mains/checkpoints/knot_dual_panda_assisted_5H/`):
  - `stage_09_human_hold_loop_out_panda2_released.pkl`;
  - per-stage `dual_a*/g*_after_*`;
  - stops `*_at_stop`;
  - `partial_guard_pull_S198_jam_185N.pkl` and `dual_g2_GP_end_jam_S198.pkl` (the end of the `_g2` pull: jammed, not a success);
  - recordings `states_a1…a5.pkl`, `states_g1.pkl`, `states_g2.pkl` (30 fps of sim time, with the fingertip pose).
- **Results:** `experimental/knot_dual_panda_assisted_5H/results/run_*.json`, `plan_assist.json`, `scan_hold.json`, `scan_guard.json`.
- **Runtime:**
  - physics `_a2` 9.9 min, `_a4` 9.4 min, `_a5` 8.9 min, `_g2` 8.9 min, `_a1` 2 min, pre-check stops < 0.1 min;
  - planner checks and scans ≈ 15 min.
- **Baseline:** 687 / 687 hashes OK. No shared file modified; `final_mains_demo.mp4` untouched.

## EXPERIMENTAL: 5H anchor geometry audit before a passage fingertip guide (2026-11-30). STOPPED AT PHASE A: real geometry at the jam not establishable; no physics run

Read-only probes, in `experimental/knot_5H_geometry/`:
- `probe_5h_geom.py` → `results/geom_5h.json`;
- `probe_m12_fit.py` → `results/m12_fit.json`.

### What is verified

- **M13-head is the official 5H right tie-off.** Wilson Blade 98 16x19 sheet: "Start mains at head … Tie off mains at 5H". The hole-order checks in `racket_v3/validation/summary.md` pass.
- **Anchor routing (M12-head → outside → M13-head) is correct.** With centre-out routing from the head, M12 runs throat→head and M13 head→throat, so the outside segment between 4H and 5H is the string that enters the tie-off hole.
- **Hole positions** come from the Wilson diagram (±1.5 mm). M12 and M13 mouths are 11.6 mm apart along the wall in the model.
- **The real v9 head has a bumper and grommet set** (Wilson WR8441200, "Blade 98 16x19 v9 Bumper & Grommet Set"), so every head hole, including 4H (M12-head), has a plastic grommet.

### Where the simulated site differs from a real racket, at exactly the jam location

1. **No grommet at M12-head.** It is a bare 4.0 mm square frame hole with sharp edges.
   - The anchor sits 0.8–1.25 mm off the hole axis in stage_04 and in the jam state.
   - The jam presses the anchor against this bare edge.
2. **Sharp frame edge.** The collision frame is a box section with a 90° corner between the outer wall (W −3.4) and the beam face (V +11.0). The visual mesh uses a 3 mm edge radius, itself an estimate.
   - At the jam the overshooting tail leg lies on this sharp corner: largest frame contact at (U 3.5, V 11.0, W −6.1), 13 N in the saved state.
3. **No bumper or grommet strip under the anchor between the holes.** The anchor floats 3.5 mm proud of the wall; the standoff stands in for the strip.

### What cannot be established

The following are not available in the project references:
- the bumper-channel cross-section at 4H–5H (groove depth, side lips over the beam faces);
- the grommet barrel and head dimensions;
- the frame edge radius.

The diagram gives hole positions only, and the photos show the front view only. The experimental grommet is itself an estimate (`kpr_grommet.py`).

### Consequence

- Any correction to these features would be an invented shape, not a verified one.
- Even the best-supported correction cannot be applied to the existing states. A grommet at M12-head, copying the existing estimated single-string grommet (bore r 1.1 mm), allows only 0.475 mm off-axis, against the anchor's 0.8–1.25 mm.
- Adding it would require rebuilding the anchor and redoing the validated push, handoff and pre-stages from the start.

### Status

- **Phase B** (passage fingertip guide): not started, because Phase A does not confirm a realistic anchor configuration at the jam.
- No physics run, no new checkpoints, no video.
- Baseline: 687 / 687 hashes OK.

## EXPERIMENTAL: final assisted Parnell at official 5H, corrected geometry (2026-11-30, `experimental/knot_final_assisted/`). HUMAN-ASSISTED INITIALISATION + ROBOT TIGHTENING: stable after robot release, holds 10 N, FAILS at 20 N

**Not robot-tied.** The loose Parnell crossings were placed by hand. A robot tightened the knot.

### Corrected experimental racket variant (`kfa_core.py`; all dimensions ESTIMATED; baseline files untouched)

- **M12-head grommet.** Copied from the existing estimated single-string grommet (`kpr_grommet`):
  - bore 2.2 mm, wall 0.9 mm;
  - head torus: tube 0.7 mm, 1.52 mm proud;
  - exit torus: tube 0.45 mm.

  The real v9 has a bumper and grommet set (Wilson WR8441200).
- **Grommet strip.** A 0.9 mm plate (thickness = the grommet-wall estimate) on the outer wall between the two grommet heads, U ±3 mm, V ±4.5 mm.
  - Its top sits at local W −2.7 mm, below the old passage (W −1.65).
  - It neither enlarges the passage nor retains the string.
- **Rounded frame edge.** A 3 mm edge radius on 34 collision pieces within 45 mm of the site. The radius is racket_v3's own visual-mesh estimate; the pieces stay convex.
- **Anchor routing.** The anchor's M12 leg runs on the M12 hole axis, centred in the new grommet; only the M13 leg is lowered 0.7 mm for the shared bore.
- **Fresh build.** The whole string state was rebuilt (no checkpoint transplanted).
  - At t0: string–string 0.084 mm (tail and anchor in the shared M13 mouth), anchor–M12 grommet 0.021 mm, frame 0, robots 0.

### Sequence (`kfa_run.py`, `kfa_robot.py`; unchanged DualRun per-step monitor and limits)

**I0: HUMAN-ASSISTED INITIALISATION.**
- The validated loose Parnell design (`kpr_scene.parnell_wp`, wraps at ua 1.6 / ua2 −1.8 to fit between the two grommet heads) is placed around the anchor outside 5H. It uses the refined string, with 1.5 mm pieces over 150 mm.
- Both Pandas are folded and open, in poses the planner checked.
- No new welds or constraints. The inner-end clamp weld and the anchor welds in the bed are as in every earlier run.

**I1: settle 1 s.** The core crossings matched the design at all 10 checks (10 crossings in the core).

**R1: Panda 2 grasps the tail.** It plans its approach, moves from its folded pose to the pre-grasp pose, approaches with the fingers open and grasps the tail at W 45 mm (30 / 30 N).
- **Grasp reach (planner-only scan, `scan_grasp.py`):**
  - beyond W ≈ 60 mm both arms collide with the string tray or the TF7000;
  - Panda 1 can reach only W 25, Panda 2 W 25–45.

**R2: Panda 2 tightens.** Force-limited pulls along the tail:

| Target | Measured pull | Slip | Core vs design |
|---|---|---|---|
| 2 N | 2.85 N | 0.014 mm | match |
| 4 N | 4.54 N | 0.027 mm | match |
| 6 N | 6.39 N | 0.27 mm | the final nip lifts under load (as `parnell_g_1` under a 5 N end pull) |

**Handoff to Panda 1:** planner-infeasible (Panda–Panda collisions at W 25 next to Panda 2 at W 45). Panda 1 did not act in the successful run.

**R4: Panda 2 releases.** It eases the pull 6.4 → 0.19 N (slip 0.70 mm), opens and retreats (back 50 mm, lift 60 mm). After a 1 s watch with no robot contact, the **core crossings match the design**.

**V: DIAGNOSTIC ACTUATOR, not robot.** The clamp weld is released and the standing part pulled into the bed (0.3 s ramp + 1 s hold each):

| Load | Draw-in | Crossings |
|---|---|---|
| 5 N | 1.34 mm | full design sequence (12) |
| 10 N | 1.58 mm | full design sequence (12) |
| **20 N** | **41 mm** | changed: **the knot slipped. FAIL** |

After unloading and a 2 s watch, the draw-in stays 37 mm and the crossings remain changed.

### Results

- **Highest validated holding load: 10 N.**
- **Worst values through the 10 N stage:**
  - string–string 0.102 mm / 5.3 N;
  - frame 0 mm;
  - grommet 0.056 mm / 10.1 N;
  - machine 0;
  - grip slip 0.70 mm;
  - open hand 0.10 N;
  - Panda–Panda contacts 0;
  - robot on anchor 0 N.
- **During the 20 N slip** (diagnostic stage only): string–string 0.189 mm with a 520 N impact spike, grommet 0.47 mm with a 1149 N spike, frame 0.145 mm, machine 0.314 mm. All overlaps stayed under the 0.625 mm limit.

### Attempts

1. Panda 1 grasp at W 100 mm: planner-infeasible (tray), no motion. Log `run_robot_1.log`.
2. Script error in the pull-direction helper after a successful Panda 2 grasp. Log `run_robot_1b.log`.
3. Panda 2 pulled 2 / 4 / 6 N, then 8 N (slip 0.96 mm). The stop came while easing: **grip slip 1.57 mm > 1 mm**.
   - Log `run_robot_1c.log`, `results/run_robot_attempt3_slip_stop.json`.
   - Checkpoints `robot_attempt3_*`, recording `states_robot_attempt3_slip_stop.pkl`.
4. **Success:** robot tightening limited to 6 N. Log `run_robot_1d.log`, `results/run_robot_1.json`.

### Files

**Checkpoints** (`six_mains/checkpoints/knot_final_assisted/`):
- `loose_parnell_init_1.pkl` and `loose_parnell_settled_1.pkl` (human-assisted);
- `robot_1_after_R1.pkl`, `robot_1_after_R2.pkl` (furthest robot-manipulated, under 6 N);
- **`final_robot_tightened_parnell_released_stable.pkl`** (= `robot_1_after_R4_released`);
- `robot_1_load_5N.pkl`, `robot_1_load_10N.pkl`;
- `robot_1_load_20N_FAILED_slip41mm.pkl`;
- `after_20N_slipped_then_unloaded_NOT_stable.pkl` (renamed so it isn't mistaken for a success);
- recordings `states_init_1.pkl`, `states_robot_1.pkl`.

**Video:** `research_videos/knot_final_assisted/parnell_final_demo.mp4` (see below).

### Limitations

- The crossings were initialised by hand; only the tightening and release are robot actions.
- Only one Panda tightened.
- Robot tightening is limited to 6 N by grip slip; real stringers cinch harder.
- The knot fails at 20 N in this model. The earlier `parnell_g_1` held 20 N at a different site with a tip pre-seat by actuator. Here the wraps are squeezed between two grommet heads (6.2 mm span).
- All grommet, strip and edge dimensions are estimates.

## EXPERIMENTAL: autonomous dual-Panda half hitch at official 5H with corrected geometry (2026-11-30, `experimental/knot_autonomous_final/`). Pull-through NOT achieved; no robot-formed knot, no video

### Setup
- **Code** (all new; nothing shared or earlier modified):
  - `kaf_run.py` runs the validated `kdo_run` / `kdp_run` stage functions unchanged;
  - `kaf_feed.py` / `kaf_feed_cont.py` run `kdo_feed` / `kdo_feed_cont` unchanged;
  - geometry from `knot_final_assisted/kfa_core.py` (estimated M12 grommet, 0.9 mm strip, 3 mm rounded edge, M12 anchor leg on its axis).
- **Robots:** the official placement, no new search.
  - Panda 1: (0.55, −0.20), pedestal 0.495 m, yaw 176.6°.
  - Panda 2: (−0.55, 0.05), pedestal 0.85 m, yaw −20.3°.
- **Initial string: unknotted** (documented initialisation, as in `_o8`):
  - free tail 349.8 mm out of the M13-head mouth, 230 pieces, refined elastic-plastic model;
  - routed up from the mouth and back down above the passage, tip 12 mm above the anchor;
  - no crossing with the anchor (topology signature empty), no wrap, no tuck;
  - Panda 2's open fingers are placed around the tail at t0 (documented init); everything after that is robot motion.

### Planned half hitch (from the official placement plan)
1. H0 grasp.
2. H1 push under the anchor.
3. H2 Panda 1 receives the tip below.
4. H3 sliding-guide handoff.
5. H5r guide release.
6. Pull-through to S ≤ 50 mm.
7. Tuck: the end passes back between the standing part and the anchor (only the reach was planned earlier; not reached here).
8. Tighten, release, then 5 / 10 N loads.

### Physics (unchanged limits, per-step monitor)

**`_a1`: validated stages, now with the corrected geometry.**

| Stage | Result |
|---|---|
| H0 | Panda 2 grasp 40.8 / 36.7 N |
| H1 | tip 59.8 mm under the anchor, signature A− (the first robot-formed crossing) |
| H2 | Panda 1 receive 38.2 / 37.9 N |
| H3 | handoff: guide 0.7 / 1.1 N, slip 0.002 mm |
| H5r | Panda 2 released and clear; Panda 1 slip 0.005 mm |

**H6 unguided pull:** S 290.5 → **194.8 mm** (96 mm; the old geometry gave 58 mm, `_o10`). Stop: **frame overlap 0.641 mm > 0.625** at (U 3.8, V 9.3, W −4.1) at only 4.9 N pull.
- The descending loop leg drapes over the (now rounded) frame top across the anchor span, U −9.5 … +3.8, V 11–13.
- The anchor-into-bare-M12-hole wedge (63–70 N before) no longer occurs.

**`_f1`: coordinated feed from `_a1 after_H5r`** (Panda 2 carries the passage-side leg outside the frame; Panda 1 takes up slack force-limited; plan `feed_plan_c1b`). S 290.5 → **218.8 mm** with no tail on the frame top. Stop: Panda 1 out of continuous-IK reach during take-up (as in old `_f2`).

**`_f1c`: same branch, Panda 1 regrasp.** Panda 1 releases the tail to regrasp lower, and the **tail springs 36.4 mm away** (old geometry: 3.4 mm). Guard stop; no regrasp.

**Worst values:**
- frame overlap 0.641 mm (the `_a1` stop);
- string–string 0.172 mm;
- grommet 0.066 mm;
- machine 0.457 mm (the freed tail in `_f1c`);
- slip ≤ 0.221 mm;
- open hand ≤ 0.51 N;
- Panda–Panda contacts 0.

### Classification

| | Result |
|---|---|
| Planner-feasible | push, receive, handoff, release, feed cycle 1 (yes); pull-through completion and tuck (not reached) |
| Physically executed | H0–H5r (again validated, corrected geometry), unguided pull to S 194.8, feed to S 218.8 |
| Robot-formed half hitch | **NO** (only the first under-anchor crossing, A−) |
| Robot-formed Parnell | **NO** |
| Tightened stable knot | **NO** (from robot formation) |

### Result

- The corrected geometry removes the M12 wedge and gets the unguided pull 38 mm further.
- But S ≈ 195–220 mm remains the barrier:
  - **without loop control**, the loop leg drapes over the frame top;
  - **with loop control** (feed), Panda 1 runs out of reach, and its regrasp frees a tail that springs away.
- The same barrier was seen in every earlier method (guide 196–255, finger hold 198–211, feed 203–220).

### Smallest realistic intervention that would address it (not applied; needs approval)

**Clear the workspace below and outside the 5H frame.** The four-mains string tray (`fc_tray_body` / `fc_tray_top`, at racket height about 55 mm beyond the frame) is the dominant planner rejection in every grasp, take-up and carry scan here and in earlier runs. It stands in for the spare-string support during main stringing and plays no part in the tie-off.

With it lowered or removed for the tie-off, Panda 1 could take up along the direction that keeps the passage leg off the frame top, and regrasp without releasing far from the anchor. A shorter loop at the push also becomes reachable.

Alternative: a regrasp in which Panda 2 holds the tail tip while Panda 1 changes grip (needs a new planned carry; not planned here).

### Paths and runtime
- **Checkpoints** (`six_mains/checkpoints/knot_autonomous_final/`):
  - `dual_a1_after_H0/H1/H2/H3/H5r.pkl`, `dual_a1_at_stop.pkl` (S 194.8);
  - `dual_f1_at_stop.pkl` (S 218.8, the furthest controlled state);
  - `dual_f1c_at_stop.pkl`;
  - recordings `states_a1`, `states_f1`, `states_f1c.pkl`.
- **Results:** `experimental/knot_autonomous_final/results/run_a1.json`, `run_f1.json`, `run_f1c.json`; logs `run_*.log`; probe `probe_s.py`.
- **Video:** none (no robot-formed knot).
- **Runtime:** physics 9.5 + 12.7 + 4.3 min; probes about 3 min.

## EXPERIMENTAL: autonomous 5H half hitch with the string tray LOWERED (2026-12-01, `experimental/knot_autonomous_final/`, tags `_t1`–`_t4`). Pull-through improved but NOT completed; no robot-formed knot, no video

### Tray change (approved by the user for the tie-off only)
- **Independence check:** `fc_tray` is its own worldbody body with no joint. Its four legs are visual only (contype 0). It has no equality or exclude with the TF7000, the racket supports or the clamps; its only exclude is with its own start guide (`fc_start_guide`).
- **Change** (`kaf_tray.py`, a wrapper on the already-patched `scene_fc.build_spec`; experimental scene only): tray and start guide **lowered 0.35 m** (top 1.041 → 0.691 m), legs shortened so they still reach the floor. A removal option exists but was not needed: the feed planner and the Panda 1 reach probe give identical results for lowered and removed.
- **Unchanged:** TF7000, supports, clamps, corrected `kfa_core` geometry, string physics, all monitor limits, robot placement and controllers.

### Workspace gain (planner, `probe_p1reach.py`, from `_a1 after_H5r`, straight pad moves, continuous IK plus collisions)

| Panda 1 pull direction (from +W toward V) | Tray in place | Tray lowered |
|---|---|---|
| −30° (outward, down) | 300 mm | 300 mm |
| −15° | 65 mm | 300 mm |
| 0° (straight out of the frame) | 50 mm | 300 mm |
| +15° … +60° | 5–20 mm | 300 mm |
| +75° | 5 mm | 295 mm |

Straight down (−90°) is unchanged at 30 mm: Panda 1's finger meets the TF7000 clamp-B base.

**Feed plan** (`kdo_feed_plan`, unchanged logic): with the tray in place, 1 cycle to a planned S of 210 mm; with it lowered, 2 cycles to 160 mm (`feed_plan_tlow.json`). The cycle-2 grasp that the tray used to block (`p2_link6 on fc_tray_body`) is now feasible.

With Panda 1 taking up slack **outward** (`feed_plan_tlow_out.json`, take-up (V, W) = (0, 1)), cycle 3 is still blocked in every variant, for reasons that have nothing to do with the tray:
- `tf7000_pad_head_R` / `post_head_R` / `bar`;
- the racket ring;
- carries that would tension the strand;
- Panda 1 / Panda 2 clashes.

### Physics (unchanged limits, per-step monitor)

| Run | From | What | Result |
|---|---|---|---|
| `_t1` | `_a1 after_H5r` | unguided Panda 1 pull, outward (target V −60, W 250) | S 290.5 → **207.2**. 9.9 N force stop. The loop drapes onto the frame top again (U 12.7, V 10.6, W −4.2), frame force 321 N at overlap 0.54 mm. No better than the old downward pull (194.8). |
| `_t2` | `_a1 after_H3` | guided outward pull (Panda 2 sliding guide), then guide release | Guide finger loaded to 20 N. S 290 → 256.5 (11.5 N force stop). **Safety stop:** open hand 4.52 N (> 1 N) while the guide opened. Not repeated. |
| `_t3` | `_a1 after_H5r` | 2-cycle feed, Panda 1 take-up **outward** | **F1 complete** (the first robot feed cycle completed at this site). S 290.5 → **215.9**. Panda 2 release: tip moved 0.07 mm, Panda 1 slip 0.001 mm (cf. 36.4 mm springback in `_f1c`). F2 (planned on the *predicted* loop) stopped by the planner: Panda 2's hand would touch the live loop. |
| `_t4` | `_t3 after_F1` | cycle 2 re-planned on the **live** string (`feed_plan_t3_live2.json`: grasp sX 120, feed 55.6, P1–P2 30 mm), then snug pull | Panda 2 closed on nothing (0 / 0 N). The loop lies 0–8 mm outside the frame wall at the grasp point, and the fingers, approaching toward the frame, push it aside. Stopped. |

**Worst values (`_t1`–`_t4`):**
- frame overlap 0.54 mm;
- string–string 0.18 mm;
- grommet 0.14 mm;
- machine 0;
- grip slip 0.75 mm (`_t3` F1);
- open hand 4.52 N, which is the `_t2` safety stop (≤ 0.64 N otherwise);
- Panda–Panda contacts 0.

### Classification

| | Result |
|---|---|
| Robot-formed crossings | the A− under-anchor crossing (H1 push, `_a1`) |
| Best controlled pull-through | S 215.9 mm after F1 (`_t3`), with all hands stable; furthest uncontrolled: 194.8 (`_a1`) |
| S ≤ 50 mm | **NO** |
| Robot-formed half hitch | **NO** |
| Parnell | **NO** (not attempted) |
| Video | none (no knot) |

### Remaining blocker
- Lowering the tray removes Panda 1's outward reach limit. It also lets a feed cycle finish with a clean Panda 2 release, which fixes the uncontrolled-release problem.
- The pull-through is still limited by **Panda 2's access to the shrinking loop**. After the first feed the passage-side leg lies within about 8 mm of the frame outer wall. That is between the frame and the TF7000 head pad / post (`tf7000_pad_head_R`, `post_head_R`), where:
  - grasps approaching toward the frame push the string away;
  - other approaches collide with the head pad, the ring or Panda 1;
  - carries would tension the strand.
- Smallest realistic next step, not applied: a grasp primitive for a strand lying against a wall (a sweep that lifts the leg off the wall with one closed finger before closing, or an approach tangent to the wall). A shorter initial tail would also help, since fewer feed cycles would be needed. Both are controller changes, not hardware.

### Paths and runtime
- **Checkpoints** (`six_mains/checkpoints/knot_autonomous_final/`):
  - `dual_t1_after_H6u.pkl` (S 207);
  - `dual_t2_after_H4g.pkl`, `dual_t2_at_stop.pkl`;
  - **`dual_t3_after_F1.pkl`** (S 215.9, the furthest fully controlled state);
  - `dual_t3_at_stop.pkl`, `dual_t4_at_stop.pkl`;
  - recordings `states_t1`–`states_t4.pkl`.
- **Code:** `kaf_tray.py`, `kat_run.py`, `kat_feed.py`, `kat_feed_cont.py`, `kat_feed_plan.py`, `kat_feed_plan_out.py`, `probe_tray.py`, `probe_p1reach.py`.
- **Results:** `results/run_t1`–`t4.json`, `feed_plan_tlow` / `trem` / `tlow_out` / `t3_live2.json`, `p1reach_*.json`; logs `*.log`.
- **Runtime:**
  - physics: 4.6 + 2.7 + 23.7 + 2.2 = 33 min;
  - planners and probes: about 45 min, over the 20 min budget because the feed planner takes 7–12 min per run.
