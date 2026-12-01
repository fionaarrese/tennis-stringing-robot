# TF7000 stringing machine in MuJoCo (with the Wilson Blade 98 v3 and the Panda)

A simplified Tecnifibre TF7000 replaces the temporary racket stand of the earlier simulations: a fixed
racket on a grey post, with the turntable angle set by hand. The racket now sits in the machine's
rotating cradle, held by 6 supports. The cradle turns on a real MuJoCo hinge and can be locked at any
angle. Two clamps and a tension head are separate movable parts.

Nothing existing was changed. The racket files, milestones 1–2, the earlier experiments and the videos
are untouched. This folder only adds new files.

**Validation result: all checks pass** (`results/validation.json`, `"all_ok": true`).

| Output | File |
|---|---|
| Complete machine with the racket and the Panda (4 views) | `results/tf7000_overview.png`, `results/tf7000_hero.png` |
| Close-ups: cradle, supports, clamps, tension head | `results/tf7000_cradle_clamps.png` |
| Video: the racket turning 180° (8.7 s) | `videos/tf7000_rotation_180.mp4` |
| Validation (all numbers) | `results/validation.json` |
| Robot placement study (18 placements, 70 holes each) | `results/access_study.json` |
| Machine model / scene / checks / media | `tf7000.py`, `scene_tf7000.py`, `validate_tf7000.py`, `access_study.py`, `make_media_tf7000.py` |

## Sources, and what is confirmed vs estimated

- **Confirmed (TF7000 user's manual, as quoted by you):** the overall size in the table below.
  - I could not open the manual myself: manualzz.com returned HTTP 403.
  - The same 105 × 53 × 35 cm is listed for the sister model TF 6000 on
    [tennisnuts.com](https://www.tennisnuts.com/tecnifibre-tf-6000-electronic-1249060.html).
  - That listing also describes the mechanical layout I followed: a 6-point mounting system, clamps
    that swivel 360°, a manual turntable lock, and an electronic tension head.
- **The reference image did not come through** with the request. Shapes and proportions are therefore
  based on a generic TF-style machine: a red body, a black turntable and the tension head at one end.
- **Everything else is an estimate.** Each one is marked `estimate` in `tf7000.py` (the `DIMENSIONS` list).

| Dimension | Value (mm) | Status | Note |
|---|---|---|---|
| Machine length | 1050 | **confirmed** | |
| Machine width | 530 | **confirmed** | modelled as the foot at the back end |
| Machine height without stand | 350 | **confirmed** | top of the tension head |
| Stand height | 730–850 | **confirmed** | a build setting; the model uses 730 |
| Total height | 1080–1200 | **confirmed** | model: 730 + 350 = 1080 |
| String plane above the machine bottom | 315 | estimate | → string plane 1045 mm above the floor |
| Turntable axis | — | estimate | under the center of the racket head (as before) |
| Turntable hub | radius 100, 15 high, starts 170 up | estimate | |
| Cradle bar | 545 long, 70 wide, 25 high, 105 below the strings | estimate | carries the clamp rail |
| Support pads (6) | 8 wide; top 4.5 below the string plane | estimate | low pads, see below |
| Support posts | 8 outside the frame | estimate | |
| Tension housing, low part | top 240 above the machine bottom | estimate | the handle swings over it |
| Tension gripper | jaws 535 from the axis, at string height | estimate | 26 mm beyond the handle's swing circle (509 mm) |
| Puller stroke | 80 | estimate | not published |
| Clamp rail travel | −215 to +160 along the racket | estimate | stops before the supports |
| Clamp cross travel | ±170 across the racket | estimate | |
| Clamp jaws | 4 × 6 × 12, 30 N per jaw | estimate | |
| Clamp tower | radius 5 | estimate | |
| Robot pedestal | 300 × 300, 495 high | estimate | so the racket is 0.55 m above the robot base, as before |

## What is functional and what is only visual

| Part | Functional in the simulation? | How |
|---|---|---|
| Red body, pedestal, stand, foot | fixed, **collides** (no joint) | the robot and the racket can hit it |
| Black cradle (turntable) | **functional** | hinge joint, 360°+, servo-driven, lockable at any angle |
| Turntable lock (brake) | **functional** | a joint constraint "angle = value", switched on/off |
| 6 mounting supports (pads, lips, posts, arms) | fixed to the cradle, **collide** | turn with the cradle; the racket is welded to the cradle |
| Racket (Blade 98 v3, 70 holes) | turns with the cradle | unchanged geometry and collision pieces; 0.305 kg |
| Clamp bases A and B | **functional** | slide along the rail, slide across, swivel 360°; each joint lockable |
| Clamp jaws (2 per clamp) | **functional** | open/close with a 30 N force limit; hold by friction (not yet tested on a string) |
| Tension puller carriage | **functional (motion only)** | slide joint along the pull direction, 80 mm stroke, position control |
| Tension gripper jaws | **functional** | open/close with a force limit |
| Tension control (target tension, sensing) | **not implemented** | as requested |
| Brake lever, clamp levers, control panel, rail strip | **visual only** | no joint, no collision |
| Stand height adjustment | **setting only** | chosen when the model is built, not a joint |

## Validation results

**1. Racket mounted correctly**
- The racket is a body inside the cradle with no joint of its own, so it is welded to the cradle.
- All 70 holes are present, and the racket mass is 0.305 kg.
- The 12 pad and lip surfaces touch the frame with gaps of 0.0–0.11 mm and no overlap.
- There are 0 contacts at rest.

**2. The supports do not block any stringing path.** Each path is a corridor checked against every
machine part, with the clamps in their default spots.

| Path | Number | Blocked | Closest machine part |
|---|---|---|---|
| Hole bores | 70 | 0 | 3.7 mm |
| Straight approach outside each hole (60 mm) | 70 | 0 | 2.9 mm (head and side posts) |
| Mains across the bed | 16 | 0 | 1.0 mm (M07/M08 pass *between* the open clamp jaws, as intended) |
| Crosses across the bed | 19 | 0 | 9.4 mm |
| Loops outside the frame between neighbouring holes | 70 | 0 | 3.9 mm |

The pads sit 2.5 mm below the bottom of the holes. That way the string loops that run along the
outside of the frame pass above them, including the centre loop between M08-head and M09-head, which
crosses the head support.

**3. The turntable rotates smoothly (physics, 13 s).** The sequence was: unlock, turn 90° → 270°
(half a turn), lock, push, unlock, turn on to 450° (a full turn completed), then go to 135° and lock.

| Check | Result |
|---|---|
| Peak speed | 84°/s, smooth start and stop |
| Largest error between command and turntable | 0.08° |
| Lock at the chosen angle (135°) | error < 0.001° |
| Locked turntable pushed with 5 N·m (a 30 N push at the racket tip) | moves 0.004° |
| Racket and clamps moving on the cradle while turning | 0.0009 mm (welded / locked) |
| Red machine body, stand, robot pedestal | moved 0.000 mm (stationary) |
| Contacts between turning parts and anything else | 0 |

A first version of the controller lagged up to 11° behind its command, because the damping that keeps
it smooth also makes it trail the target. A stiffer servo plus velocity feed-forward fixed this: the
command is shifted ahead by exactly that lag.

**4. The robot and the turning racket.**
- The handle end sweeps a circle of 509 mm radius around the axis, while the robot's base stands
  316 mm from it. So the arm must keep out of the racket's path while the racket turns.
- The study found a **park pose**: shoulder pitched back, elbow folded.
- In that pose, the closest approach over a full 360° turn, checked every 1°, is **30.7 mm**, between
  the cradle bar and the robot's shoulder link at 153°.
- In the physics run there were 0 robot contacts.

**5. Clamps and tension head.**
- **Clamp A** moved from main M07 to cross C10: it slid across, swivelled 90° and was locked there.
  It then went back, with no frame contact.
- **Jaw position:** the jaw center lands on the string line with 0.000 mm error.
- **Jaws:** they close (gap from 8.25 to 2.58 mm) and open again.
- **Locked clamp B under a 30 N pull:** it moves 0.10 mm. The lock is a stiff constraint, not an
  infinitely rigid one.
- **Puller:** it reaches the full 80 mm stroke.
- **Tension gripper:** it is exactly at string height, on the machine axis, 538 mm from the turntable axis.
- **String angle:** a main string running from its outer hole end to the gripper meets the machine axis
  at up to 14°. That is normal for a fixed tension head.

## Robot placement: old vs new

| | Earlier simulations | **TF7000 scene** |
|---|---|---|
| Racket support | grey post, racket fixed in the world | TF7000 cradle (hinge, lock, 6 supports) |
| String plane above the floor | 0.55 m (robot on the floor) | **1.045 m** (machine on its 730 mm stand) |
| String plane above the robot base | 0.55 m | 0.55 m (robot on a 495 mm pedestal) |
| Robot base (x, y) from the head center | (0.30, −0.10) | (0.30, −0.10), re-checked |
| Holes reachable, straight push without collision | 53/70 (reachability study: racket at one fixed angle, no machine) | **59/70** (turntable at the best of two angles per hole, machine included) |
| Holes verified in physics | 53/70 | **59/70** |

I did not assume the old position was still best; I tested 18 placements
(x 0.30/0.38/0.46, y −0.10/0.00, string plane 0.45/0.55/0.65 m above the base):
- **Best kinematic score:** 60/70, at (0.38, −0.10, 0.55 m) and five other placements.
- **That placement in physics:** only 58 of those 60 passed. At M13-head and M14-head the probe touches
  the frame edge while the arm lags behind its path.
- **Old placement:** 59/70, all 59 confirmed in physics, so **I kept it**.
- **Trade-off:** its park clearance is the smallest that still passes (30.7 mm). The 0.38 m placement
  would give 49.6 mm. If the extra margin matters more than the one hole, (0.38, −0.10) is the
  alternative.
- **Height:** a lower setup (string plane 0.45 m above the base) is clearly worse, at 29–58 holes, and
  most of those placements have no safe park pose.

**What changed because of the machine:**
- **Head holes are done with the racket turned to 270°.** At the milestones' 90°, the head of the
  racket points at the tension head, and the robot's hand would hit the tension head when inserting
  into M08-head or M07-head.
- **The 10 unreachable holes are throat holes of the central mains (M04–M13).** They are blocked when
  entered *from outside*: the hand would hit the frame or the cradle hub. In our mains sequence the
  string goes through the throat holes *from the inside out*, as in milestones 1–2, so this does not
  block the plan. It is still a limitation.

## Limitations (in simple words)

- **Shape is approximate.** Only the overall size comes from the manual; the reference image was
  missing. Every inner dimension is an estimate, and the parts are boxes and cylinders.
- **The racket is welded to the cradle.** In reality the supports clamp the frame. The model does not
  compute clamping forces or how the frame deforms.
- **Low support pads.** The pads are lower than real ones, below the holes, so no string path is
  blocked. A real stringer would instead set taller pads between the holes.
- **The clamps were never tested holding a string.** They have open/close and lock, and they are
  placed on the M07 and M08 lines. Real tension is 200+ N, so the 30 N jaws and the 0.10 mm lock
  deflection at 30 N will need checking later.
- **No tension control.** The tension head is a gripper on a sliding carriage with position control.
  It has no tension sensing and no tension control, as requested. The string model may need
  improvements before realistic tensioning.
- **The turntable is servo-driven.** The real machine is turned by hand and has a mechanical brake.
  In the model, a servo turns it (standing in for the human or a motor) and a joint constraint acts as
  the brake.
- **Robot access uses the rigid probe.** The study used the earlier reachability study's probe and
  Panda fingers. The slim gripper and the real flexible string are not yet re-run on this machine;
  that is the next step when you ask for it.
- **Not started:** no string tensioning, no robot learning, no additional main strings.

## Re-run

```
.venv\Scripts\python.exe stringing_machine\scene_tf7000.py          # builds the model, writes scene_tf7000.xml
.venv\Scripts\python.exe stringing_machine\access_study.py          # ~85 min, one core
.venv\Scripts\python.exe stringing_machine\access_study.py reverify # physics check of the chosen/old placement
.venv\Scripts\python.exe stringing_machine\validate_tf7000.py       # ~3 min
.venv\Scripts\python.exe stringing_machine\make_media_tf7000.py
```
