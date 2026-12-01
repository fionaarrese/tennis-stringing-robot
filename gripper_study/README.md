# Gripper and hardware feasibility study: cross string C10

A separate experiment folder. Nothing in the existing simulation (racket v3, `build_scene.py`,
`reachability/`, `turntable/`, `strings/`) is changed; these scripts only *import* from it.

## Question

Can a Franka Panda grasp, release and regrasp a **1.25 mm string** *inside* the racket, with the
other strings already installed, to complete one cross string (C10)? If the standard gripper is too
big, what should be used instead?

## How to run

```
.venv\Scripts\python.exe gripper_study\c10_sequence.py        # plan every setup x racket state (~1 h)
.venv\Scripts\python.exe gripper_study\verify_physics.py      # replay the successful plans in physics
.venv\Scripts\python.exe gripper_study\render_gripper_shots.py
.venv\Scripts\python.exe gripper_study\make_figures.py
```
Quick single test: `c10_sequence.py slim mains_crosses` (or `panda` / `needle`, and `empty` / `mains`).

| File | What it does |
|---|---|
| `study_setup.py` | builds the scene: turntable racket at 0 deg, string obstacles, gripper variants, comb, second arm, IK, collision check |
| `c10_sequence.py` | plans the full C10 sequence for every setup and racket state |
| `verify_physics.py` | replays the successful plans with motors, gravity and contacts |
| `render_gripper_shots.py` | screenshots of the grippers inside the racket |
| `make_figures.py` | footprint, gap-width and results figures |
| `results/` | `sequence_results.json`, `physics_results.json`, `plans.pkl`, all pictures |

## Setup

* Racket v3 (Blade 98 16x19 v9 reconstruction) lying flat on the turntable at 0 deg, robot base at
  (+0.30, -0.10) m, as in the turntable study. Cross C10 runs across the head at x = 8.9 mm, from hole
  C10-y (robot side) to hole C10+y. The holes are 4 mm wide and the frame is 9.2 mm thick there.
* **Racket states** (installed strings are fixed 1.25 mm collision capsules):
  * *empty*: no strings;
  * *mains*: all 16 mains, straight, in the string plane;
  * *mains + crosses*: the 16 mains plus C01 to C09, the crosses strung before C10, woven over and
    under the mains (±1.25 mm). C09 is only 10.2 mm from C10.
* **Grippers**:
  * *standard*: the Franka Hand fingers, using the Menagerie collision shapes. The part that reaches
    down between the strings is 17 mm wide along the string, and the two fingers closed on the
    string are 20 mm across. The finger body above it is 21 mm wide.
  * *slim tweezer fingers*: **a design proposal, not an existing product**. The Franka Hand
    fingertips are meant to be exchanged, and Franka mentions 3D-printed ones. Each finger is a
    blade 8 x 4 x 45 mm ending in a tip 4 x 1.5 x 15 mm. The sizes are my estimates of what is
    needed, not tested hardware.
  * For comparison, a human index fingertip is about 14–15 mm wide: the published mean DIP-joint
    width is 13.8 mm for women and 15.4 mm for men. Its thickness (~12 mm) is an assumption.
* **Setups compared**:
  1. one Panda, standard fingers;
  2. one Panda, slim fingers;
  3. two Pandas. 3a has standard fingers and 3b has slim fingers. Arm A is the existing robot; arm B
     stands on the +y side, at the position found by a small search. Arm A does the C10-y side and
     arm B the C10+y side, and the arms hand the string over in the middle without letting go;
  4. one Panda, standard fingers, plus an **auxiliary "shed comb"**. This works like the shedding
     motion of a weaving loom: thin pins push every main that C10 must pass over **down** by
     2.5 mm, and every main it must pass under **up** by 2.5 mm, at 6 mm from the C10 line on the
     unstrung side. A straight needle (2 mm wide, 330 mm long, an estimate) can then be pushed
     across the whole racket in one line. All robot work stays outside the racket.

## The C10 sequence that is checked

1. Grasp the string outside the racket, holding it like a pencil, with its tip pointing along the hole.
2. Push the tip through C10-y. It stops just inside the frame.
3. Release and back away.
4. Regrasp from **inside**: the fingers come down from above, open, beside the string, and pinch it.
5. Weave across. In every gap between two mains (a "cell"), the fingers pinch the string. They then:
   1. raise or lower it so the tip will pass **over or under** the next main (1.75 mm above or
      below it, which leaves 0.5 mm clearance);
   2. push it forward, release it and slide back;
   3. repeat until the tip is far enough into the next cell to be grasped there.

   This is how a person weaves a cross by hand.
6. Insert the tip into C10+y from inside, pushing until it sticks out far enough to be grasped outside.
7. Regrasp it outside C10+y and pull it through by 100 mm.

Setup 4 replaces steps 1–6 with needle strokes pushed from outside C10-y. The robot then pulls the
needle, and the string behind it, out at C10+y.

**Checks.** Every move is either:
- a straight Cartesian line, solved by IK every 1 mm to 0.5 mm and 0.5°, with a collision check
  every 2 mm; or
- a collision-checked joint-space move between stations, checked every 0.02 rad. A simple planner
  tries up to 15 IK start guesses, then a detour from above.

A step fails if IK fails, or if any robot part or the held string/needle touches:
- the frame;
- a string;
- the comb;
- the table;
- the other arm;
- the robot itself.

Plans that pass are then **replayed in physics** (`verify_physics.py`), with motors, gravity and
contacts. They count as verified only if there are zero contacts and the finger pads stay within
1 mm of the plan.

## Simplifications and limits (please read before using the numbers)

* **The string is rigid** between the finger pads and its tip, and the rest of it is not modeled.
  A real string bends, so it can follow the weave behind the gripper (the reason this model works
  at all), but it also sags, twists and springs back. That is not simulated.
* **Installed strings are fixed and straight** (mains) or simple zigzags (crosses). In reality mains
  move about 1 mm when touched, which makes small collisions less serious, but it also means the
  gaps are not exactly where the model puts them.
* **Released string**: after the gripper lets go, the string is assumed to stay where it was.
  Friction and tension are not modeled. The fingers are not collision-checked against the string
  they are about to grasp; the open fingers are 2 mm away from it on each side by construction.
* **The held string/needle is not checked against the robot's own links**, only against the
  racket, strings and comb.
* **Shed comb**:
  * the main deflection (2.5 mm), the pin size and the needle size are estimates;
  * the force is not simulated. A rough estimate (mine, not measured) is 245 N string tension ×
    2.5 mm × (1/160 mm + 1/160 mm), or about 8 N per main, so about 120 N for 16 mains;
  * the crosses already installed are not moved by the comb in the model.
* **Slim fingers**: the stiffness, grip force and wear of a 1.5 mm thick fingertip are not analyzed.
  It is a geometric design target, not a finished part.
* **Tension** is ignored: no string is tensioned, and the turntable clamps are not modeled.
* **One cross only**: only C10, the middle cross, is studied. Crosses near the top and bottom of the
  head have shorter gaps at the frame and different hole angles.
