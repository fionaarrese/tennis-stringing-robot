# Milestone 1: one main string (M08) with the new slim gripper

A separate folder. Nothing in the existing simulations, racket models, results or videos was changed.
The Menagerie Panda files are untouched: the new fingertips exist only in the models built here, so
the original gripper is still available (`gripper="panda"`).

**Result: all 7 steps passed in the MuJoCo physics simulation**, with zero robot contacts with the racket.
That claim holds for the simplified string model described below.

## How to run (one at a time; each uses one CPU core and little memory)

```
.venv\Scripts\python.exe main_string\gripper_tests.py      # gripper tests A-F (~6 min)
.venv\Scripts\python.exe main_string\main_string_run.py    # the milestone in physics (~3 min)
.venv\Scripts\python.exe main_string\make_media.py         # comparison image, screenshots, video (~3 min)
.venv\Scripts\python.exe main_string\scene_main.py         # saves scene_main_string.xml to look at in the viewer
```

| File | What it does |
|---|---|
| `slim_gripper.py` | the new fingertips (visual + collision, grip grooves) and the force-limited grasp |
| `scene_main.py` | the scene: turntable racket at 90°, gripper, string, feeder tube, optional installed strings |
| `ms_core.py` | IK, collision-aware planning (model without the string), physics execution and measurements |
| `gripper_tests.py` | tests of the gripper before stringing |
| `main_string_run.py` | the milestone sequence |
| `make_media.py` | images and the video |
| `results/` | `gripper_tests.json`, `main_string_log.json` (results log), recording, pictures |
| `videos/main_string_M08.mp4` | 28 s demonstration video |

## 1. The new gripper (as approved)

| | Original Panda fingers | New slim fingertips |
|---|---|---|
| Tip width along the string | 17 mm (finger body 21 mm) | **5 mm** |
| Tip thickness, each finger | about 8–9.5 mm | **2 mm** |
| Both fingers closed on a 1.25 mm string | 20.2 mm | **5.2 mm** |
| Slim length | — | **22 mm**, then a 20 mm taper to an 18 × 9 mm adapter |
| Finger length | 54 mm | 60 mm |
| Grip | position servo (≈0.1 N on a 1.25 mm string in MuJoCo) | **force-limited grasp, 30 N** |
| Grip grooves | none | two crossing grooves, 0.8 mm wide, 0.4 mm deep, in the 6 mm pad |

Modeling notes:
- **Grooves:** MuJoCo has no V-shaped primitive, so each groove has square edges of the same width
  and depth. The string rests on the two edges, as it would in a V.
- **Grasp:** the real Franka Hand grasps with a set force. The Menagerie actuator is a soft position
  servo, so for the new gripper it was replaced by a stiff servo whose force is capped at the grip
  force. The fingers squeeze with exactly 30 N.
- **Closing speed:** the fingers close over 0.3 s, like a real gripper's limited finger speed.
  Slamming them shut in one step shot the light string out of the grip.

Picture: `results/gripper_comparison.png` shows both grippers in the same pose, with the same
orthographic camera and scale, including a 10 mm scale bar.

## 2. Gripper tests (`results/gripper_tests.json`)

| Test | Result |
|---|---|
| A. Opening / closing | Fully open: 80 mm between the fingertips (Franka stroke). Open for the string: 4.2 mm. Fully closed without a string: 0 mm. |
| B. Grasp – hold – release, physics | Grip 30 N per finger. A 10 mm push moves the tip 9.95 mm, so the string slips **0.03 mm** in the grip. After release and lift the string moves **0.11 mm**. The fingers don't bump the string before closing. |
| C. Grip strength, physics (string pulled back with a slowly growing force) | 30 N grip holds **6.1 N** of pull before 0.5 mm of slip; 10 N grip holds 1.8 N. |
| D1. Fit, mains stage: pinch every main along its whole length, with all 15 other mains installed (230 positions) | Original: **0 / 230**, every one hits a neighbouring main. Slim: **230 / 230**. |
| D2. Fit, cross stage: pinch cross C10 in every gap, with 16 mains + C01–C09 installed (17 gaps) | Original: **0 / 17**. Slim: **17 / 17**. |
| E. Reach, M08 and M09 (IK + collision): outside the head hole, every 20 mm inside, outside the throat hole | **25 / 25** poses each. Both straight paths can be planned: the push at the head hole, and the whole 319 mm pull inside. |
| F. Physics replay of the 319 mm path along M08 inside the racket | **0 contacts**; the pad stays within 0.5 mm of the planned path. |

### Notes on test C

The simple friction estimate is 2 × 0.25 × grip force: 15 N for a 30 N grip. The simulation gives
less. MuJoCo's friction is "soft" and lets a gripped object creep slowly even below the friction
limit. MuJoCo's `noslip` option, which removes that creep, became unstable here (a 100 kN spike), so
it was not used.

6 N is still far more than this milestone needs: a loose string sliding through a tube and two holes
takes much less than 1 N. Long real pulls of several metres of string will need more, which should
be measured on a real fingertip (bench test).

### Note on the grooves

In the simulation the string first seats in the groove (0.48 mm per finger), then rides onto the
groove's lower edge after about 0.15 s. It stays gripped at 30 N, with brief dips. A real groove
should hold the string. This is most likely MuJoCo's soft contact letting it slip over a 0.4 mm edge.

## 3. Milestone: insert main M08 (`results/main_string_log.json`)

**Setup.** The racket lies flat on the turntable, turned **90°**, so the central mains run across in
front of the robot; the robot base is unchanged from the earlier studies. The racket is empty, since
M08 is the first main to be strung. The string comes from a feeder tube outside the head end of the
main.

**How the robot grips.** All grasps are pinches from above: the string lies across the finger pads.
Nothing attaches the string to the hand, and nothing is teleported. Every new grasp is planned from
where the string really is in the simulation.

| Step | What happened (physics) |
|---|---|
| 1. Grasp outside, 15 mm from the tip | Gripped 14.6 mm from the tip, 30 N per finger, no bump before closing |
| 2. Push through M08-head | 4 push strokes (31, 15, 15, 15 mm): grasp, push, release, slide back. Tip moved 30.8, 15.0, 14.9, 15.0 mm; slip ≤ 0.16 mm per stroke. **41 mm of string inside the racket.** The fingers stay ≤ 20 mm from the hole while pushing, so the string can't buckle (bend ≤ 1.3°). |
| 3. Release | String moved only 0.04 mm; it rests in the hole (on the hole wall) |
| 4. Regrasp inside | 30 N grip, no bump; 36 mm of string ahead of the fingers |
| 5. Pull across the head | **284 mm in one continuous move, no regrasp needed**; total slip 0.36 mm. The rest of the string follows through M08-head and the feeder. |
| 6. Push through M08-throat | One push; the tip found the 4 mm hole (string ≤ 1.37 mm from the hole axis) and comes out **19 mm** |
| 7. Release and check | String runs through **both holes**, tip 19 mm out of the second hole. Robot contacts with the racket or feeder: **0**. |

In total: 5 grasps and 58 s of simulated time, about 3 minutes to compute.

Pictures:
- `results/milestone_screens.png` and `results/shot_1…6_*.png`: the key moments, rendered from the
  recorded states.

Video:
- `videos/main_string_M08.mp4`, 28 s, rendered directly from the recorded physics states:
  - nothing is re-simulated, cut, or faked;
  - every speed-up is labeled (2–4×);
  - the opening close-up is labeled "still frame, camera moving".

## 4. One arm or two?

For this main, **one Panda was enough**: it reached both holes and the whole line, and it pulled
284 mm without a single regrasp. A second arm brings no advantage for this step.

It could still help later, for:
- pulling long lengths of string hand over hand without letting go;
- the outside work at the throat (see next steps).

That remains to be tested; there is no evidence yet that it is needed.

## 5. Simplifications (please read before quoting the results)

- **String model.** 56 rigid pieces of 10 mm joined by ball joints with a bending spring, using the
  stiffness of a 4 GPa polyester string (estimate). The string bends and sags realistically, but it
  cannot stretch or twist under load, and it doesn't fray or curl.
- **Numerical tricks** (they don't change sag or bending, only how fast the string swings; all
  motions here are slow):
  - Each piece has **100× the real mass**, with 99% of its weight removed by gravity compensation.
    The string still sags like a real one. Without this, a 17 mg piece can't resist a 30 N squeeze
    in MuJoCo's soft contact model.
  - Small joint inertia ("armature") and damping on the string joints, for stability.
- **Friction values are estimates:** 0.25 steel–string, 0.30 string–frame hole, 0.05 for the feeder
  tube. Holes are plain 4 mm channels; the plastic grommets and the hole edges, where a real tip can
  catch, are not modeled.
- **String sensing is ideal.** The planner reads the string position from the simulation. A real
  robot needs a camera, or a touch check, to find the tip at ±1 mm.
- **Feeder.** The string supply is a straight tube with almost no friction. Pulling metres of string
  off a real reel and through the frame will take more force.
- **Contact detection: two MuJoCo behaviors found and avoided.**
  - MuJoCo 3.15 missed contacts between the string and two parallel capsule bars beside it, so the
    feeder walls are boxes.
  - A body's contact-search box must be centred on its geometry, so every string piece's body is
    placed at the piece's centre.
- **Not done yet:** tension, clamps, the first main's tie-off, and all other mains and crosses.

## 6. Next steps

1. **The second main of the same string (M07 or M09).**
   - Outside the throat, the string must loop from M08-throat into the neighbouring throat hole,
     **from outside**.
   - The earlier check found the throat holes M04–M13 hard to reach from outside for the standard
     hand, because of the bridge.
   - Test whether the slim fingers can do this insertion in the throat opening. It is the most
     likely difficult step.
2. **Run the same sequence with neighbouring mains installed** (all 16 mains in order), using the
   fit result D1 (230/230) as the starting point.
3. **Pulling long string lengths**, and whether the string slips back between grasps. That decides
   whether a second arm or a simple clamp is needed.
4. **Bench test of a real fingertip:** grip force, the groove, and slipping on a real 1.25 mm string.
