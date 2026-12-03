# Methodology

## 1. Scene
- **Racket.** 16×19 head (Wilson Blade 98 geometry reconstructed from the public stringing instructions and product
  photos; `racket_v3/generate_racket_v3.py`). Visual mesh plus convex collision pieces generated from the frame cross-section;
  70 holes with generated entry/exit axes (`racket/hole_data.json`).
- **Stringing machine.** Simplified Tecnifibre TF7000 (`stringing_machine/tf7000.py`, `tf7000_two_rails.py`): turntable,
  racket supports and two clamps (A and B) on independent rails. Clamps translate on their rails and close to a force target.
- **Robot.** Franka Emika Panda from MuJoCo Menagerie (`mujoco_menagerie/franka_emika_panda/`, unmodified). The project adds
  slim steel fingertips with 90° V-groove pads at build time (`main_string/slim_gripper.py`). The arm uses joint-position
  actuators and the gripper a tendon-coupled actuator.
- **Bimanual knot scene.** The same racket and machine with a second Panda on its own pedestal next to the frame
  (`six_mains/experimental/knot_dual_panda/kdp_core.py`, adapted by `knot_integrated_mains/kim_core.py` and
  `knot_simple_overhand/ksho_core.py`; string tray lowered, knot site = exterior 5H hole).

## 2. String model
- **Stringing.** One continuous 3.3 m string of 682 capsule pieces (5 mm, 2.5 mm near the ends) connected by ball joints.
  Bending stiffness EI/l per joint (E = 4 GPa, r = 0.625 mm), Kelvin–Voigt material damping, friction 0.25. Inertia is
  scaled for numerical stability (free motion about 14× slower than reality). Sub-chains are welded for efficiency.
  Finger–string contact uses damping ratio 2.0 ("Setting A"), which removed grip chatter (±0.13 mm → 0.0001 mm).
  Code: `two_mains/string_model.py`, configured in `six_mains/six_run.py`.
- **Knot.** Refined model (`six_mains/experimental/knot_physics_refined/kpr_model.py`): **elastic–perfectly-plastic**
  bending hinges (plastic moment M_p = 4/3·σ_y·r³ = 0.0358 N·m with σ_y = 110 MPa, an estimate) and 1.5 mm pieces in the
  knot region; same time step, material constants and limits. An experimental grommet (bore Ø2.2 mm, rounded head) replaces
  the sharp bare-hole edge at the tie-off hole.

## 3. Planning and control
- **Inverse kinematics.** Damped least squares for the 7-DoF arm with configuration continuity along paths
  (`main_string/ms_core.py`; dual-arm variant in `kdp_core.py`).
- **Motion planning on the live state.** Before any physics step, candidate grasp poses, approach / pull / retreat lines and
  joint paths are checked for collisions against the racket, machine, clamps, floor, the other robot and **the current string
  shape as an obstacle**. Cartesian moves are re-checked every two steps during execution.
- **String-aware grasping.** The grasp point and fingertip roll are chosen on the live string (V-grooves aligned with the
  measured string direction); a depth-verified, centred closing; release opens to a planner-checked width; reach-based
  settling waits until string near the next grasp moves less than 5 mm/s.
- **Clamp coordination.** Clamp A holds the free end ("tip holder") while the Panda feeds; clamp B secures the string
  division at M08; a clamp-role exchange later frees clamp B for side B.

## 4. Safety monitoring and validation
Checked at every physics step (0.5 ms); any breach stops the run and saves the state:

| Quantity | Limit |
|---|---|
| String–solid overlap (penetration) | ≤ 0.625 mm |
| Grip slip | ≤ 1 mm |
| Pull force (stringing) | ≤ 4 N |
| Robot (open hand or links) on loose string | ≤ 1 N |
| Robot–solid contact; Panda–Panda contact (knot) | none |
| Open clamp on string | ≤ 2 N |
| Clamped tip motion | ≤ 1.5 mm |

Task-level validation rules (`six_mains/validation.py`) decide whether a step is accepted: for example settling, division
length, loop sizes, clamp drift, and in the knot work the overhand topology (knot determinant = 3) and grip indices.

**Experimental knot setting (documented).** In the knot stages from the independent standing-part grasp onward
(`kbe_j1/_j2`, `kbg_c2/_c3`), the open-*gripper*-on-string limit was raised from 1 N to **1.5 N** in an isolated process
(`--loose-n 1.5`). Arm links and the hand body stayed at 1 N, open-gripper contact above 1 N for more than 0.5 s stopped the
run, and all other limits were unchanged. The 1 N value is a conservative experimental stopping criterion, not a measured
safety or numerical requirement. The default configuration (`LOOSE_N = 1.0` in `kdp_core.py`) is unchanged.

## 5. Four-main sequence
1. **Initial threading** (`six_run.py`, `pull_through_test.py`, `tip_holder_test*.py`, `transition_test.py`): end A through
   M08, carried round the frame to M07-throat and held by clamp A; end B into M09-head.
2. **String division** (`step_L_test.py`): 965 mm fed through M08 in seven planned strokes (L2–L7) until the midpoint sits at
   M08-head; **midpoint clamping** (LC): clamp B closes on M08 while the Panda holds, then holds alone.
3. **Side A** (`m07_test.py`, `nhf_test.py`, `reserve_loop.py`, `m06_test.py`): M07, then "next hole first" to M06 with a
   single moving reserve loop transferred between mains.
4. **Clamp-role exchange** (`side_b_run.py`): clamp A takes over the division so clamp B is free.
5. **Side B** (`experimental/side_b_manual/side_b_mains.py`): assisted end-B preparation into M09-head (virtual hand,
   ≤ 0.3 N on five pieces), then M09 threaded by the Panda (S9A–S9E).

Each step resumes from the previous step's checkpoint (`six_mains/checkpoints/<stage>/after_<STEP>.pkl`) and records
`frames_after_<STEP>.npz` (30 fps).

## 6. Bimanual overhand sequence (selected experiment)
Code: `six_mains/experimental/knot_simple_overhand/`. Topology is measured with the **knot determinant** of the string
(1 = unknotted, 3 = overhand). The *threading index* is the smallest material index *i* for which the string cut at *i* is
already knotted. It shows whether Panda 1 holds the threaded side of the string.

1. **Assisted initialization** (`kbc_run.py`, stage I0): an open, unthreaded 80 mm loop and open grippers are placed by hand.
2. **Tip passage** (K1–K3, `kbc_run.py`): Panda 1 holds the loop, Panda 2 grips the tail with fingers down and pushes the tip
   through the loop plane.
3. **Receiver-first handoff** (`kbe_plan.py`, `kbe_run.py` K4b/K4): Panda 1's grasp on the threaded free end is planned
   *before* anything is released and must lie beyond the threading index. Panda 2 then releases with a **wide 12 mm-per-finger
   opening**, after Panda 1 rolls its wrist 90° about the held string. A 20 mm diagnostic pull must draw string *through* the
   loop (not translate the loop).
4. **Cooperative pull-through** (K5a/K5): Panda 2 pinches the crossing at the hole while Panda 1 pulls in strokes; the
   threading index measures the drawn-through length.
5. **Independent standing-part grasp** (K5s/K5v, `kbe_run.py`): Panda 2 leaves the two-strand pinch (wide open, fast
   fingertip lift) and grasps a single strand; the grasp is validated by actual finger-contact material indices and a
   load / unload test.
6. **Loop-strand knot stop** (`kbg_run.py --gc`): Panda 2 releases the standing part and grasps the **loop strand just past
   the live tail/loop crossing** (single strand, contact-validated). Its closed fingers sit in the crossing's migration path.
7. **Active positioning** (`kbg_run.py --gpos 45`): Panda 2 moves the held loop strand toward the hole in 5 mm steps,
   pushing the loose crossing toward the grommet, while Panda 1 holds still.
8. **Pull-through and bimanual tightening** (K5 strokes of 25 mm, then K7 steps at 2 / 4 / 6 N commanded limits): Panda 1
   pulls the free end; Panda 2 holds the stop and makes a small counter-move. A checkpoint is saved after every validated stroke.

Knot measures (`kbo_run.knot_metrics`): *knot extent* = largest extent of the string span between the first and last
strand-contact piece (pieces < 2.2 mm from a non-neighbouring piece); *knot-centre distance* = distance from the hole
to the mean of the contact pieces; *hole–core arc* = string length from the hole to the first contact piece.
