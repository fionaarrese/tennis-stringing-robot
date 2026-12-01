"""
slim_gripper.py - the approved slim steel fingertips, built onto the Franka Hand in MuJoCo.

The Menagerie files are NOT changed: the fingertips are swapped only inside the model built here
(MjSpec), so the original Panda gripper stays available (gripper="panda").

Design (approved, see gripper_study/README.md and main_string/README.md):
  slim steel tip   5.0 mm wide (along the string) x 2.0 mm thick x 22 mm long
  grip pad         the bottom 6 mm of the tip, with two crossing grooves 0.8 mm wide, 0.4 mm deep:
                   a horizontal one (string across the finger: pinch from above) and a vertical
                   one (string along the finger). MuJoCo has no V-shaped primitive, so each groove
                   is modeled with square edges of the same width and depth: the string rests on
                   the two groove edges, which gives the same two-line contact as a V-groove.
  transition       tapers from 18 x 9 mm (adapter) to the 5 x 2 mm tip over 20 mm
  adapter          18 x 9 x 18 mm block on the Franka finger carriage (3D-printed part)
  total length     60 mm from the finger carriage (Panda finger: 54 mm)

Finger frame (Menagerie convention): origin on the finger carriage, z along the finger, the
gripping face is the plane y = 0 when the gripper is fully closed, +y away from the other finger.

Grip: the real Franka Hand grasps under FORCE control (move to a width, squeeze with a set force).
The Menagerie actuator is a soft position servo (about 0.1 N squeeze on a 1.25 mm string), so for
the new gripper it is replaced by a stiff position servo whose force is limited to the grip force:
when the fingers are blocked by the string, they squeeze with exactly that force.
"""
import os

import numpy as np
import mujoco

MM = 0.001
# Collision geometry of the face blocks (pad blocks and the face above the pad), 2026-11-03.
#   solid (default): each block reaches from the gripping face back to the rear of the tip (2.0 mm), like the
#                    real one-piece steel tip. The outer shape, grooves, mass, friction and grip force are unchanged.
#   thin:            the original model: blocks only 0.4 mm thick (the groove depth), less than the string radius
#                    (0.625 mm). A string pressed in more than 0.2 mm is pushed out through the BACK of such a
#                    block (MuJoCo resolves a box contact through the nearest face), into the core behind it: the
#                    "grip jam" artefact (fingers past fully closed, 10^4-10^5 N contact forces).
#   vgroove (default, 2026-11-04): solid blocks AND the approved 90-degree V-groove (0.8 mm wide, 0.4 mm deep).
#                    In the square-slot model a string pressed into the 0.8 mm slot was pinched between two
#                    vertical walls that push straight at each other, with nothing pushing it back out (25 kN jam,
#                    test_clamp_m07_solidpad). Here 45-degree boxes inside each slot form the sides of the V
#                    (_v_fill), which always push the string outward. The square blocks stay, so a string resting
#                    on the groove edges touches exactly what it touched before (same rest position, 0.48 mm in
#                    front of the face). Boxes, not meshes: MuJoCo's general convex (mesh) collision gave wrong
#                    contact directions at the groove edge at this 0.01 mm scale (one side pushed straight out,
#                    the other along the slope), which walked the string out of the groove (tried 2026-11-04).
#                    The core box is kept for its mass only (no contacts): blocks, V sides and a small floor
#                    where the grooves cross fill everything behind the face.
#   "vcross" (test, 2026-11-04): as "vgroove", but where the two grooves cross the steel also has the V shape
#                    (in "vgroove" the crossing is still a 0.8 x 0.8 mm square pit with vertical walls and a
#                    floor at the groove depth). See _v_cross.
# Set SLIM_PADS=thin to reproduce results computed before 2026-11-03, SLIM_PADS=solid for 2026-11-03.
PAD_MODEL = os.environ.get("SLIM_PADS", "vgroove")
assert PAD_MODEL in ("thin", "solid", "vgroove", "vcross"), PAD_MODEL
SOLID_PADS = PAD_MODEL != "thin"
V_GROOVE = PAD_MODEL in ("vgroove", "vcross")
V_CROSS = PAD_MODEL == "vcross"
PAD_SUFFIX = {"thin": "", "solid": "_solidpad", "vgroove": "_vgroove", "vcross": "_vcross"}[PAD_MODEL]   # for result file names
TIP_W, TIP_T, TIP_L = 5.0 * MM, 2.0 * MM, 22.0 * MM
FINGER_LEN = 60.0 * MM
PAD_H = 6.0 * MM
GROOVE_W, GROOVE_D = 0.8 * MM, 0.4 * MM
PAD_Z = FINGER_LEN - 3.0 * MM            # center of the grip pad, finger frame (57 mm)
FINGER_BASE_Z = 0.0584                   # finger carriage position along the hand z axis (Menagerie)
PAD_Z_HAND = FINGER_BASE_Z + PAD_Z       # grip-pad center in the hand frame
TIP_Z_HAND = FINGER_BASE_Z + FINGER_LEN

STEEL_FRICTION = 0.25        # steel on polyester string (estimate)
STEEL_RGBA = [0.72, 0.74, 0.78, 1]
PAD_RGBA = [0.60, 0.62, 0.66, 1]
ADAPTER_RGBA = [0.15, 0.15, 0.17, 1]

GRIP_KP = 20000.0            # N/m on the finger tendon (stiff position servo)
# "Grasp" command: aim 5 mm past fully closed, so that when the fingers are stopped by the string the
# servo saturates at its force limit and the fingers squeeze with exactly the grip force (like the
# Franka Hand's grasp(width, force) command). Without a string the joint limit stops them at 0.
GRASP_CMD = -0.005
GRIP_KD = 150.0

# Original Panda finger, for comparison (Menagerie collision shapes)
PANDA_DIMS = {"finger_length_mm": 54.0, "tip_width_mm": 17.0, "finger_body_width_mm": 21.0,
              "closed_across_mm": 20.2, "pad_z_hand": FINGER_BASE_Z + 0.0445}
SLIM_DIMS = {"finger_length_mm": 60.0, "tip_width_mm": 5.0, "tip_thickness_mm": 2.0, "slim_length_mm": 22.0,
             "closed_across_mm": 2 * (2.0 + 0.625), "pad_z_hand": PAD_Z_HAND}


def _box(body, name, x0, x1, y0, y1, z0, z1, rgba, collide=True, friction=STEEL_FRICTION, mass=None):
    kw = dict(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
              pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
              size=[(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2], rgba=rgba, group=2,
              contype=1 if collide else 0, conaffinity=1 if collide else 0,
              friction=[friction, 0.005, 0.0001], condim=4, solref=[0.002, 1.0], solimp=[0.99, 0.999, 0.0001, 0.5, 2])
    if mass is not None:
        kw["mass"] = mass
    body.add_geom(**kw)


def _taper_mesh(spec, name):
    """Convex block from the adapter section (18 x 9 mm) down to the tip section (5 x 2 mm)."""
    z0, z1 = 18 * MM, 38 * MM
    a = [(-9 * MM, 0, z0), (9 * MM, 0, z0), (-9 * MM, 9 * MM, z0), (9 * MM, 9 * MM, z0)]
    b = [(-TIP_W / 2, 0, z1), (TIP_W / 2, 0, z1), (-TIP_W / 2, TIP_T, z1), (TIP_W / 2, TIP_T, z1)]
    spec.add_mesh(name=name, uservert=np.array(a + b).flatten().tolist())


V_EDGE_GAP = 0.05 * MM      # the sloped fill starts this far inside the groove edge, so that a string resting on
                            # the edge touches only the square block's edge, exactly as in the validated grasp
V_FILL_DEPTH = 0.8 * MM     # thickness of the sloped fill (everything behind its face is inside the steel)


def _rbox(body, name, center, axes, half, rgba):
    """Box with its own axes (columns of `axes`), a collision shape only (no mass: the tip's mass is unchanged)."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(axes, float).flatten())
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(center), quat=list(q), size=list(half),
                  rgba=rgba, group=2, contype=1, conaffinity=1, friction=[STEEL_FRICTION, 0.005, 0.0001], condim=4,
                  solref=[0.002, 1.0], solimp=[0.99, 0.999, 0.0001, 0.5, 2], mass=0)


def _v_fill(body, n, g, zc, x_ranges, z_ranges, w, z_pad0, z_end):
    """The 45-degree sides of the V-groove, as tilted boxes inside the square slots.
    In (d, y) coordinates across a groove (d = distance from the groove centre line, y into the finger), a side is
    the line d + y = g from the groove edge (g, 0) to the bottom of the V (0, g). Each fill box has that line as its
    face, from (g - gap, gap) to past the bottom, (-g, 2g), where it is already inside the other side's steel, and
    reaches V_FILL_DEPTH into the steel."""
    s2 = np.sqrt(0.5)
    p0, p1 = np.array([g - V_EDGE_GAP, V_EDGE_GAP]), np.array([-g, 2 * g])
    length = float(np.linalg.norm(p1 - p0))
    mid = (p0 + p1) / 2 + np.array([s2, s2]) * V_FILL_DEPTH / 2          # (d, y) of the box centre
    k = 0
    # horizontal groove (along x, centre z = zc): d = s*(z - zc)
    for s in (-1, 1):
        lat, nrm = np.array([0, s2, -s * s2]), np.array([0, s2, s * s2])  # along the side, into the steel (x, y, z)
        for x0, x1 in x_ranges:
            c = np.array([(x0 + x1) / 2, mid[1], zc + s * mid[0]])
            _rbox(body, f"{n}_vfill_{k}", c, np.column_stack([[1, 0, 0], lat, np.cross([1, 0, 0], lat)]),
                  [(x1 - x0) / 2, length / 2, V_FILL_DEPTH / 2], PAD_RGBA)
            k += 1
    # vertical groove (along z, centre x = 0): d = s*x
    for s in (-1, 1):
        lat = np.array([-s * s2, s2, 0])
        for z0, z1 in z_ranges:
            c = np.array([s * mid[0], mid[1], (z0 + z1) / 2])
            _rbox(body, f"{n}_vfill_{k}", c, np.column_stack([[0, 0, 1], lat, np.cross([0, 0, 1], lat)]),
                  [(z1 - z0) / 2, length / 2, V_FILL_DEPTH / 2], PAD_RGBA)
            k += 1


V_CROSS_SLICES = 8          # slices per triangle of the crossing (0.05 mm wide)


def _v_cross(body, n, g, zc):
    """The crossing of the two V-grooves (SLIM_PADS=vcross). There the steel surface is the deeper of the two Vs:
    depth g - min(|x|, |z - zc|), i.e. eight flat triangles, each lying on the side of one groove and cut off by a
    diagonal |x| = |z - zc|. A box cannot have that diagonal edge, so each triangle is built from V_CROSS_SLICES
    tilted boxes (a staircase along the diagonal): every slice stops at the inner end of its strip, so the boxes
    never stick out of the real steel; what is missing is a 0.05 mm step along each diagonal (a 1.25 mm string
    sinks less than 0.001 mm into it). Faces as in _v_fill: the line d + y = g, continued past the bottom of the V."""
    s2 = np.sqrt(0.5)
    ws = g / V_CROSS_SLICES
    k = 0
    for i in range(V_CROSS_SLICES):
        a, b = i * ws, (i + 1) * ws                      # the strip a < |along| < b
        p0, p1 = np.array([a, g - a]), np.array([-g, 2 * g])
        length = float(np.linalg.norm(p1 - p0))
        mid = (p0 + p1) / 2 + np.array([s2, s2]) * V_FILL_DEPTH / 2
        for sa in (-1, 1):
            for sd in (-1, 1):
                # side of the horizontal groove (d = sd*(z - zc)), strip along x
                lat = np.array([0, s2, -sd * s2])
                c = np.array([sa * (a + b) / 2, mid[1], zc + sd * mid[0]])
                _rbox(body, f"{n}_vcross_{k}", c, np.column_stack([[1, 0, 0], lat, np.cross([1, 0, 0], lat)]),
                      [ws / 2, length / 2, V_FILL_DEPTH / 2], PAD_RGBA)
                k += 1
                # side of the vertical groove (d = sd*x), strip along z
                lat = np.array([-sd * s2, s2, 0])
                c = np.array([sd * mid[0], mid[1], zc + sa * (a + b) / 2])
                _rbox(body, f"{n}_vcross_{k}", c, np.column_stack([[0, 0, 1], lat, np.cross([0, 0, 1], lat)]),
                      [ws / 2, length / 2, V_FILL_DEPTH / 2], PAD_RGBA)
                k += 1


def build_finger(spec, body, prefix):
    """Replace one Menagerie finger (visual + collision) by the slim steel finger."""
    for g in list(body.geoms):
        spec.delete(g)
    n = prefix + ("L" if "left" in body.name else "R")
    # adapter block on the carriage (plastic)
    _box(body, f"{n}_adapter", -9 * MM, 9 * MM, 0, 9 * MM, 0, 18 * MM, ADAPTER_RGBA, mass=0.012)
    # tapered transition (steel)
    mesh = f"{n}_taper"
    _taper_mesh(spec, mesh)
    body.add_geom(name=f"{n}_taper", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, rgba=STEEL_RGBA,
                  group=2, contype=1, conaffinity=1, friction=[STEEL_FRICTION, 0.005, 0.0001], condim=4,
                  solref=[0.002, 1.0], solimp=[0.99, 0.999, 0.0001, 0.5, 2], mass=0.006)
    w, t, g, gd = TIP_W / 2, TIP_T, GROOVE_W / 2, GROOVE_D
    z_tip0, z_pad0, z_end = FINGER_LEN - TIP_L, FINGER_LEN - PAD_H, FINGER_LEN
    # face blocks reach back to y = t when SOLID_PADS (outer shape unchanged; see SOLID_PADS)
    yb = t if SOLID_PADS else gd
    # slim tip: the steel behind the groove depth (with the V-groove: mass only, the pad blocks fill it) ...
    _box(body, f"{n}_tip_core", -w, w, gd, t, z_tip0, z_end, STEEL_RGBA, collide=not V_GROOVE, mass=0.0015)
    # ... the full-width face above the pad ...
    _box(body, f"{n}_tip_face", -w, w, 0, yb, z_tip0, z_pad0, STEEL_RGBA, mass=0.0002)
    # ... and the grip pad: four face blocks around the cross-shaped groove
    zc = PAD_Z
    x_ranges, z_ranges = ((-w, -g), (g, w)), ((z_pad0, zc - g), (zc + g, z_end))
    for i, (x0, x1) in enumerate(x_ranges):
        for j, (q0, q1) in enumerate(z_ranges):
            _box(body, f"{n}_pad_{i}{j}", x0, x1, 0, yb, q0, q1, PAD_RGBA, mass=0.0001)
    if V_GROOVE:
        _v_fill(body, n, g, zc, x_ranges, z_ranges, w, z_pad0, z_end)
        # where the two grooves cross: the floor at the groove depth (as the core gave before)
        _box(body, f"{n}_cross_floor", -g, g, gd, t, zc - g, zc + g, STEEL_RGBA, mass=0)
        if V_CROSS:
            _v_cross(body, n, g, zc)


def install_slim_gripper(spec, prefix="", grip_force=30.0):
    """Swap both fingers of the hand with prefix `prefix` and make the grip force-limited."""
    for side in ("left_finger", "right_finger"):
        build_finger(spec, spec.body(prefix + side), prefix)
    spec.body(prefix + "hand").add_site(name=prefix + "pad", pos=[0, 0, PAD_Z_HAND], size=[0.0008, 0, 0],
                                        rgba=[0, 1, 1, 0.0])
    set_grip_actuator(spec, prefix, grip_force)


def set_grip_actuator(spec, prefix="", grip_force=30.0):
    act = spec.actuator(prefix + "actuator8")
    act.gainprm[:3] = [GRIP_KP, 0, 0]
    act.biasprm[:3] = [0, -GRIP_KP, -GRIP_KD]
    act.ctrlrange = [GRASP_CMD, 0.04]   # ctrl = opening of EACH finger, in meters
    # The tendon is (q1 + q2) / 2, so a tendon force F pushes each finger with F / 2:
    # limit the tendon force to 2 x grip force -> each finger squeezes with `grip_force`.
    act.forcerange = [-2 * grip_force, 2 * grip_force]


def add_panda_pad_site(spec, prefix=""):
    """Same 'pad' site on the ORIGINAL Panda fingers (for comparisons)."""
    spec.body(prefix + "hand").add_site(name=prefix + "pad", pos=[0, 0, PANDA_DIMS["pad_z_hand"]],
                                        size=[0.0008, 0, 0], rgba=[0, 1, 1, 0.0])
