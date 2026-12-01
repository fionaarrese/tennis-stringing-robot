"""
tf7000.py - a simplified but mechanically meaningful Tecnifibre TF7000 stringing machine for MuJoCo.

Nothing existing is changed; this only ADDS bodies to an MjSpec.

Sources
  * Overall size (CONFIRMED by the TF7000 user's manual, as quoted by the user; the same
    105 x 53 x 35 cm is listed for the sister model TF 6000 on tennisnuts.com):
    length 1050 mm, width 530 mm, height without stand 350 mm, stand 730-850 mm, total 1080-1200 mm.
  * Layout (from the Tecnifibre TF family descriptions): 6-point mounting, two clamps on bases that
    move on the turntable and swivel 360 deg, manual turntable lock, electronic linear tension head
    at the end of the machine.
  * Everything else is an ESTIMATE, listed in DIMENSIONS below with status "estimate".

Frames
  * Machine frame = world frame shifted up by the stand height: origin on the bottom of the machine,
    on the turntable axis. +y points along the machine toward the tension head.
  * Cradle frame: rotates with the turntable hinge. Its x/y axes are the racket's own axes
    (+x toward the tip of the head); the hinge angle IS the racket's yaw in the world, the same
    "turntable angle" used by the earlier simulations (90 deg = mains run along world y).

Parts and what they can do
  tf7000            stationary: stand, red chassis, pedestal, tension-head housing   (no joint)
  tf7000_cradle     black rotating cradle: hub, bar, 6 mounting supports, racket     (hinge, 360 deg)
  tf7000_clampA/B   clamp bases on the cradle: rail slide (x), cross slide (y), swivel (360 deg),
                    two jaws (open / close with a force limit). Each base can be locked.
  tf7000_puller     tension-head carriage: slide along +y (the pull direction), with a string gripper
                    of two jaws. A position actuator only; NO tension control yet.
"""
import math

import mujoco
import numpy as np

# ------------------------------------------------------------------------------------------------
# Dimensions (meters). status: "manual" = TF7000 manual (as quoted by the user), "estimate" = mine.
# ------------------------------------------------------------------------------------------------
DIMENSIONS = []


def dim(name, value, status, note=""):
    DIMENSIONS.append({"name": name, "value_mm": None if value is None else round(value * 1000, 1),
                       "status": status, "note": note})
    return value


LENGTH = dim("machine length", 1.050, "manual")
WIDTH = dim("machine width", 0.530, "manual")
HEIGHT = dim("machine height without stand", 0.350, "manual")
STAND_MIN = dim("stand height, minimum", 0.730, "manual", "stand is a build setting, not a joint")
STAND_MAX = dim("stand height, maximum", 0.850, "manual")
dim("total height", None, "manual", "1080-1200 mm = stand + 350 mm; the model gives exactly that")

Y_BACK = dim("chassis end behind the turntable axis", -0.400, "estimate", "so that length = 1050 mm")
Y_FRONT = Y_BACK + LENGTH                                               # +0.650 (tension-head end)
CHASSIS_W = dim("chassis beam width", 0.180, "estimate")
CHASSIS_H = dim("chassis beam height", 0.060, "estimate")
FOOT_Y = dim("cross foot (530 mm wide) position, behind the axis", -0.340, "estimate",
             "the 530 mm width is placed at the back end, away from the robot")
FOOT_D = dim("cross foot depth", 0.120, "estimate")
FOOT_H = dim("cross foot height", 0.030, "estimate")
PEDESTAL_R = dim("pedestal column radius", 0.055, "estimate")
HUB_Z = dim("turntable hub bottom above machine bottom", 0.170, "estimate")
HUB_R = dim("turntable hub radius", 0.100, "estimate")
HUB_H = dim("turntable hub height", 0.015, "estimate")
BAR_X = dim("cradle bar, throat end (racket x)", -0.330, "estimate", "inside the 400 mm to the housing")
BAR_X1 = dim("cradle bar, head end (racket x)", 0.215, "estimate")
BAR_HW = dim("cradle bar half width", 0.035, "estimate")
BAR_H = dim("cradle bar height", 0.025, "estimate")
STRING_PLANE = dim("string plane above machine bottom", 0.315, "estimate",
                   "racket bottom 304.7 mm; tension head top = 350 mm (the highest point)")
PAD_TOP = dim("support pads: top below the string plane", -0.0045, "estimate",
              "kept 2.5 mm below the bottom of every hole so outside string loops pass above")
PAD_BOT = dim("support pads: bottom below the string plane", -0.0153, "estimate")
PAD_W = dim("support pad width", 0.008, "estimate")
SUPPORT_GAP = dim("support post distance from the frame", 0.008, "estimate")
HOUSING_Y0 = dim("tension housing start (from axis)", 0.360, "estimate")
HOUSING_TOP = dim("tension housing top (low part)", 0.240, "estimate",
                  "below the handle (297.5 mm) so the handle can swing over it")
HOUSING_HW = dim("tension housing half width", 0.100, "estimate")
HEAD_Y0 = dim("tension head block start (from axis)", 0.560, "estimate")
GRIPPER_Y = dim("tension gripper jaws, front, from axis", 0.535, "estimate",
                "handle end sweeps a 509 mm radius -> 26 mm clearance")
PULL_STROKE = dim("tension puller stroke", 0.080, "estimate", "real stroke not published")
RAIL_RANGE = (dim("clamp rail travel, min (racket x)", -0.215, "estimate", "stops before the throat supports"),
              dim("clamp rail travel, max (racket x)", 0.160, "estimate", "stops before the head support"))
CROSS_RANGE = dim("clamp cross travel (+-, racket y)", 0.170, "estimate")
JAW = (0.002, 0.003, 0.006)        # jaw half sizes: 4 mm thick, 6 mm along the string, 12 mm tall (estimate)
dim("clamp jaw (thick x along string x tall)", None, "estimate", "4 x 6 x 12 mm")
JAW_OPEN_GAP = 0.0015              # each jaw 1.5 mm from the string when open (like the gripper)
CLAMP_FORCE = 30.0                 # N per jaw when closed, like the robot gripper (estimate)
dim("clamp / gripper jaw squeeze", None, "estimate", "30 N per jaw (a force, not a length), like the robot gripper")
TOWER_R = dim("clamp tower radius", 0.005, "estimate")

TT_KP, TT_KV, TT_DAMPING = 2000.0, 80.0, 2.0   # turntable servo (N m/rad, N m s/rad) and bearing damping
STRING_R = 0.000625
RED = [0.78, 0.06, 0.08, 1]
BLACK = [0.07, 0.07, 0.08, 1]
DARK = [0.18, 0.18, 0.2, 1]
PU = [0.25, 0.25, 0.28, 1]           # polyurethane pads
STEEL = [0.75, 0.75, 0.8, 1]
BITS = 3                             # collides with the robot (1), the string (1) and the racket (3)

ZR_CRADLE = STRING_PLANE - HUB_Z     # string plane in the cradle frame (0.145)
BAR_TOP = HUB_H + BAR_H              # top of the cradle bar in the cradle frame (0.040)


def yaw_q(a):
    return [math.cos(a / 2), 0, 0, math.sin(a / 2)]


def _box(body, name, center, half, rgba, yaw=0.0, collide=True, mass=None):
    kw = dict(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(map(float, center)), size=list(map(float, half)),
              quat=yaw_q(yaw), rgba=rgba)
    kw.update(contype=BITS, conaffinity=BITS) if collide else kw.update(contype=0, conaffinity=0)
    if mass is not None:
        kw["mass"] = mass
    return body.add_geom(**kw)


def _cyl(body, name, center, r, half_h, rgba, collide=True, mass=None):
    kw = dict(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=list(map(float, center)), size=[r, half_h, 0], rgba=rgba)
    kw.update(contype=BITS, conaffinity=BITS) if collide else kw.update(contype=0, conaffinity=0)
    if mass is not None:
        kw["mass"] = mass
    return body.add_geom(**kw)


# ------------------------------------------------------------------------------------------------
# Mounting supports (6 points), computed from the racket outline so they sit BETWEEN the holes
# ------------------------------------------------------------------------------------------------
def support_points():
    """(name, contact point on the outer frame face (racket x, y), outward normal)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "racket"))
    import generate_racket as g
    ring = np.asarray(g.v3.RING_OUTER)
    outer = np.asarray(g.FOOTPRINT_LOOPS[0])

    def on(loop, select):
        p = loop[select(loop)]
        return p

    def nearest(loop, target):
        k = int(np.argmin(np.linalg.norm(loop - target, axis=1)))
        a, b = loop[(k - 3) % len(loop)], loop[(k + 3) % len(loop)]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([t[1], -t[0]])
        if n @ (loop[k] - loop.mean(0)) < 0:
            n = -n
        return loop[k], n

    pts = []
    # head: two pads at 12 o'clock, in the gaps M07/M08-head and M09/M10-head (y = +-10.75 mm)
    for s, nm in ((-1, "head_R"), (1, "head_L")):
        p, n = nearest(ring, np.array([0.18, s * 0.01075]))
        pts.append((nm, p, n))
    # sides: 3 and 9 o'clock, in the gap between C10 and C11 (x = +2.9 mm)
    for s, nm in ((-1, "side_R"), (1, "side_L")):
        p, n = nearest(ring, np.array([0.0029, s * 0.14]))
        pts.append((nm, p, n))
    # throat: outer faces of the two throat arms, 250 mm behind the head center (no holes there)
    for s, nm in ((-1, "throat_R"), (1, "throat_L")):
        p, n = nearest(outer, np.array([-0.25, s * 0.03]))
        pts.append((nm, p, n))
    return pts


def add_supports(cradle, z_plane):
    """Each support: polyurethane pad pressing on the outer face of the frame (below hole level),
    a lip under the frame, a black post outside the frame and an arm down to the cradle bar."""
    out = []
    for name, p, n in support_points():
        t = np.array([-n[1], n[0]])
        yaw = math.atan2(n[1], n[0])
        zt, zb = z_plane + PAD_TOP, z_plane + PAD_BOT
        g = SUPPORT_GAP
        _box(cradle, f"tf7000_pad_{name}", [*(p + n * (0.0001 + g / 2)), (zt + zb) / 2], [g / 2, PAD_W / 2, (zt - zb) / 2], PU, yaw)
        _box(cradle, f"tf7000_lip_{name}", [*(p - n * 0.0024), (zb + z_plane - 0.0104) / 2],
             [0.0025, PAD_W / 2, (z_plane - 0.0104 - zb) / 2], PU, yaw)
        post = p + n * (g + 0.005)
        _box(cradle, f"tf7000_post_{name}", [*post, (BAR_TOP + zt) / 2], [0.005, 0.006, (zt - BAR_TOP) / 2], BLACK, yaw)
        # arm from the cradle bar to the foot of the post (along the racket's y, or x for the head)
        foot = np.array([min(max(post[0], BAR_X), BAR_X1), 0.0]) if abs(n[1]) > abs(n[0]) else np.array([post[0], post[1]])
        a, b = foot, post
        L = np.linalg.norm(b - a)
        if L > 1e-4:
            ay = math.atan2(*(b - a)[::-1])
            _box(cradle, f"tf7000_arm_{name}", [*((a + b) / 2), HUB_H + BAR_H / 2], [L / 2 + 0.005, 0.008, BAR_H / 2], BLACK, ay)
        out.append({"name": name, "contact_point_racket_mm": (p * 1000).round(1).tolist(),
                    "outward_normal": n.round(3).tolist()})
    return out


# ------------------------------------------------------------------------------------------------
# Clamps
# ------------------------------------------------------------------------------------------------
def _clamp_spot(hole, from_wall):
    """Jaw center on the string line of `hole`, `from_wall` inside the hole's inner end (racket x, y)."""
    import json
    from pathlib import Path
    h = {h["name"]: h for h in json.loads((Path(__file__).resolve().parent.parent / "racket" / "hole_data.json")
                                          .read_text())["holes"]}[hole]["local"]
    p = np.array(h["exit"][:2]) + np.array(h["direction"][:2]) * from_wall
    return float(p[0]), float(p[1])


CLAMP_FROM_WALL = dim("clamp jaw center from the inner end of the hole", 0.0070, "estimate",
                      "tower (r 5 mm) then stays 2 mm clear of the frame")
# Clamps live INSIDE the string bed, like on the real machine (the frame is in the way of anything
# outside). Their default spots are the ones milestone 2 needs: A holds M07 at the throat, B holds
# M08 at the head. The string passes between the open jaws; neighbouring strings stay clear.
CLAMP_PARK = {"A": (*_clamp_spot("M07-throat", CLAMP_FROM_WALL), 0.0),
              "B": (*_clamp_spot("M08-head", CLAMP_FROM_WALL), 0.0)}


def _jaws(spec, body, prefix, z_center, string_along_x):
    """Two jaws that close sideways on a string running along the body's x (or y) axis."""
    off = STRING_R + JAW_OPEN_GAP + JAW[0]
    across = np.array([0, 1.0, 0]) if string_along_x else np.array([1.0, 0, 0])
    size = [JAW[1], JAW[0], JAW[2]] if string_along_x else list(JAW)
    for k, sgn in enumerate((-1, 1)):
        jaw = body.add_body(name=f"{prefix}_jaw{k}", pos=(across * sgn * off + [0, 0, z_center]).tolist())
        jaw.add_joint(name=f"{prefix}_jaw{k}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(-sgn * across).tolist(),
                      range=[-0.002, 0.004], damping=150, armature=0.01)
        jaw.add_geom(name=f"{prefix}_jaw{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, mass=0.02, rgba=STEEL,
                     contype=BITS, conaffinity=BITS, condim=4, friction=[0.25, 0.005, 0.0001])
        spec.add_actuator(name=f"{prefix}_jaw{k}", target=f"{prefix}_jaw{k}", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[20000] + [0] * 9,
                          biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -20000, 0] + [0] * 7,
                          forcelimited=True, forcerange=[-CLAMP_FORCE, CLAMP_FORCE], ctrlrange=[-0.002, 0.004])


def _servo(spec, name, joint, kp, kv, ctrlrange=None):
    kw = dict(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
              gainprm=[kp] + [0] * 9, biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -kp, -kv] + [0] * 7)
    if ctrlrange is not None:
        kw.update(ctrllimited=True, ctrlrange=ctrlrange)
    else:
        kw.update(ctrllimited=False)
    spec.add_actuator(**kw)


def _lock(spec, joint):
    """Joint equality 'q = value' (the lock). Active from the start; set_lock() changes it."""
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name=f"lock_{joint}", name1=joint,
                      objtype=mujoco.mjtObj.mjOBJ_JOINT, data=[0.0] * 11, solref=[0.005, 1.0])


def add_clamp(spec, cradle, key, z_plane):
    x0, y0, a0 = CLAMP_PARK[key]
    p = f"tf7000_clamp{key}"
    base = cradle.add_body(name=p, pos=[x0, 0, BAR_TOP])
    base.add_joint(name=f"{p}_rail", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], ref=x0,
                   range=list(RAIL_RANGE), damping=80, armature=0.05)
    _box(base, f"{p}_base", [0, 0, 0.010], [0.022, 0.045, 0.010], BLACK, mass=0.4)
    _box(base, f"{p}_lever", [0.0, -0.045, 0.026], [0.006, 0.012, 0.008], RED, collide=False)
    cross = base.add_body(name=f"{p}_cross", pos=[0, y0, 0.020])
    cross.add_joint(name=f"{p}_cross", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], ref=y0,
                    range=[-CROSS_RANGE, CROSS_RANGE], damping=60, armature=0.05)
    _box(cross, f"{p}_carriage", [0, 0, 0.006], [0.014, 0.014, 0.006], DARK, mass=0.2)
    sw = cross.add_body(name=f"{p}_swivel", pos=[0, 0, 0.012], quat=yaw_q(a0))
    sw.add_joint(name=f"{p}_swivel", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], ref=a0, damping=0.5, armature=0.002)
    # swivel 0 deg = jaws set for a MAIN (string along the racket x axis); 90 deg = for a cross
    top = z_plane - BAR_TOP - 0.032 - JAW[2] - 0.003   # tower top, just below the jaws (swivel frame)
    _cyl(sw, f"{p}_tower", [0, 0, top / 2], TOWER_R, top / 2, DARK, mass=0.1)
    _box(sw, f"{p}_head", [0, 0, top + 0.0015], [JAW[1] + 0.001, 0.0062, 0.0015], DARK, mass=0.02)
    _jaws(spec, sw, p, top + 0.003 + JAW[2], string_along_x=True)
    for j, kp, kv in ((f"{p}_rail", 3000, 0), (f"{p}_cross", 3000, 0), (f"{p}_swivel", 20, 0)):
        _servo(spec, j, j, kp, kv)
        _lock(spec, j)
    return base


# ------------------------------------------------------------------------------------------------
# The machine
# ------------------------------------------------------------------------------------------------
def add_tf7000(spec, stand=STAND_MIN, racket_adder=None, angle_deg=90.0):
    """Adds the TF7000 (and its stand) with the turntable axis at world (0, 0).
    racket_adder(body, z_plane) puts the racket into the rotating cradle.
    Returns a dict with the key heights."""
    assert STAND_MIN - 1e-9 <= stand <= STAND_MAX + 1e-9
    wb = spec.worldbody
    # stand (red column on a black floor plate; under the machine's center of mass)
    st = wb.add_body(name="tf7000_stand")
    _box(st, "tf7000_stand_foot", [0, 0.10, 0.012], [0.09, 0.32, 0.012], BLACK)
    _cyl(st, "tf7000_stand_column", [0, 0.10, stand / 2], 0.045, stand / 2 - 0.012, RED)
    _box(st, "tf7000_stand_top", [0, 0.10, stand - 0.006], [0.08, 0.12, 0.006], BLACK)
    m = wb.add_body(name="tf7000", pos=[0, 0, stand])
    _box(m, "tf7000_chassis", [0, (Y_BACK + Y_FRONT) / 2, CHASSIS_H / 2], [CHASSIS_W / 2, LENGTH / 2, CHASSIS_H / 2], RED)
    _box(m, "tf7000_foot", [0, FOOT_Y, FOOT_H / 2], [WIDTH / 2, FOOT_D / 2, FOOT_H / 2], RED)
    _cyl(m, "tf7000_pedestal", [0, 0, (CHASSIS_H + HUB_Z) / 2], PEDESTAL_R, (HUB_Z - CHASSIS_H) / 2, RED)
    _cyl(m, "tf7000_brake_ring", [0, 0, HUB_Z - 0.006], PEDESTAL_R + 0.012, 0.006, DARK)
    _box(m, "tf7000_brake_lever", [PEDESTAL_R + 0.03, 0, HUB_Z - 0.010], [0.03, 0.006, 0.004], RED, collide=False)
    # tension housing: a low part the handle can swing over, then the tall tension head
    _box(m, "tf7000_housing", [0, (HOUSING_Y0 + Y_FRONT) / 2, (CHASSIS_H + HOUSING_TOP) / 2],
         [HOUSING_HW, (Y_FRONT - HOUSING_Y0) / 2, (HOUSING_TOP - CHASSIS_H) / 2], RED)
    _box(m, "tf7000_head_block", [0, (HEAD_Y0 + Y_FRONT) / 2, (HOUSING_TOP + STRING_PLANE - 0.022) / 2],
         [0.060, (Y_FRONT - HEAD_Y0) / 2, (STRING_PLANE - 0.022 - HOUSING_TOP) / 2], BLACK)
    for s in (-1, 1):
        z0, z1 = STRING_PLANE - 0.022, HEIGHT - 0.015
        _box(m, f"tf7000_head_wall{'LR'[s > 0]}", [s * 0.045, (HEAD_Y0 + Y_FRONT) / 2, (z0 + z1) / 2],
             [0.012, (Y_FRONT - HEAD_Y0) / 2, (z1 - z0) / 2], BLACK)
    _box(m, "tf7000_panel", [0, Y_FRONT - 0.03, HEIGHT - 0.0075], [0.075, 0.03, 0.0075], DARK)

    # tension puller: carriage on a slide along +y (the pull direction), string gripper at the front
    pull = m.add_body(name="tf7000_puller", pos=[0, GRIPPER_Y + JAW[1], STRING_PLANE])
    pull.add_joint(name="tf7000_puller", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], range=[0, PULL_STROKE],
                   damping=200, armature=0.1)
    _box(pull, "tf7000_puller_body", [0, 0.020 + JAW[1], -0.012], [0.030, 0.020, 0.008], DARK, mass=0.6)
    _box(pull, "tf7000_puller_jawbase", [0, JAW[1], -JAW[2] - 0.0015], [0.0062, JAW[1] + 0.001, 0.0015], DARK, mass=0.05)
    _jaws(spec, pull, "tf7000_puller", 0.0, string_along_x=False)
    _servo(spec, "tf7000_puller", "tf7000_puller", 5000, 0, ctrlrange=[0, PULL_STROKE])
    spec.add_exclude(bodyname1="tf7000", bodyname2="tf7000_puller")
    for k in (0, 1):
        spec.add_exclude(bodyname1="tf7000", bodyname2=f"tf7000_puller_jaw{k}")

    # rotating cradle
    cr = m.add_body(name="tf7000_cradle", pos=[0, 0, HUB_Z], quat=yaw_q(math.radians(angle_deg)))
    cr.add_joint(name="tf7000_turntable", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], ref=math.radians(angle_deg),
                 damping=TT_DAMPING, armature=0.05)
    _cyl(cr, "tf7000_hub", [0, 0, HUB_H / 2], HUB_R, HUB_H / 2, BLACK, mass=1.5)
    _box(cr, "tf7000_bar", [(BAR_X + BAR_X1) / 2, 0, HUB_H + BAR_H / 2], [(BAR_X1 - BAR_X) / 2, BAR_HW, BAR_H / 2], BLACK, mass=2.5)
    _box(cr, "tf7000_bar_rail", [(RAIL_RANGE[0] + RAIL_RANGE[1]) / 2, 0, BAR_TOP - 0.001],
         [(RAIL_RANGE[1] - RAIL_RANGE[0]) / 2 + 0.022, 0.012, 0.0012], STEEL, collide=False)
    _servo(spec, "tf7000_turntable", "tf7000_turntable", TT_KP, TT_KV)
    _lock(spec, "tf7000_turntable")
    supports = add_supports(cr, ZR_CRADLE)
    if racket_adder is not None:
        racket_adder(cr, ZR_CRADLE)
    for key in ("A", "B"):
        add_clamp(spec, cr, key, ZR_CRADLE)
        spec.add_exclude(bodyname1="tf7000_cradle", bodyname2=f"tf7000_clamp{key}_cross")
        spec.add_exclude(bodyname1="tf7000_cradle", bodyname2=f"tf7000_clamp{key}_swivel")
    return {"stand": stand, "string_plane_z": stand + STRING_PLANE, "supports": supports,
            "top_z": stand + HEIGHT}


# ------------------------------------------------------------------------------------------------
# Runtime helpers (compiled model)
# ------------------------------------------------------------------------------------------------
class TF7000:
    """Handles to the machine in a compiled model: rotate, lock, move clamps, open/close jaws."""
    CLAMP_JOINTS = ("rail", "cross", "swivel")

    def __init__(self, model):
        self.m = model
        self.tt = model.joint("tf7000_turntable")
        self.tt_q = model.jnt_qposadr[self.tt.id]
        self.tt_act = model.actuator("tf7000_turntable").id

    # --- turntable ---------------------------------------------------------------------------
    def angle(self, d):
        return math.degrees(d.qpos[self.tt_q])

    def _eq(self, joint):
        return self.m.equality(f"lock_{joint}").id

    def set_lock(self, d, joint, locked, value=None):
        """Lock joint at `value` (its qpos units; default = where it is now) or unlock it."""
        e = self._eq(joint)
        j = self.m.joint(joint)
        if locked:
            q = d.qpos[self.m.jnt_qposadr[j.id]] if value is None else value
            self.m.eq_data[e, 0] = q - self.m.qpos0[self.m.jnt_qposadr[j.id]]   # MuJoCo: q - q0 = polycoef[0]
        d.eq_active[e] = 1 if locked else 0

    def lock_turntable(self, d, deg=None):
        self.set_lock(d, "tf7000_turntable", True, None if deg is None else math.radians(deg))
        d.ctrl[self.tt_act] = d.qpos[self.tt_q] if deg is None else math.radians(deg)

    def unlock_turntable(self, d):
        d.ctrl[self.tt_act] = d.qpos[self.tt_q]
        self.set_lock(d, "tf7000_turntable", False)

    def command_turntable(self, d, deg, deg_per_s=0.0):
        """Position command with velocity feed-forward: the servo's damping makes it trail a moving
        target by (kv + bearing damping) * speed / kp, so the command is shifted ahead by that much."""
        d.ctrl[self.tt_act] = math.radians(deg) + (TT_KV + TT_DAMPING) / TT_KP * math.radians(deg_per_s)

    # --- clamps -------------------------------------------------------------------------------
    def clamp_joint(self, key, j):
        return f"tf7000_clamp{key}_{j}"

    def place_clamp(self, d, key, x, y, swivel_deg=0.0):
        """Command a clamp base to (x, y) in racket coordinates and its head to an angle, then
        lock it there (the lock holds it; the servo is set to the same target)."""
        for j, v in zip(self.CLAMP_JOINTS, (x, y, math.radians(swivel_deg))):
            name = self.clamp_joint(key, j)
            d.ctrl[self.m.actuator(name).id] = v
            self.set_lock(d, name, True, v)

    def unlock_clamp(self, d, key):
        for j in self.CLAMP_JOINTS:
            self.set_lock(d, self.clamp_joint(key, j), False)

    def jaws(self, d, prefix, close):
        for k in (0, 1):
            d.ctrl[self.m.actuator(f"{prefix}_jaw{k}").id] = 0.003 if close else 0.0

    def init(self, d, angle_deg=90.0, parked=True):
        """Default state: turntable locked at angle_deg, clamps parked and locked, jaws open."""
        d.qpos[self.tt_q] = math.radians(angle_deg)
        self.lock_turntable(d, angle_deg)
        for key, (x, y, a) in CLAMP_PARK.items():
            for j, v in zip(self.CLAMP_JOINTS, (x, y, a)):
                d.qpos[self.m.jnt_qposadr[self.m.joint(self.clamp_joint(key, j)).id]] = v
            self.place_clamp(d, key, x, y, math.degrees(a))
            self.jaws(d, f"tf7000_clamp{key}", False)
        self.jaws(d, "tf7000_puller", False)
        d.ctrl[self.m.actuator("tf7000_puller").id] = 0.0
