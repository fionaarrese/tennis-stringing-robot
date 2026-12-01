"""
scene_main.py - the scene for the main-string milestone (nothing existing is changed).

Starts from the turntable scene (turntable/turntable_setup.py): racket v3 lying flat 0.55 m above
the robot's floor, robot base at (+0.30, -0.10) m. The turntable is turned to TURNTABLE_DEG = 90 deg
so that the central mains run ACROSS in front of the robot (world y direction): the whole main line,
both of its holes and the string supply are then within comfortable reach.

Adds:
  * the gripper: "slim" (approved steel fingertips, slim_gripper.py) or "panda" (original fingers)
  * optional installed strings (fixed 1.25 mm capsules) for the clearance tests
  * the STRING: a free 1.25 mm string, 0.56 m long, made of 10 mm rigid pieces joined by
    ball joints with a bending spring. It is a separate object: the robot can only move it by
    touching it (friction grip); nothing attaches it to the hand.
  * the FEEDER: a straight guide tube (four thin bars, 0.5 mm clearance around the string) that
    holds the rest of the string, like a string reel with a guide. The string slides freely in it.
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "turntable"))
sys.path.insert(0, str(PROJECT / "reachability"))
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

from turntable_setup import RACKET_HEIGHT, ROBOT_BASE, build_turntable_spec, rotz, turntable_quat  # noqa: E402
from slim_gripper import add_panda_pad_site, install_slim_gripper  # noqa: E402

PANDA_DIR = PROJECT / "mujoco_menagerie" / "franka_emika_panda"
TURNTABLE_DEG = 90.0

# ---- string model (simplified, values are estimates for a 1.25 mm polyester string) ---------------
STRING_R = 0.000625
STRING_DENSITY = 1380.0             # kg/m^3 (polyester) -> about 1.7 g per meter
STRING_E = 4.0e9                    # Pa, bending modulus (estimate, 3-6 GPa for polyester strings)
SEG = 0.010                         # 10 mm rigid pieces
N_SEG = 56                          # 0.56 m of string
STRING_FRICTION = 0.25
# MuJoCo needs a little rotational inertia ("armature") on each joint of such a light, stiff
# chain to stay numerically stable; this slows down fast swinging but not slow, quasi-static motion.
STRING_ARMATURE = 2e-7
STRING_DAMPING = 2e-4
# MuJoCo's soft contacts push back in proportion to the mass of the body being pushed. A real
# 10 mm piece of string weighs 17 mg, far too little to resist a 30 N finger squeeze without the
# fingers sinking into it. So every piece gets MASS_SCALE times the real mass, and gravity
# compensation removes the extra weight again (gravcomp = 1 - 1/MASS_SCALE): the string still
# SAGS exactly like a real one; it only reacts more slowly to fast swinging (motions here are slow).
MASS_SCALE = 100.0
STRING_SOLREF = [0.002, 1.0]                 # stiff contact (time constant = 2 time steps)
STRING_SOLIMP = [0.99, 0.999, 0.0001, 0.5, 2]
RACKET_FRICTION = 0.30              # string sliding in the frame holes / grommets (estimate)
TUBE_FRICTION = 0.05                # PTFE-lined guide tube (estimate)

# ---- feeder -------------------------------------------------------------------------------------
TUBE_GAP = 0.060                    # tube end is 60 mm outside the first hole
TUBE_LEN = 0.56
TUBE_BAR_R = 0.0010
TIP_START_OUT = 0.020               # string tip starts 20 mm outside the first hole


def load_holes():
    return {h["name"]: h for h in json.loads((PROJECT / "racket" / "hole_data.json").read_text())["holes"]}


HOLES = load_holes()


def to_world(p_local, angle=TURNTABLE_DEG):
    return rotz(angle) @ np.asarray(p_local, float) + np.array([0, 0, RACKET_HEIGHT])


def dir_world(d_local, angle=TURNTABLE_DEG):
    return rotz(angle) @ np.asarray(d_local, float)


def hole_world(name, angle=TURNTABLE_DEG):
    h = HOLES[name]["local"]
    return {"entry": to_world(h["entry"], angle), "exit": to_world(h["exit"], angle),
            "dir": dir_world(h["direction"], angle), "length": HOLES[name]["length"]}


def main_line(n):
    """Main Mnn in racket coordinates: (head exit, throat exit)."""
    return (np.array(HOLES[f"M{n:02d}-head"]["local"]["exit"]), np.array(HOLES[f"M{n:02d}-throat"]["local"]["exit"]))


def _quat_z_to(d):
    """Quaternion that turns the z axis onto direction d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    z = np.array([0, 0, 1.0])
    axis = np.cross(z, d)
    s = np.linalg.norm(axis)
    if s < 1e-12:
        return [1, 0, 0, 0] if d[2] > 0 else [0, 1, 0, 0]
    ang = math.atan2(s, z @ d)
    axis /= s
    return [math.cos(ang / 2), *(axis * math.sin(ang / 2))]


def add_installed_strings(spec, mains=(), crosses=()):
    """Fixed 1.25 mm capsules on the racket (straight mains; crosses woven +-1.25 mm)."""
    racket = spec.body("racket")
    for n in mains:
        a, b = main_line(n)
        racket.add_geom(name=f"main_M{n:02d}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b],
                        size=[STRING_R, 0, 0], rgba=[0.95, 0.92, 0.75, 1], contype=3, conaffinity=3)
    if crosses:
        ys = sorted((main_line(n)[0][1], n) for n in range(1, 17))
        for k in crosses:
            lo = np.array(HOLES[f"C{k:02d}-y"]["local"]["exit"])
            hi = np.array(HOLES[f"C{k:02d}+y"]["local"]["exit"])
            pts = [lo]
            for j, (_, n) in enumerate(ys, start=1):
                a, b = main_line(n)
                y = a[1] + (lo[0] - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
                pts.append(np.array([lo[0], y, 0.00125 if (k + j) % 2 == 0 else -0.00125]))
            pts.append(hi)
            for i in range(len(pts) - 1):
                racket.add_geom(name=f"cross_C{k:02d}_{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                                fromto=[*pts[i], *pts[i + 1]], size=[STRING_R, 0, 0],
                                rgba=[0.95, 0.80, 0.45, 1], contype=3, conaffinity=3)


def first_hole_frame(main=8, angle=TURNTABLE_DEG):
    """Outward axis of the first hole (head side of the main) and its entry point (world)."""
    h = hole_world(f"M{main:02d}-head", angle)
    return h["entry"], -h["dir"]


def add_feeder_and_string(spec, main=8, angle=TURNTABLE_DEG, with_string=True):
    entry, out = first_hole_frame(main, angle)
    e1 = np.array([0, 0, 1.0])
    e2 = np.cross(out, e1)
    start = entry + out * TUBE_GAP
    end = start + out * TUBE_LEN
    c = STRING_R + 0.0005 + TUBE_BAR_R
    # A separate fixed body: geoms on the world body itself would never touch the string's root
    # body (MuJoCo skips contacts between a body and its parent, and the string's parent is the world).
    feeder = spec.worldbody.add_body(name="feeder")
    # Square channel of four box walls (0.5 mm clearance around the string). Thin capsule bars were
    # tried first, but MuJoCo 3.15 missed the contact between the string and two parallel capsule
    # bars beside it, so the string fell through; box walls are detected reliably.
    h, t = c - TUBE_BAR_R, 0.001
    yaw = math.atan2(out[1], out[0]) - math.pi / 2          # body y axis along the tube
    channel = feeder.add_body(name="feeder_channel", pos=((start + end) / 2).tolist(),
                              quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    for i, (pos, size) in enumerate((([0, 0, -h - t / 2], [h + t, TUBE_LEN / 2, t / 2]),
                                     ([0, 0, h + t / 2], [h + t, TUBE_LEN / 2, t / 2]),
                                     ([-h - t / 2, 0, 0], [t / 2, TUBE_LEN / 2, h]),
                                     ([h + t / 2, 0, 0], [t / 2, TUBE_LEN / 2, h]))):
        channel.add_geom(name=f"feeder_wall_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                         rgba=[0.55, 0.75, 0.95, 0.35], contype=3, conaffinity=3, priority=1,
                         friction=[TUBE_FRICTION, 0.005, 0.0001])
    mid = (start + end) / 2
    spec.worldbody.add_geom(name="feeder_tube_visual", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=mid,
                            quat=_quat_z_to(out), size=[0.0045, TUBE_LEN / 2, 0], rgba=[0.55, 0.75, 0.95, 0.25],
                            contype=0, conaffinity=0, group=1)
    spec.worldbody.add_geom(name="feeder_stand", type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[*(end - out * 0.03)[:2], (end[2] - 0.006) / 2], size=[0.012, 0.012, (end[2] - 0.006) / 2],
                            rgba=[0.4, 0.4, 0.45, 1], contype=0, conaffinity=0)
    if not with_string:
        return
    # The string: tail inside the tube, tip TIP_START_OUT outside the first hole, pointing into it.
    d_in = -out
    tip = entry + out * TIP_START_OUT
    tail = tip + out * (N_SEG * SEG)
    k_bend = STRING_E * (math.pi * STRING_R ** 4 / 4) / SEG       # E*I / segment length
    # Each body origin is at the CENTER of its 10 mm piece (MuJoCo's bounding boxes for contact
    # search assume the geom sits at the body origin); the ball joint is at the piece's start.
    parent = spec.worldbody.add_body(name="string_0", pos=(tail + d_in * SEG / 2).tolist(), quat=_quat_z_to(d_in),
                                     gravcomp=1.0 - 1.0 / MASS_SCALE)
    parent.add_freejoint(name="string_free")
    for i in range(N_SEG):
        body = parent if i == 0 else parent.add_body(name=f"string_{i}", pos=[0, 0, SEG],
                                                     gravcomp=1.0 - 1.0 / MASS_SCALE)
        if i > 0:
            body.add_joint(name=f"string_j{i}", type=mujoco.mjtJoint.mjJNT_BALL, pos=[0, 0, -SEG / 2],
                           stiffness=k_bend, damping=STRING_DAMPING, armature=STRING_ARMATURE)
        tip_seg = i == N_SEG - 1
        body.add_geom(name=f"string_g{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[STRING_R, SEG / 2, 0],
                      density=STRING_DENSITY * MASS_SCALE, rgba=[1.0, 0.25, 0.6, 1] if tip_seg else [0.98, 0.45, 0.70, 1],
                      contype=1, conaffinity=1, condim=4, friction=[STRING_FRICTION, 0.005, 0.0001],
                      solref=STRING_SOLREF, solimp=STRING_SOLIMP)
        if tip_seg:
            body.add_site(name="string_tip", pos=[0, 0, SEG / 2], size=[0.0008, 0, 0], rgba=[1, 0, 0, 1])
        parent = body


def build_spec(gripper="slim", angle=TURNTABLE_DEG, mains=(), crosses=(), with_string=True, feeder=True,
               grip_force=30.0, main=8, anchor_tail=False):
    spec = build_turntable_spec(angle)
    spec.meshdir = str(PANDA_DIR / "assets")
    spec.delete(spec.geom("probe"))            # the old rigid probe is not used here
    spec.option.timestep = 0.001
    spec.option.noslip_iterations = 0        # (the noslip solver was tried for harder friction but became unstable)
    if gripper == "slim":
        install_slim_gripper(spec, grip_force=grip_force)
    else:
        add_panda_pad_site(spec)
    for g in spec.geoms:                       # string-on-frame friction (contact property only)
        if g.name.startswith("racket_col_"):
            g.friction = [RACKET_FRICTION, 0.005, 0.0001]
    add_installed_strings(spec, mains, crosses)
    if feeder:
        add_feeder_and_string(spec, main, angle, with_string)
        if with_string and anchor_tail:
            # Only for the grip-strength test: the string's tail is held fixed (stiff weld),
            # so pulling on the string loads the grip until it slips.
            spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="string_0", objtype=mujoco.mjtObj.mjOBJ_BODY,
                              solref=[0.02, 1])
    z = RACKET_HEIGHT
    spec.worldbody.add_camera(name="overview", pos=[0.75, 0.05, z + 0.55], xyaxes=[0, 1, 0, -0.55, 0, 0.84])
    return spec


if __name__ == "__main__":
    spec = build_spec()
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"model OK: {m.nbody} bodies, {m.ngeom} geoms, nq={m.nq}, nv={m.nv}")
    out = HERE / "scene_main_string.xml"
    out.write_text(spec.to_xml())
    print(f"saved {out.name} (open with: .venv\\Scripts\\python.exe -m mujoco.viewer --mjcf={out})")
