"""
scene_tf7000.py - the Panda, the Wilson Blade 98 v3 and the TF7000 stringing machine in one MuJoCo model.

Replaces the temporary racket stand of the earlier simulations (a fixed racket on a grey post, with the
turntable angle set by hand) with the TF7000 model of tf7000.py. Nothing existing is changed: this
builds on reachability/horizontal_setup.py (same Panda, same racket files, same collision model) and
moves the racket into the rotating cradle of the machine.

    .venv\\Scripts\\python.exe stringing_machine\\scene_tf7000.py      -> writes scene_tf7000.xml

World layout
  * floor at z = 0; the machine stands on its stand with the turntable axis at world (x, y) = (0, 0);
    the machine's long axis is world y (tension head at +y).
  * the racket's string plane is at Z_R = stand + 315 mm (1.045 m with the stand at its lowest);
    the racket's head center is on the turntable axis, as in the earlier simulations.
  * the Panda stands on its own pedestal; its base is `rel_height` below the string plane
    (0.55 m in the earlier simulations) at (x, y) = `base`, facing the turntable axis.
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for p in (HERE, PROJECT, PROJECT / "reachability", PROJECT / "main_string"):
    sys.path.insert(0, str(p))

from horizontal_setup import build_horizontal_spec  # noqa: E402
from tf7000 import STAND_MIN, STRING_PLANE, TF7000, add_tf7000  # noqa: E402

RACKET_DIR = PROJECT / "racket"
OLD_BASE = (0.30, -0.10)          # robot base of the earlier simulations (best single-arm position)
OLD_REL_HEIGHT = 0.55             # racket 0.55 m above the robot's base in the earlier simulations
RACKET_DENSITY = 658.0            # kg/m^3 for the frame pieces -> 0.305 kg, the Blade 98's strung-less weight class
PEDESTAL_HALF = 0.15              # robot pedestal: 300 x 300 mm (estimate)
HOLES = {h["name"]: h for h in json.loads((RACKET_DIR / "hole_data.json").read_text())["holes"]}


def string_plane_z(stand=STAND_MIN):
    return stand + STRING_PLANE


def rotz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def hole_world(name, angle=90.0, stand=STAND_MIN):
    """World entry/exit/direction of a hole with the turntable at `angle` (same convention as before)."""
    h = HOLES[name]["local"]
    lift = np.array([0, 0, string_plane_z(stand)])
    R = rotz(angle)
    return {"entry": R @ np.array(h["entry"]) + lift, "exit": R @ np.array(h["exit"]) + lift,
            "center": R @ np.array(h["center"]) + lift, "dir": R @ np.array(h["direction"]),
            "length": HOLES[name]["length"]}


def racket_into(spec):
    """Returns racket_adder(cradle, z): the v3 racket (same files and collision pieces as
    build_scene.py) as a body welded to the cradle, string plane at z in the cradle frame."""
    collision = json.loads((RACKET_DIR / "racket_collision.json").read_text())

    def add(cradle, z):
        r = cradle.add_body(name="racket", pos=[0, 0, z])
        # the visual mesh has no mass (density 0); the frame pieces carry the mass (0.305 kg)
        r.add_geom(name="racket_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="racket_visual",
                   material="racket_paint", contype=0, conaffinity=0, group=2, density=0)
        for piece in collision["convex_pieces"]:
            r.add_geom(name="racket_col_" + piece["name"], type=mujoco.mjtGeom.mjGEOM_MESH,
                       meshname="racket_piece_" + piece["name"], contype=3, conaffinity=3, density=RACKET_DENSITY,
                       group=3, rgba=[0.9, 0.3, 0.3, 0.5])
        for name, h in HOLES.items():
            loc = h["local"]
            r.add_site(name=f"hole_{name}_entry", pos=loc["entry"], size=[0.0025, 0, 0], rgba=[0.1, 0.9, 0.1, 0.8])
            r.add_site(name=f"hole_{name}_exit", pos=loc["exit"], size=[0.0015, 0, 0], rgba=[0.9, 0.1, 0.1, 0.8])
    return add


def build_spec(base=OLD_BASE, rel_height=OLD_REL_HEIGHT, stand=STAND_MIN, gripper="slim", angle=90.0):
    """gripper: 'slim' (approved steel fingertips) or 'probe' (rigid probe of the reachability study)."""
    zr = string_plane_z(stand)
    spec = build_horizontal_spec(zr, base)
    # remove the temporary stand, the fixed racket and its world-fixed hole markers
    spec.delete(spec.geom("stand"))
    for site in list(spec.sites):
        if site.name.startswith("hole_"):
            spec.delete(site)
    spec.delete(spec.body("racket"))
    if gripper == "slim":
        from slim_gripper import install_slim_gripper
        spec.delete(spec.body("probe"))
        install_slim_gripper(spec, grip_force=30.0)
    # robot on a pedestal
    link0 = spec.body("link0")
    bz = zr - rel_height
    link0.pos = [base[0], base[1], bz]
    ped = spec.worldbody.add_body(name="robot_pedestal")
    ped.add_geom(name="robot_pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[base[0], base[1], bz / 2],
                 size=[PEDESTAL_HALF, PEDESTAL_HALF, bz / 2], rgba=[0.35, 0.36, 0.4, 1], contype=3, conaffinity=3)
    spec.add_exclude(bodyname1="robot_pedestal", bodyname2="link0")
    info = add_tf7000(spec, stand, racket_adder=racket_into(spec), angle_deg=angle)
    info.update(robot_base=[base[0], base[1], bz], rel_height=rel_height)
    spec.delete(spec.camera("top_view"))
    spec.worldbody.add_camera(name="overview", pos=[1.45, -1.25, zr + 0.75], xyaxes=[0.65, 0.76, 0, -0.36, 0.31, 0.88])
    spec.worldbody.add_camera(name="top", pos=[0, 0.1, zr + 2.2], xyaxes=[1, 0, 0, 0, 1, 0])
    return spec, info


def build(base=OLD_BASE, rel_height=OLD_REL_HEIGHT, stand=STAND_MIN, gripper="slim", angle=90.0):
    spec, info = build_spec(base, rel_height, stand, gripper, angle)
    m = spec.compile()
    return spec, m, info


def initial_state(m, angle=90.0, arm_q=None):
    d = mujoco.MjData(m)
    d.qpos[:9] = m.key_qpos[0, :9]
    d.ctrl[:8] = m.key_ctrl[0, :8]
    if arm_q is not None:
        d.qpos[:7] = arm_q
        d.ctrl[:7] = arm_q
    tf = TF7000(m)
    tf.init(d, angle)
    mujoco.mj_forward(m, d)
    return d, tf


if __name__ == "__main__":
    spec, m, info = build()
    d, tf = initial_state(m)
    print(f"model OK: {m.nbody} bodies, {m.ngeom} geoms, nq={m.nq}, nu={m.nu}, neq={m.neq}")
    print(f"string plane z = {info['string_plane_z']:.3f} m, robot base = {np.round(info['robot_base'], 3)}")
    out = HERE / "scene_tf7000.xml"
    out.write_text(spec.to_xml())
    print(f"saved {out.name}")
