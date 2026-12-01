"""
scene_tfm.py - milestone 2 (M08 then M07, one continuous string) on the TF7000 stringing machine.

Built from stringing_machine/scene_tf7000.py (TF7000 + Wilson Blade 98 v3 + Panda with the slim gripper)
plus the milestone-2 string (two_mains/string_model.py, same pieces) and feeder. Nothing existing is
changed; the clamp positions below are runtime settings of the TF7000 model.

Placement (why it differs from milestone 2):
  * Turntable at 270 deg instead of 90 deg. At 90 deg the head of the racket points at the tension head,
    and milestone 2's 1 m string feeder (straight out of M08-head) would run through it. At 270 deg the
    feeder lies over the free back end of the machine.
  * The robot pedestal stands on the other side of the machine, at (-0.30, +0.10): the robot and the
    racket are then placed relative to each other EXACTLY as in milestone 2 (the whole layout turned
    half a turn about the turntable axis and lifted 0.495 m). The new obstacles are the machine parts.
  * TF7000 clamp A holds M07 11 mm inside the throat (the TF7000 jaws are 4 mm thick; at the default
    7 mm they would sit 0.5 mm from the fingers while the robot works on M08-throat). Clamp B is moved
    to the unused main M12 (head end), out of the way of the M08 string.
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for p in (HERE, PROJECT / "stringing_machine", PROJECT / "two_mains", PROJECT / "main_string", PROJECT,
          PROJECT / "reachability"):
    sys.path.insert(0, str(p))

import tf7000  # noqa: E402
from scene_tf7000 import build_spec as build_machine_scene, hole_world as machine_hole_world, string_plane_z  # noqa: E402
from string_model import STRING_R, add_string_pieces  # noqa: E402
from scene_two import FINE_SEG, piece_lengths  # noqa: E402,F401
from tf7000 import TF7000, _clamp_spot  # noqa: E402

ANGLE = 270.0
ROBOT_BASE = (-0.30, 0.10)
REL_HEIGHT = 0.55
ZR = string_plane_z()                    # 1.045 m
CLAMP_A_FROM_WALL = 0.011
tf7000.CLAMP_PARK["A"] = (*_clamp_spot("M07-throat", CLAMP_A_FROM_WALL), 0.0)
tf7000.CLAMP_PARK["B"] = (*_clamp_spot("M12-head", tf7000.CLAMP_FROM_WALL), 0.0)

RACKET_FRICTION = 0.30                  # as milestones 1-2 (string sliding in the holes)
TUBE_FRICTION, TUBE_BAR_R, TUBE_GAP, TUBE_LEN, TIP_START_OUT = 0.05, 0.0010, 0.060, 1.00, 0.020


def hole_world(name):
    return machine_hole_world(name, ANGLE)


def to_m2_frame(p):
    """World point -> where it was in the milestone-2 world (racket at 90 deg, string plane 0.55 m):
    used to reuse milestone 2's loop and frame measurements unchanged."""
    p = np.atleast_2d(np.asarray(p, float))
    return np.column_stack([-p[:, 0], -p[:, 1], p[:, 2] - ZR + 0.55])


def _quat_z_to(d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    z = np.array([0, 0, 1.0])
    axis = np.cross(z, d)
    s = np.linalg.norm(axis)
    if s < 1e-12:
        return [1, 0, 0, 0] if d[2] > 0 else [0, 1, 0, 0]
    ang = math.atan2(s, z @ d)
    axis /= s
    return [math.cos(ang / 2), *(axis * math.sin(ang / 2))]


def add_feeder(spec):
    """Milestone-2 feeder (square frictionless channel) outside M08-head, at the new position."""
    h = hole_world("M08-head")
    entry, out = h["entry"], -h["dir"]
    start, end = entry + out * TUBE_GAP, entry + out * (TUBE_GAP + TUBE_LEN)
    c = STRING_R + 0.0005 + TUBE_BAR_R
    feeder = spec.worldbody.add_body(name="feeder")
    hh, t = c - TUBE_BAR_R, 0.001
    yaw = math.atan2(out[1], out[0]) - math.pi / 2
    ch = feeder.add_body(name="feeder_channel", pos=((start + end) / 2).tolist(), quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    for i, (pos, size) in enumerate((([0, 0, -hh - t / 2], [hh + t, TUBE_LEN / 2, t / 2]),
                                     ([0, 0, hh + t / 2], [hh + t, TUBE_LEN / 2, t / 2]),
                                     ([-hh - t / 2, 0, 0], [t / 2, TUBE_LEN / 2, hh]),
                                     ([hh + t / 2, 0, 0], [t / 2, TUBE_LEN / 2, hh]))):
        ch.add_geom(name=f"feeder_wall_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                    rgba=[0.55, 0.75, 0.95, 0.35], contype=3, conaffinity=3, priority=1,
                    friction=[TUBE_FRICTION, 0.005, 0.0001], condim=1)
    spec.worldbody.add_geom(name="feeder_tube_visual", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=((start + end) / 2).tolist(),
                            quat=_quat_z_to(out), size=[0.0045, TUBE_LEN / 2, 0], rgba=[0.55, 0.75, 0.95, 0.25],
                            contype=0, conaffinity=0, group=1)
    for k, frac in enumerate((0.45, 0.9)):          # (beyond the end of the machine)
        p = start + (end - start) * frac
        spec.worldbody.add_geom(name=f"feeder_stand_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[p[0], p[1], (p[2] - 0.006) / 2], size=[0.012, 0.012, (p[2] - 0.006) / 2],
                                rgba=[0.4, 0.4, 0.45, 1], contype=0, conaffinity=0)
    return entry, out


def build_spec(segs=None, with_string=True, feeder=True, **_):
    spec, info = build_machine_scene(ROBOT_BASE, REL_HEIGHT, gripper="slim", angle=ANGLE)
    spec.option.timestep = 0.001
    spec.option.noslip_iterations = 0
    for g in spec.geoms:
        if g.name.startswith("racket_col_"):
            g.friction = [RACKET_FRICTION, 0.005, 0.0001]
    if feeder:
        entry, out = add_feeder(spec)
        if with_string:
            segs = piece_lengths() if segs is None else segs
            tip = entry + out * TIP_START_OUT
            add_string_pieces(spec, segs, tip + out * sum(segs), -out)
    return spec


def machine_state(m, d):
    """Turntable locked at 270 deg, clamps at their spots (locked, jaws open)."""
    tf = TF7000(m)
    tf.init(d, ANGLE)
    mujoco.mj_forward(m, d)
    return tf


if __name__ == "__main__":
    m = build_spec().compile()
    d = mujoco.MjData(m)
    machine_state(m, d)
    print(f"model OK: {m.nbody} bodies, {m.ngeom} geoms, nq={m.nq}, nv={m.nv}, string plane {ZR:.3f} m")
    print("contacts at start:", sorted({(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[:d.ncon]})[:10])
