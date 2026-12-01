"""
scene_two.py - the scene for milestone 2 (two consecutive mains, one continuous string).

The same scene as milestone 1 (main_string/scene_main.py, unchanged): racket v3 flat on the turntable
at 90 deg, Panda with the approved slim fingertips, string supply in a feeder tube outside M08-head.
Only the string is different:
  * it is longer (enough for M08, the loop around the throat bridge and M07);
  * the 0.55 m nearest the tip has short pieces (FINE_SEG): that part bends at the hole exits and
    around the frame (bend_test.py: 10 mm pieces cannot). The rest keeps the 10 mm pieces of
    milestone 1; it only slides straight through the feeder and M08 (fewer pieces = faster);
  * the feeder tube is longer, to hold the longer string, and FRICTIONLESS (condim 1; milestone 1
    used friction 0.05). With ~250 pieces resting in the tube, the friction rows made every time step
    5x slower; a PTFE guide tube with 0.05 friction and a 1.7 g/m string gives < 0.001 N anyway.
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "main_string"))

from scene_main import (TIP_START_OUT, TUBE_BAR_R, TUBE_FRICTION, TUBE_GAP, _quat_z_to,  # noqa: E402
                        build_spec as build_base, first_hole_frame, hole_world)
from string_model import STRING_R, add_string_pieces  # noqa: E402

FINE_SEG = 0.005           # pieces near the tip: this part bends at the hole exits and around the frame
                           # (bend_test.py: 5 mm stayed out of the frame up to a snug loop; 2.5 mm and 10 mm did worse)
FINE_LEN = 0.55
COARSE_SEG = 0.010         # milestone-1 pieces: this part stays straight (feeder, M08-head, along M08)
COARSE_LEN = 0.45
TUBE_LEN = 1.00


def piece_lengths(fine_seg=FINE_SEG, fine_len=FINE_LEN, coarse_seg=COARSE_SEG, coarse_len=COARSE_LEN):
    """Piece lengths from the tail to the tip."""
    return [coarse_seg] * int(round(coarse_len / coarse_seg)) + [fine_seg] * int(round(fine_len / fine_seg))


def add_feeder(spec, tube_len=TUBE_LEN, main=8):
    """Square low-friction channel outside the first hole (same design as milestone 1, longer)."""
    entry, out = first_hole_frame(main)
    start = entry + out * TUBE_GAP
    end = start + out * tube_len
    c = STRING_R + 0.0005 + TUBE_BAR_R
    feeder = spec.worldbody.add_body(name="feeder")
    h, t = c - TUBE_BAR_R, 0.001
    yaw = math.atan2(out[1], out[0]) - math.pi / 2
    channel = feeder.add_body(name="feeder_channel", pos=((start + end) / 2).tolist(),
                              quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    for i, (pos, size) in enumerate((([0, 0, -h - t / 2], [h + t, tube_len / 2, t / 2]),
                                     ([0, 0, h + t / 2], [h + t, tube_len / 2, t / 2]),
                                     ([-h - t / 2, 0, 0], [t / 2, tube_len / 2, h]),
                                     ([h + t / 2, 0, 0], [t / 2, tube_len / 2, h]))):
        channel.add_geom(name=f"feeder_wall_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                         rgba=[0.55, 0.75, 0.95, 0.35], contype=3, conaffinity=3, priority=1,
                         friction=[TUBE_FRICTION, 0.005, 0.0001], condim=1)
    spec.worldbody.add_geom(name="feeder_tube_visual", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            pos=((start + end) / 2).tolist(), quat=_quat_z_to(out),
                            size=[0.0045, tube_len / 2, 0], rgba=[0.55, 0.75, 0.95, 0.25],
                            contype=0, conaffinity=0, group=1)
    for k, frac in enumerate((0.1, 0.9)):
        p = start + (end - start) * frac
        spec.worldbody.add_geom(name=f"feeder_stand_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[p[0], p[1], (p[2] - 0.006) / 2], size=[0.012, 0.012, (p[2] - 0.006) / 2],
                                rgba=[0.4, 0.4, 0.45, 1], contype=0, conaffinity=0)
    return entry, out


CLAMP_MAIN = 7                  # the clamp holds main M07 ...
CLAMP_FROM_WALL = 0.0029        # ... with its jaws starting 2.9 mm inside the throat hole's inner end
CLAMP_JAW = (0.001, 0.003, 0.0095)   # jaw half sizes: 2 mm thick, 6 mm along the string, 19 mm tall
CLAMP_OPEN_GAP = 0.0015         # each jaw 1.5 mm from the string when open (like the gripper)
CLAMP_FORCE = 30.0              # N, squeeze force when closed (like the gripper)


def clamp_center():
    h = hole_world(f"M{CLAMP_MAIN:02d}-throat")
    return h["exit"] + h["dir"] * (CLAMP_FROM_WALL + CLAMP_JAW[1]), h["dir"]


def add_clamp(spec):
    """Simplified stringing-machine clamp: two steel jaws that rise from below the string bed on both
    sides of main M07, just inside the throat. Each jaw slides sideways on its own joint and is driven
    by a force-limited position actuator (like the gripper): open = 1.5 mm from the string, closed =
    squeezing it with CLAMP_FORCE. It holds the string only by friction, like a real clamp."""
    c, d = clamp_center()
    side = np.cross(d, [0, 0, 1.0])
    yaw = math.atan2(d[1], d[0]) - math.pi / 2
    quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]           # body y axis along the string
    base = spec.worldbody.add_body(name="clamp", pos=[c[0], c[1], c[2] - 0.0045], quat=quat)
    base.add_geom(name="clamp_post", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, -0.03], size=[0.006, 0.004, 0.02],
                  rgba=[0.35, 0.35, 0.4, 1], contype=0, conaffinity=0)
    off = STRING_R + CLAMP_OPEN_GAP + CLAMP_JAW[0]
    for k, sgn in enumerate((-1, 1)):
        jaw = base.add_body(name=f"clamp_jaw{k}", pos=[sgn * off, 0, 0])
        jaw.add_joint(name=f"clamp_slide{k}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-sgn, 0, 0],
                      range=[-0.002, 0.004], damping=150, armature=0.01)
        jaw.add_geom(name=f"clamp_jaw{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(CLAMP_JAW), mass=0.02,
                     rgba=[0.75, 0.75, 0.8, 1], contype=3, conaffinity=3, condim=4,
                     friction=[0.25, 0.005, 0.0001])
        spec.add_actuator(name=f"clamp_act{k}", target=f"clamp_slide{k}", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[20000] + [0] * 9,
                          biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -20000, 0] + [0] * 7,
                          forcelimited=True, forcerange=[-CLAMP_FORCE, CLAMP_FORCE], ctrlrange=[-0.002, 0.004])


CLAMP_CLOSE_CMD = 0.003          # jaw target past the string: the force limit sets the squeeze


def build_spec(segs=None, tube_len=TUBE_LEN, with_string=True, feeder=True, clamp=True):
    spec = build_base(gripper="slim", with_string=False, feeder=False)
    if clamp:
        add_clamp(spec)
    if feeder:
        entry, out = add_feeder(spec, tube_len)
        if with_string:
            # tail in the tube, tip TIP_START_OUT outside M08-head, pointing into the hole
            segs = piece_lengths() if segs is None else segs
            tip = entry + out * TIP_START_OUT
            tail = tip + out * sum(segs)
            add_string_pieces(spec, segs, tail, -out)
    return spec


if __name__ == "__main__":
    m = build_spec().compile()
    print(f"model OK: {m.nbody} bodies, {m.ngeom} geoms, nq={m.nq}, nv={m.nv}")
