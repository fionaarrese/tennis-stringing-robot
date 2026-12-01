"""
scene_fc.py - the four central mains (M08, M07, M09, M10) on the TF7000 with ONE continuous string
whose BOTH ends are simulated.

Built from stringing_machine/scene_tf7000.py (TF7000 + Wilson Blade 98 v3 + Panda with the slim gripper,
racket at 270 deg, robot at (-0.30, +0.10), string plane 1.045 m), exactly the placement of
tf7000_mains/. Nothing existing is changed; everything below is added to the scene in this folder.

What is new compared with tf7000_mains (milestone 2 on the TF7000):
  * The string is 2.40 m long and both of its ends are real, simulated string ends:
      end A (the old "tip")  -> strings M08 then M07,
      end B (the old "tail") -> strings M09 then M10.
    In milestone 2 end B was replaced by a 1 m feeder tube (a stand-in for "the other half of the
    string"). That tube is gone.
  * The middle of the string lies on a smooth TRAY just beyond the head of the racket (it stands in
    for the bench / the stringer's hand that holds the loose part of a real string). At the start the
    string forms one big loop on the tray, with end A 20 mm in front of M08-head and end B 20 mm in
    front of M09-head, exactly the start of the real Wilson procedure ("start mains at head": both
    ends go into the two centre head holes).
  * A START GUIDE (two short channels of thin low walls on the tray) keeps both ends on their hole
    axes until the robot has pushed them into the head; then it drops 6 mm into the tray, out of the
    way (like a stringer letting go of the string).
  * The string pieces are all 5 mm (milestone 2 used 5 mm only near the tip): the head link between
    M08-head and M09-head and the second throat loop also bend tightly. See bench_string.py.
  * TF7000 clamp B holds end B in M09 at the head while the robot strings M08 and M07 (it replaces the
    feeder's job of keeping end B in place). Later it moves to M10 at the throat. To get past the
    installed M09 string it is lowered under the string bed, moved and raised again: a LIFT slide
    (estimate, 25 mm) is added to each clamp head in this folder's scene. Real clamp bases are lowered
    or tilted to move them between strings; the TF7000's exact mechanism is not modeled.
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for p in (HERE, PROJECT / "tf7000_mains", PROJECT / "stringing_machine", PROJECT / "two_mains",
          PROJECT / "main_string", PROJECT, PROJECT / "reachability"):
    sys.path.insert(0, str(p))

import tf7000  # noqa: E402
from scene_tf7000 import build_spec as build_machine_scene, hole_world as machine_hole_world, string_plane_z  # noqa: E402
from string_model import STRING_R, add_string_pieces  # noqa: E402
from tf7000 import JAW, TF7000, _clamp_spot, _lock, _servo  # noqa: E402

ANGLE = 270.0                    # as tf7000_mains
ROBOT_BASE = (-0.30, 0.10)
REL_HEIGHT = 0.55
ZR = string_plane_z()            # 1.045 m
RACKET_FRICTION = 0.30           # as milestones 1-2
NOSLIP_ITERATIONS = 0            # 0 = as the first four-main run. fc_run.py --noslip N sets N: MuJoCo's noslip
                                 # solver removes the slow sliding ("creep") that its soft friction contacts allow
                                 # under a steady small force; without it the snug loop crept open (see README)
SOLVER = "newton"                # MuJoCo default; "pgs" is ~2.3x faster for long strings (sixteen_mains/ benchmarks)

SEG = 0.005                      # all pieces 5 mm
L_TOT = 2.40                     # string length (m), see README "string length" (attempts 1-2: 1.82 m, too short)
TIP_OUT = 0.020                  # both ends start 20 mm in front of their head hole (as milestone 2)

CLAMP_A_FROM_WALL = 0.011        # clamp A on M07 at the throat (as tf7000_mains)
CLAMP_B_FROM_WALL = 0.011        # clamp B first on M09 at the head (holds end B)
CLAMP_B_M10_FROM_WALL = 0.060    # (first try: clamp B on M10 at the throat; too deep, see fc_run.py step C)
CLAMP_B_M07_FROM_WALL = 0.060    # step C: clamp B onto M07 (its base, 44 mm long, must stay clear of clamp A's)
CLAMP_A_M10_FROM_WALL = 0.011    # step C: clamp A onto M10 at the throat, as milestone 2's clamp
LIFT_RANGE = 0.025               # clamp-head lift (estimate)
LIFT_DOWN = -0.022               # lowered: jaw tops 16 mm below the string plane (fingertips reach 3 mm below)

TRAY_Y0 = 0.058                  # tray starts this far out from the head holes (gap for the fingers, as the
                                 # milestone-2 feeder's 60 mm)
TRAY_LEN, TRAY_HALF_W, TRAY_T = 1.25, 0.30, 0.006
TRAY_FRICTION = 0.30             # smooth bench top (estimate); holds the loose loop in place
TRAY_EVERY = 18                  # only every 18th string piece (every 90 mm) touches the tray: a stiff string
                                 # needs no more support (sag between supports < 0.001 mm); fewer contacts keep it fast
                                 # (all 364 pieces on the tray: 90 ms per 1 ms time step; bench_string.py)
USE_SHELF = False                # attempt 3 only: the shelf pinched the string under the fingertips (see README)
SHELF_Y = (0.023, TRAY_Y0)       # low shelf between the head supports and the tray (see add_tray_and_guide)
SHELF_DROP = 0.004               # its top 4 mm below the string plane (fingertips reach 3 mm below the string)
SHELF_HALF_W = 0.10
GUIDE_Y = (0.062, 0.182)         # start guide: from / to this far out from the head holes
GUIDE_WALL = (0.0005, 0.002)     # wall half thickness, half height
GUIDE_GAP = 0.0010               # string-to-wall clearance
GUIDE_DROP = -0.006

CLAMP_B_M10_SPOT = _clamp_spot("M10-throat", CLAMP_B_M10_FROM_WALL)


def park_clamps():
    """Clamp spots of this experiment (runtime settings of the TF7000 model; tf7000_mains sets others)."""
    tf7000.CLAMP_PARK["A"] = (*_clamp_spot("M07-throat", CLAMP_A_FROM_WALL), 0.0)
    tf7000.CLAMP_PARK["B"] = (*_clamp_spot("M09-head", CLAMP_B_FROM_WALL), 0.0)


park_clamps()


def hole_world(name):
    return machine_hole_world(name, ANGLE)


def n_seg():
    return int(round(L_TOT / SEG))


def tray_top():
    return ZR - STRING_R - 0.0001


def add_tray_and_guide(spec):
    hA, hB = hole_world("M08-head"), hole_world("M09-head")
    out = -hA["dir"]                                      # away from the head (world -y at 270 deg)
    yaw = math.atan2(out[1], out[0]) - math.pi / 2        # body y axis along `out`
    quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    c0 = (hA["entry"] + hB["entry"]) / 2
    zt = tray_top()
    tray = spec.worldbody.add_body(name="fc_tray", pos=(c0 + out * (TRAY_Y0 + TRAY_LEN / 2)).tolist(), quat=quat)
    tray.pos[2] = zt - TRAY_T / 2
    # collision bit 4: only the string pieces given bit 4 (every TRAY_EVERY-th) touch the tray top
    tray.add_geom(name="fc_tray_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[TRAY_HALF_W, TRAY_LEN / 2, TRAY_T / 2],
                  rgba=[0.86, 0.86, 0.82, 1], contype=4, conaffinity=4, condim=3,
                  friction=[TRAY_FRICTION, 0.005, 0.0001])
    # the same tray for the robot (bit 1), its top 2 mm lower so that the string never reaches it
    tray.add_geom(name="fc_tray_body", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, -0.001],
                  size=[TRAY_HALF_W, TRAY_LEN / 2, TRAY_T / 2 - 0.001], rgba=[0.86, 0.86, 0.82, 0],
                  contype=1, conaffinity=1, group=3)
    for k, x in enumerate((-TRAY_HALF_W + 0.02, TRAY_HALF_W - 0.02)):
        for j, y in enumerate((-TRAY_LEN / 2 + 0.03, TRAY_LEN / 2 - 0.03)):
            tray.add_geom(name=f"fc_tray_leg{k}{j}", type=mujoco.mjtGeom.mjGEOM_BOX,
                          pos=[x, y, -(zt - TRAY_T) / 2 - TRAY_T / 2], size=[0.012, 0.012, (zt - TRAY_T) / 2],
                          rgba=[0.4, 0.4, 0.45, 1], contype=0, conaffinity=0)
    # Low shelf just beyond the TF7000 head supports. In the first full run the loose middle of the string
    # (the head link, 100-400 mm long until end B uses it up) sagged into the gap between the head and
    # the tray and wrapped around the two head support posts (their tops are 4.5 mm below the string),
    # so string could no longer slide into M09-head. A real head link is never loose (each main is
    # tensioned at once). The shelf kept the loose string above the posts' tops, but in attempt 3 the string
    # got pinched between the fingertips (3 mm below the string) and the shelf (4 mm below) -> contact
    # force blow-up. Not used: with the 2.40 m string the head link stays long and lies on the tray.
    sl = SHELF_Y[1] - SHELF_Y[0]
    shelf = None if not USE_SHELF else spec.worldbody.add_body(name="fc_shelf", pos=(c0 + out * (SHELF_Y[0] + sl / 2)).tolist(), quat=quat)
    if shelf is not None:
        shelf.pos[2] = ZR - SHELF_DROP - TRAY_T / 2
        shelf.add_geom(name="fc_shelf_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[SHELF_HALF_W, sl / 2, TRAY_T / 2],
                       rgba=[0.78, 0.78, 0.74, 1], contype=1, conaffinity=1, condim=3, friction=[TRAY_FRICTION, 0.005, 0.0001])
    gl = GUIDE_Y[1] - GUIDE_Y[0]
    guide = spec.worldbody.add_body(name="fc_start_guide", pos=(c0 + out * (GUIDE_Y[0] + gl / 2)).tolist(), quat=quat)
    guide.pos[2] = zt + GUIDE_WALL[1]
    guide.add_joint(name="fc_guide_drop", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                    range=[GUIDE_DROP - 0.001, 0.0], damping=50, armature=0.05)
    # body x axis = world x mirrored? compute the wall offsets in the body frame from the hole positions
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    k = 0
    for h in (hA, hB):
        xc = float((R.T @ (h["entry"] - c0))[0])
        for sgn in (-1, 1):
            guide.add_geom(name=f"fc_guide_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                           pos=[xc + sgn * (STRING_R + GUIDE_GAP + GUIDE_WALL[0]), 0, 0],
                           size=[GUIDE_WALL[0], gl / 2, GUIDE_WALL[1]], mass=0.01,
                           rgba=[0.3, 0.55, 0.85, 1], contype=3, conaffinity=3, condim=1, priority=1,
                           friction=[0.0, 0.005, 0.0001])
            k += 1
    spec.add_exclude(bodyname1="fc_tray", bodyname2="fc_start_guide")
    _servo(spec, "fc_guide_drop", "fc_guide_drop", 2000, 50)
    _lock(spec, "fc_guide_drop")


def add_clamp_lifts(spec):
    """A vertical slide (servo + lock) under each clamp head: lowered, the jaws pass under installed strings."""
    for key in ("A", "B"):
        p = f"tf7000_clamp{key}"
        sw = spec.body(f"{p}_swivel")
        sw.add_joint(name=f"{p}_lift", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                     range=[-LIFT_RANGE, 0.0], damping=60, armature=0.05)
        spec.add_exclude(bodyname1=p, bodyname2=f"{p}_swivel")
        _servo(spec, f"{p}_lift", f"{p}_lift", 3000, 0)
        _lock(spec, f"{p}_lift")


def build_spec(with_string=True, **_):
    park_clamps()
    spec, info = build_machine_scene(ROBOT_BASE, REL_HEIGHT, gripper="slim", angle=ANGLE)
    spec.option.timestep = 0.001
    spec.option.noslip_iterations = NOSLIP_ITERATIONS
    spec.option.solver = {"newton": mujoco.mjtSolver.mjSOL_NEWTON, "pgs": mujoco.mjtSolver.mjSOL_PGS}[SOLVER]
    for g in spec.geoms:
        if g.name.startswith("racket_col_"):
            g.friction = [RACKET_FRICTION, 0.005, 0.0001]
    add_clamp_lifts(spec)
    add_tray_and_guide(spec)
    if with_string:
        n = n_seg()
        hA = hole_world("M08-head")
        out = -hA["dir"]
        tip = hA["entry"] + out * TIP_OUT
        # built straight (the welds between sub-chains take their rest pose from this); the real start
        # shape (the loop on the tray) is set by start_shape() before the run
        add_string_pieces(spec, [SEG] * n, tip + out * (n * SEG) + np.array([0, 0, 0.05]), -out)
        spec.body("string_0").add_site(name="string_tail", pos=[0, 0, -SEG / 2], size=[0.0008, 0, 0], rgba=[1, 0, 0, 1])
        spec.geom("string_g0").rgba = [0.55, 0.3, 1.0, 1]        # end B: violet (end A: dark pink)
        for i in range(0, n, TRAY_EVERY):
            spec.geom(f"string_g{i}").contype = 1 | 4
    return spec


# ---------------------------------------------------------------------------------------------------
# start shape: end B in front of M09-head -> straight out -> loop on the tray -> straight in -> end A
# ---------------------------------------------------------------------------------------------------
LEG = 0.175                      # straight part of each end (in the start guide), from the tip outward
BULGE_DEG = 60.0


def _half_loop(x0, y0, out_sign, length, beta):
    """Half of a symmetric loop starting at (x0, y0) heading `out` (along -y if out_sign<0 ...), first
    turning away from the centre line by beta, then back around to cross the centre line. 2-D, in the
    frame where 'out' is -y and the centre line is x = 0, x0 < 0. Returns points every ~1 mm."""
    c = math.cos(beta)
    # x_end = x0 - r1 (1 - cos b) + r2 cos b = 0, r1 b + r2 (pi/2 + b) = length
    a = np.array([[-(1 - c), c], [beta, math.pi / 2 + beta]])
    r1, r2 = np.linalg.solve(a, [-x0, length])
    pts, th, p = [np.array([x0, y0])], -math.pi / 2, np.array([x0, y0], float)
    for r, dth in ((r1, -beta), (r2, math.pi / 2 + beta)):
        n = max(2, int(abs(r * dth) / 0.001))
        for _ in range(n):
            th_new = th + dth / n
            p = p + r * abs(dth / n) * np.array([math.cos((th + th_new) / 2), math.sin((th + th_new) / 2)])
            th = th_new
            pts.append(p.copy())
    return np.array(pts)


def start_shape_points():
    """n_seg + 1 points, SEG apart along the string, from the TAIL (end B) to the TIP (end A)."""
    from string_model import resample
    hA, hB = hole_world("M08-head"), hole_world("M09-head")
    out = -hA["dir"]
    side = np.cross([0, 0, 1.0], out)                    # 2-D frame: u = side, v = -out
    c0 = (hA["entry"] + hB["entry"]) / 2
    xA = float((hA["entry"] - c0) @ side)                # M08 side
    loop_len = L_TOT - 2 * LEG
    y0 = -(TIP_OUT + LEG)                                # leg ends (v coordinate, head holes at v = 0)
    half = _half_loop(-abs(xA), y0, -1, loop_len / 2, math.radians(BULGE_DEG))
    other = half[::-1] * [-1, 1]
    loop2d = np.vstack([half, other[1:]])                # from the end of leg (xA side) around to the other
    if xA > 0:
        loop2d[:, 0] *= -1
    legA = np.array([[xA, -TIP_OUT], [xA, y0]])
    legB = np.array([[-xA, y0], [-xA, -TIP_OUT]])
    path2d = np.vstack([legA, loop2d[1:-1], legB])        # tip A ... tip B
    path = np.array([c0 + side * u + (-out) * v for u, v in path2d])
    path[:, 2] = ZR
    path = path[::-1]                                     # tail (end B) first
    pts = resample(path, SEG)
    n = n_seg()
    if len(pts) < n + 1:                                  # top up the last piece exactly at the tip
        pts = np.vstack([pts, path[-1]])
    return pts[:n + 1]


def machine_state(m, d):
    """Turntable locked at 270 deg, clamps parked (A on M07-throat, B on M09-head), lifts up, guide up."""
    park_clamps()
    tf = TF7000(m)
    tf.init(d, ANGLE)
    for key in ("A", "B"):
        tf.set_lock(d, f"tf7000_clamp{key}_lift", True, 0.0)
        d.ctrl[m.actuator(f"tf7000_clamp{key}_lift").id] = 0.0
    tf.set_lock(d, "fc_guide_drop", True, 0.0)
    d.ctrl[m.actuator("fc_guide_drop").id] = 0.0
    mujoco.mj_forward(m, d)
    return tf


if __name__ == "__main__":
    m = build_spec().compile()
    d = mujoco.MjData(m)
    machine_state(m, d)
    pts = start_shape_points()
    print(f"model OK: {m.nbody} bodies, {m.ngeom} geoms, nq={m.nq}, nv={m.nv}, string {n_seg()} pieces;"
          f" start shape {len(pts)} points, extent x {pts[:, 0].min():.3f}..{pts[:, 0].max():.3f},"
          f" y {pts[:, 1].min():.3f}..{pts[:, 1].max():.3f}")
