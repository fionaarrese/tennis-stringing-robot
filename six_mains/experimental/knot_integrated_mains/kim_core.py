r"""kim_core.py - EXPERIMENTAL integrated tie-off scene (2026-12-01): ONE continuous simulated string through the last mains
of side B, with its own 4H-5H head bridge as the 5H anchor and the free end leaving the last main at 9H.

Route (Wilson Blade 98 16x19 2019 sheet: "Start mains at head. Mains skip 8T and 8H. Tie off mains at 5H.";
racket_v3/validation/summary.md: 5H = M13-head, 6T = M14-throat, 9H = M16-head; sixteen_mains/string_length_study):
  [clamp stand-in, 30 mm inside the bed on M12 near the throat]
  M12 throat -> head | bridge 4H -> 5H outside (M12-head -> M13-head, the ANCHOR) | M13 head -> throat |
  loop 5T -> 6T over the throat arm (M13-throat -> M14-throat; 3-D path ESTIMATED, the hole model has no grommet path) |
  M14 throat -> head | bridge 6H -> 7H | M15 head -> throat | loop 7T -> 9T (8T skipped) | M16 throat -> head |
  [clamp stand-in 30 mm inside the bed on M16 near the head: the machine clamp that holds the last main during a tie-off] |
  out of 9H (M16-head) -> FREE END (400 mm, the tie-off reserve of the length study).
ASSISTED INITIALIZATION of the string bed: this string is placed by the experimenter (not robot-threaded); M08-M11 and side A
are not modelled (their tension is represented by the clamp at the M12 start). The anchor and the working end are the SAME
string. Inside the shared 5H bore the M13 main runs in the lower half (as the anchor did before), leaving the upper half for
the tie-off pass. Geometry: knot_final_assisted/kfa_core (estimated M12/M13 grommets, strip, rounded edge) + kaf_tray (tray
lowered 0.35 m, approved for the tie-off). Refined string model unchanged (kpr_model: plastic hinges, 1.5 / 5 mm pieces).
"""
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in ("knot_autonomous_final", "knot_final_assisted", "knot_dual_panda_official", "knot_dual_panda", "knot_physics_refined"):
    sys.path.insert(0, str(EXP / p))
import kaf_tray  # noqa: E402,F401   (tray lowered; imports kfa_core geometry)
import kaf_run  # noqa: E402
import kdo_core as O  # noqa: E402
import kdo_run as R  # noqa: E402

K = kaf_run.K
C = K.C
KS, KM, KG = C.KS, C.KM, C.KG
CK = K.SIX / "checkpoints" / "knot_integrated_mains"
CK.mkdir(parents=True, exist_ok=True)
RES = HERE / "results"
RES.mkdir(exist_ok=True)
hw = KS.scene_fc.hole_world
DV = O.DV
TAIL_FREE = float(os.environ.get("KIM_TAIL", "0.400"))
CLAMP_IN = 0.030


def H(name, z=0.0):
    h = hw(name)
    off = np.array([0, 0, z])
    return np.asarray(h["entry"], float) + off, np.asarray(h["exit"], float) + off, np.asarray(h["dir"], float)


def line(a, b, step=0.0005):
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
    return [a + (b - a) * t for t in np.linspace(0, 1, n)]


def smooth(pts, n=80):
    return list(KS.catmull(np.asarray(pts, float), n))


def bridge(e_a, d_a, e_b, d_b, out=0.0021, lift=0.0):
    """outside bridge between two hole entries: leaves along -dir, runs `out` outside the chord, enters along dir."""
    o_a, o_b = -d_a, -d_b
    mid = (e_a + e_b) / 2 + KS.unit(o_a + o_b) * out + np.array([0, 0, lift])
    return smooth([e_a + o_a * 0.0004, e_a + o_a * 0.0018, mid, e_b + o_b * 0.0018, e_b + o_b * 0.0004])


def arm_loop(e_a, d_a, e_b, d_b, over=float(os.environ.get("KIM_ARM_Z", "0.0145"))):
    """5T -> 6T: out of 5T into the throat opening, up over the throat arm, down into 6T (ESTIMATE)."""
    o_a, o_b = -d_a, -d_b
    up = np.array([0, 0, over])
    return smooth([e_a + o_a * 0.0004, e_a + o_a * 0.004, e_a + o_a * 0.008 + up * 0.8, (e_a + e_b) / 2 + up + KS.unit(o_a + o_b) * 0.004,
                   e_b + o_b * 0.008 + up * 0.8, e_b + o_b * 0.004, e_b + o_b * 0.0004], 120)


def route():
    """dense polyline (world, m) of the whole string + arc marks."""
    z5 = -DV
    e12t, x12t, d12t = H("M12-throat")
    e12h, x12h, d12h = H("M12-head")          # single-string M12 grommet: on axis (as kfa_core)
    e13h, x13h, d13h = H("M13-head", z5)
    e13t, x13t, d13t = H("M13-throat")
    e14t, x14t, d14t = H("M14-throat")
    e14h, x14h, d14h = H("M14-head")
    e15h, x15h, d15h = H("M15-head")
    e15t, x15t, d15t = H("M15-throat")
    e16t, x16t, d16t = H("M16-throat")
    e16h, x16h, d16h = H("M16-head")
    start = x12t + KS.unit(x12h - x12t) * CLAMP_IN
    P, marks = [], {}

    def add(seq, mark=None):
        if mark:
            marks[mark] = len(P)
        for p in seq:
            if not P or np.linalg.norm(p - P[-1]) > 1e-7:
                P.append(np.asarray(p, float))
    add(line(start, x12h), "M12")
    add(line(x12h, e12h))
    add(bridge(e12h, d12h, e13h, d13h), "bridge_4H_5H")
    add(line(e13h, x13h), "M13_in_5H")
    add(line(x13h, x13t), "M13")
    add(line(x13t, e13t))
    add(arm_loop(e13t, d13t, e14t, d14t), "loop_5T_6T")
    add(line(e14t, x14t))
    add(line(x14t, x14h), "M14")
    add(line(x14h, e14h))
    add(bridge(e14h, d14h, e15h, d15h, out=0.0030), "bridge_6H_7H")
    add(line(e15h, x15h))
    add(line(x15h, x15t), "M15")
    add(line(x15t, e15t))
    add(bridge(e15t, d15t, e16t, d16t, out=0.0045), "loop_7T_9T")
    add(line(e16t, x16t))
    clamp_end = x16h + KS.unit(x16t - x16h) * CLAMP_IN
    add(line(x16t, clamp_end), "M16")
    add(line(clamp_end, x16h), "clampB_stand_in")
    add(line(x16h, e16h))
    add(line(e16h, e16h - d16h * TAIL_FREE), "free_end_9H")
    return np.array(P), marks


def string_points(fine=0.0015, coarse=0.005):
    P, marks = route()
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    sm = {k: float(s[i]) for k, i in marks.items()}
    a5, b5 = sm["bridge_4H_5H"] - 0.030, sm["M13"] + 0.020
    a9 = sm["clampB_stand_in"] - 0.002
    b9 = sm["free_end_9H"] + 0.250

    def segfun(a):
        return fine if (a5 <= a <= b5 or a9 <= a <= b9) else coarse
    pts = KS.chords_var(P, segfun)
    q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, sm, q


CLAMP_END = {}


def _build_one(F, tail_pts, anchor_pts, base2, yaw2, strings=True, bz2=None):
    """kdp_core.build_dual with ONE continuous string ('tail') and two clamp stand-ins instead of tail + anchor staple."""
    key = C._base_key()
    spec = KS.scene_fc.build_spec(with_string=False)
    for k in list(spec.keys):
        spec.delete(k)
    m0 = KS.scene_fc.build_spec(with_string=False).compile()
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = m0.key_qpos[0]
    mujoco.mj_forward(m0, d0)
    b = m0.body("racket").id
    Rb, pb = d0.xmat[b].reshape(3, 3).copy(), d0.xpos[b].copy()
    if strings:
        KG.INFO = KG.add(spec, F.hole, F.w, Rb, pb)
    bz = float(key["link0"][2]) if bz2 is None else float(bz2)
    fr = spec.worldbody.add_frame(pos=[base2[0], base2[1], bz], quat=C.yaw_quat(yaw2))
    spec.attach(C.robot_child_spec(), frame=fr, prefix="p2_")
    ped = spec.worldbody.add_body(name="p2_pedestal", pos=[base2[0], base2[1], bz / 2])
    ped.add_geom(name="p2_pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, size=[C.PED_HALF, C.PED_HALF, bz / 2],
                 rgba=[0.35, 0.36, 0.4, 1], contype=3, conaffinity=3)
    spec.add_exclude(bodyname1="p2_pedestal", bodyname2="p2_link0")
    spec.option.timestep = KS.DT
    spec.option.noslip_iterations = KS.NOSLIP
    spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    if strings:
        KM.add_string(spec, tail_pts, "tail", KS.chain_lengths(tail_pts, 0.0015), rgba=(0.88, 0.10, 0.50, 1), rgba_tip=(0.88, 0.10, 0.50, 1))
        ie = CLAMP_END["piece"]
        for body, name in (("tail_0", "kpr_clamp"), (f"tail_{ie}", "kim_clampB")):
            spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=name, name1="world", name2=body, objtype=mujoco.mjtObj.mjOBJ_BODY,
                              data=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], solref=KM.SB.WELD_SOLREF, solimp=KM.SB.WELD_SOLIMP)
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[:KS.NQ_MACHINE] = key["qpos"][:KS.NQ_MACHINE]
    for i in range(m.nu):
        if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            d.ctrl[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
    for i in range(m.neq):
        d.eq_active[i] = m.eq_active0[i]
    mujoco.mj_forward(m, d)
    return m, d


O._build0 = _build_one


def make_run(tag):
    pl = R.placement()
    pts, sm, q = string_points()
    ce = sm["clampB_stand_in"]
    CLAMP_END["piece"] = int(np.argmin(np.abs((q[:-1] + q[1:]) / 2 - ce)))
    run = C.DualRun(pts, tag, tuple(pl["base"]), math.radians(pl["yaw_deg"]), bz2=pl["base_z_m"])
    run.kim = {"marks_m": sm, "n_pieces": len(pts) - 1, "length_m": float(q[-1]), "clampB_piece": CLAMP_END["piece"],
               "free_end_from_9H_m": TAIL_FREE}
    return run, pl
