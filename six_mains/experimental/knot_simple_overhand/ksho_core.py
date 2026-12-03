r"""ksho_core.py - EXPERIMENTAL simple overhand (stopper) knot on ONE main string (2026-12-01). Isolated: earlier files are
only READ (knot_integrated_mains/kim_core and what it imports: kdo/kdp dual-Panda scene, refined string model kpr_model,
grooved fingertips, tray lowered); patches go to imported module objects only.

Scene: ONE string. Start welded 30 mm inside the bed on M13 near the throat (= the machine clamp), M13 throat -> head, out
of the M13-head hole (5H) and FREE outside the frame.
Initial shape (ASSISTED, documented): the outside part is placed as a LOOSE LOOP WITH ITS CROSSING, the tip NOT through it:
  local frame G at the 5H mouth: W out of the frame (-y), V up (+z), U = +x (toward Panda 1)
  standing part along +W to W = 72 mm | loop in the V-W plane (centre W 72, V 30, R 30 mm), drifting +7 mm in U |
  the strand then crosses UNDER the standing part (V -1.6 mm) heading -U | runs to U = -85 (Panda 2 side) | hook up to
  V = 30 and back +U along the loop axis | tip at U = -22 (22 mm before the loop plane, NOT threaded).
Robots then: Panda 1 holds the loop, Panda 2 grasps the tail and pushes the tip through the loop (+U), handoff to Panda 1,
Panda 1 pulls the tip through and tightens; release; watch.
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "knot_integrated_mains"))
import kim_core as M  # noqa: E402

K, C, KS, KM, KG, O = M.K, M.C, M.KS, M.KM, M.KG, M.O
CK = K.SIX / "checkpoints" / "knot_simple_overhand"
CK.mkdir(parents=True, exist_ok=True)
RES = HERE / "results"
RES.mkdir(exist_ok=True)
LOOP_W, LOOP_V, LOOP_R, LOOP_DU = 0.072, 0.030, 0.030, 0.007
HOOK_U, TIP_U, CROSS_V = -0.085, -0.022, -0.0016   # tail crosses UNDER the standing part (verified: threading gives det 3)


class G:
    """local frame at the M13-head (5H) mouth."""

    def __init__(self):
        e, x, d = M.H("M13-head")
        self.O = np.asarray(e, float)
        self.w = KS.unit(-np.asarray(d, float))
        self.v = np.array([0, 0, 1.0])
        self.u = KS.unit(np.cross(self.v, self.w))
        self.dir = np.asarray(d, float)

    def world(self, p):
        p = np.atleast_2d(p)
        return self.O + p[:, :1] * self.u + p[:, 1:2] * self.v + p[:, 2:3] * self.w

    def local(self, x):
        x = np.atleast_2d(x) - self.O
        return np.column_stack([x @ self.u, x @ self.v, x @ self.w])


def outside_curve():
    """local (U, V, W) metres of the free part, from the mouth to the tip (assisted loose loop, tip NOT threaded)."""
    pts = [(0, 0, 0.0005), (0, 0, 0.020), (0, 0, 0.045)]
    th = np.linspace(0, 2 * math.pi - 0.85, 40)
    for t in th:
        pts.append((LOOP_DU * t / (2 * math.pi), LOOP_V - LOOP_R * math.cos(t), LOOP_W + LOOP_R * math.sin(t)))
    # leaving the loop near the bottom on the -W side, cross OVER the standing part heading -U
    pts += [(0.006, 0.006, 0.050), (0.0025, CROSS_V + 0.0006, 0.053), (0.0, CROSS_V, 0.054), (-0.010, CROSS_V - 0.0002, 0.056),
            (-0.035, 0.002, 0.060), (-0.060, 0.004, 0.064), (HOOK_U + 0.008, 0.008, 0.068)]
    # hook: up to the loop axis height and back toward +U, tip before the loop plane
    pts += [(HOOK_U - 0.006, 0.016, 0.071), (HOOK_U + 0.004, LOOP_V - 0.002, LOOP_W), (HOOK_U + 0.020, LOOP_V, LOOP_W),
            (-0.045, LOOP_V, LOOP_W), (TIP_U, LOOP_V, LOOP_W)]
    return np.array(pts, float)


def route():
    g = G()
    e13t, x13t, d13t = M.H("M13-throat")
    e13h, x13h, d13h = M.H("M13-head")
    start = x13t + KS.unit(x13h - x13t) * M.CLAMP_IN
    P, marks = [], {}

    def add(seq, mark=None):
        if mark:
            marks[mark] = len(P)
        for p in seq:
            p = np.asarray(p, float)
            if not P or np.linalg.norm(p - P[-1]) > 1e-7:
                P.append(p)
    add(M.line(start, x13h), "M13")
    add(M.line(x13h, e13h), "hole_5H")
    out = KS.catmull(g.world(outside_curve()), n=40)
    add(out, "outside")
    return np.array(P), marks


def string_points(fine=0.0015, coarse=0.005):
    P, marks = route()
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    sm = {k: float(s[i]) for k, i in marks.items()}
    a = sm["hole_5H"] - 0.030

    def segfun(x):
        return fine if x >= a else coarse
    pts = KS.chords_var(P, segfun)
    q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, sm, q


def _build_single(F, tail_pts, anchor_pts, base2, yaw2, strings=True, bz2=None):
    """kim_core._build_one with ONE clamp weld only (tail_0 = machine clamp on the main)."""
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
        spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name="kpr_clamp", name1="world", name2="tail_0", objtype=mujoco.mjtObj.mjOBJ_BODY,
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


O._build0 = _build_single


def make_run(tag):
    pl = M.R.placement()
    pts, sm, q = string_points()
    run = C.DualRun(pts, tag, tuple(pl["base"]), math.radians(pl["yaw_deg"]), bz2=pl["base_z_m"])
    run.G = G()
    run.sho = {"marks_m": sm, "n_pieces": len(pts) - 1, "length_m": float(q[-1])}
    return run, pl


# ------------------------------------------------------------------------------------------------ knot topology
def _closure(P, far=3.0):
    """close the open curve (mouth -> tip) for a knot invariant: extend both ends straight by `far` m and join them
    through a big detour (projection-safe: the far arcs lie outside every other part)."""
    a_dir = KS.unit(P[0] - P[3])
    up = np.array([0, 0, 1.0])
    A = P[0] + a_dir * far                 # standing end: straight back into the racket
    B = P[-1] + up * far                   # tip: straight UP (does not thread the loop by itself)
    return np.vstack([B, B + up * 50, A + up * 50, A, P[:1]])


def knot_determinant(P, proj=(0.31, 0.47, 0.83)):
    """|Alexander polynomial at -1| of the closed curve (3 = trefoil/overhand, 1 = unknot), from a generic projection."""
    d = KS.unit(np.asarray(proj, float))
    e1 = KS.unit(np.cross(d, [1.0, 0, 0]))
    e2 = np.cross(d, e1)
    return det_closed(np.vstack([P, _closure(P)]), d)


def det_closed(Q, d):
    """Q: closed polyline (last point == first point)."""
    d = KS.unit(np.asarray(d, float))
    e1 = KS.unit(np.cross(d, [1.0, 0, 0]))
    e2 = np.cross(d, e1)
    n = len(Q)
    X = np.column_stack([Q @ e1, Q @ e2])
    Z = Q @ d
    cr = []          # (param over, param under, sign)
    for i in range(n - 1):
        p, r = X[i], X[i + 1] - X[i]
        for j in range(i + 2, n - 1):
            if i == 0 and j == n - 2:
                continue
            q, s = X[j], X[j + 1] - X[j]
            den = r[0] * s[1] - r[1] * s[0]
            if abs(den) < 1e-15:
                continue
            t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / den
            u = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / den
            if 0 <= t < 1 and 0 <= u < 1:
                zi = Z[i] + t * (Z[i + 1] - Z[i])
                zj = Z[j] + u * (Z[j + 1] - Z[j])
                pi_, pj = i + t, j + u
                # larger Z along d = farther from the viewer looking along -d ... viewer at +d: larger Z is over
                cr.append((pi_, pj) if zi > zj else (pj, pi_))
    nc = len(cr)
    if nc == 0:
        return 1, 0
    unders = sorted(c[1] for c in cr)
    L = float(n - 1)

    def arc_of(x):          # arcs are separated by under-crossing points; arc k starts after unders[k-1]
        k = int(np.searchsorted(unders, x, side="right"))
        return k % nc
    Mx = np.zeros((nc, nc))
    for k, (po, pu) in enumerate(cr):
        a_over = arc_of(po)
        a_in = arc_of(pu - 1e-9)
        a_out = arc_of(pu + 1e-9)
        Mx[k, a_over] += 2
        Mx[k, a_in] -= 1
        Mx[k, a_out] -= 1
    det = round(abs(np.linalg.det(Mx[1:, 1:]))) if nc > 1 else 1
    return int(det), nc


def knot_state(run):
    P = run.pts("tail")
    q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    i0 = int(np.argmax(q >= run.sho["marks_m"]["outside"]))
    Pk = P[i0:]
    dets = [knot_determinant(Pk, pr) for pr in ((0.31, 0.47, 0.83), (0.62, -0.21, 0.75), (-0.4, 0.55, 0.73))]
    det = max(set(d_ for d_, _ in dets), key=[d_ for d_, _ in dets].count)
    L = run.G.local(Pk) * 1000
    return {"determinant": det, "dets": dets, "overhand": det == 3, "tip_local_mm": [round(float(x), 1) for x in L[-1]],
            "knot_extent_mm": [round(float(x), 1) for x in (L.max(0) - L.min(0))]}


def use_fallback_curve():
    """OPTION 2 (assisted complete loose overhand): the same loop with the tip already through it (as ksho_grip --fallback)."""
    global outside_curve
    _oc = outside_curve

    def threaded():
        return np.vstack([_oc(), [(0.010, LOOP_V, LOOP_W), (0.035, LOOP_V, LOOP_W), (0.060, LOOP_V - 0.004, LOOP_W + 0.006)]])
    outside_curve = threaded
