r"""kpr_scene.py - EXPERIMENTAL refined-knot scene (2026-11-27). Shared files are only READ (four_mains/scene_fc builds
the unchanged machine + racket + parked Panda scene without its long string).

Site: +x side of the head (clear of the TF7000 pads/posts and of the parked Panda, see knot_physics_validation).
  anchor  STAPLE routed through its holes: from 20 mm inside the bed, out of C16+y, along the outside of the frame
          ANCHOR_STANDOFF proud (on the grommet), into C17+y, 20 mm into the bed; both inner ends welded to the world
          (the anchor string's tension held in the bed). 2 mm pieces.
  tail    from INNER mm inside the bed through C15+y, out of the mouth, the half hitch around the anchor, then the free
          end (TAIL_OUT outside the mouth). Piece lengths: 5 mm, FINE_SEG over FINE_LEN from the mouth (knot region).
          Inner end welded to the world (the TF7000 clamp on the last string) until the holding-load test.
ASSISTED INITIALIZATION (physics validation only): both strings are built in the placed shape (see kpr_model).
"""
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (ROOT / "four_mains", ROOT / "two_mains", ROOT / "main_string", ROOT / "tf7000_mains", ROOT / "stringing_machine",
          ROOT / "six_mains", HERE):
    sys.path.insert(0, str(p))
import scene_fc  # noqa: E402  (read only)
import kpr_model as KM  # noqa: E402

DT = 0.0005
NOSLIP = 10
HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
NQ_MACHINE = 26
HOLE_T, HOLE_A0, HOLE_A1 = "C15+y", "C16+y", "C17+y"
ANCHOR_STANDOFF = 0.0035
ANCHOR_SEG = 0.002
TAIL_OUT = 0.350
INNER = 0.040
LEG_IN = 0.020


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Frame:
    """U along the anchor (C16+y -> C17+y), V = world z, W out of the frame."""

    def __init__(self, standoff=ANCHOR_STANDOFF):
        self.h0, self.h1 = scene_fc.hole_world(HOLE_A0), scene_fc.hole_world(HOLE_A1)
        a0, a1 = self.h0["entry"], self.h1["entry"]
        self.u = unit([a1[0] - a0[0], a1[1] - a0[1], 0])
        self.v = np.array([0, 0, 1.0])
        self.w = unit(np.cross(self.v, self.u))
        if self.w @ np.array([a0[0], a0[1], 0]) < 0:
            self.w = -self.w
        self.mid = (a0 + a1) / 2
        self.standoff = standoff
        self.O = self.mid + self.w * standoff
        self.hole = scene_fc.hole_world(HOLE_T)

    def world(self, p):
        p = np.atleast_2d(p)
        return self.O + p[:, :1] * self.u + p[:, 1:2] * self.v + p[:, 2:3] * self.w

    def local(self, x):
        x = np.atleast_2d(x) - self.O
        return np.column_stack([x @ self.u, x @ self.v, x @ self.w])


def catmull(pts, n=60):
    P = np.asarray(pts, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** 0.5
        for t in np.linspace(t1, t2, n, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(P[-2])
    return np.array(out)


def densify(c, step=0.00002):
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    s = np.arange(0, L[-1], step)
    return np.column_stack([np.interp(s, L, c[:, k]) for k in range(3)]), s


def chords_var(curve, segfun):
    """Vertices on the curve; piece length segfun(arc of the piece start along the curve)."""
    c, s = densify(curve)
    pts, k, arcs = [c[0]], 0, [0.0]
    while True:
        L = segfun(s[k])
        d = np.linalg.norm(c[k:] - pts[-1], axis=1)
        j = np.nonzero(d >= L)[0]
        if len(j) == 0:
            break
        j = k + j[0]
        a, b = c[j - 1], c[j]
        da, db = np.linalg.norm(a - pts[-1]), np.linalg.norm(b - pts[-1])
        q = a + (b - a) * np.clip((L - da) / max(db - da, 1e-12), 0, 1)
        pts.append(pts[-1] + unit(q - pts[-1]) * L)
        arcs.append(s[j])
        k = j
    return np.array(pts)


# --------------------------------------------------------------------------------------------- knot curves (local mm)
def half_hitch_wp(F, ua=-4.0, ru=1.65, rt=3.6, rv=3.6, pitch=3.6, tv=2.4, dw=1.55):
    """Half hitch with the nip (as knot_physics_validation half_hitch2, sized for the grommet): S runs along the frame
    in the plane W = -ru (between the frame and the anchor), along +V, passes UNDER the anchor, wraps 360 deg (up the +V
    side, OVER the top, down the -V side); the end then crosses back OVER S (between S and the anchor) and leaves."""
    s = F.standoff * 1000
    H = F.local(F.hole["entry"])[0] * 1000                     # mm
    hd = F.local(F.hole["entry"] - F.hole["dir"] * 0.0025)[0] * 1000 - H + F.local(F.O)[0] * 0   # 2.5 mm on along the hole axis
    wp = [H, H + hd - F.local(F.O)[0] * 1000, (-20.0, -4.5, -ru - 0.2), (-17.0, -9.5, -ru), (-11.5, -12.0, -ru),
          (-7.0, -11.5, -ru), (ua - 0.3, -8.0, -ru), (ua, -5.0, -ru),
          (ua + 0.4, 0.0, -ru), (ua + 1.0, rv * 0.8, -ru * 0.4), (ua + 1.4, rv, 0.6), (ua + 1.8, rv * 0.7, rt * 0.75),
          (ua + 2.2, 0.0, rt), (ua + 2.6, -rv * 0.7, rt * 0.75), (ua + pitch, -rv, 0.6),
          (ua + pitch - 0.4, -rv - tv * 0.5, -ru + dw + 0.6), (ua + pitch - 2.0, -rv - tv, -ru + dw),
          (ua - 1.0, -rv - tv, -ru + dw), (ua - 5.0, -rv - tv - 0.3, -ru + dw + 0.6), (ua - 9.0, -rv - tv - 1.0, -ru + dw + 2.8)]
    return np.array(wp, float), unit([-0.3, -0.2, 0.93])


def double_half_hitch_wp(F, ua=-0.6, ua2=-5.2, ru=1.65, rt=3.6, rv=3.6, pitch=3.0, tv=2.4, dw=1.55):
    """Two half hitches on the anchor (tennis 'double half hitch'). Hitch 1 exactly as half_hitch_wp at ua. Its end,
    after crossing over S (between S and the anchor), runs on toward the hole, drops to V = -rv - tv - 2.6, turns +V at
    ua2 and makes hitch 2 the same way: UNDER the anchor, 360 deg wrap, then crosses back OVER its own incoming leg
    (between that leg and the anchor) and leaves."""
    wp1, _ = half_hitch_wp(F, ua=ua, ru=ru, rt=rt, rv=rv, pitch=pitch, tv=tv, dw=dw)
    wp1 = wp1[:-3]                                         # up to the crossing over S
    v2 = -rv - tv - 2.6
    wp2 = [(ua - 1.6, -rv - tv, -ru + dw), (ua2 + 1.6, -rv - tv - 0.8, -ru + 0.6), (ua2 + 0.3, v2, -ru), (ua2, v2 + 2.0, -ru),
           (ua2 + 0.2, -rv - 0.6, -ru), (ua2 + 0.5, 0.0, -ru), (ua2 + 1.0, rv * 0.8, -ru * 0.4), (ua2 + 1.3, rv, 0.6),
           (ua2 + 1.6, rv * 0.7, rt * 0.75), (ua2 + 1.9, 0.0, rt), (ua2 + 2.2, -rv * 0.7, rt * 0.75), (ua2 + pitch, -rv, 0.6),
           (ua2 + pitch - 0.4, -rv - 0.9, -ru + dw + 0.6), (ua2 + 1.4, -rv - 1.6, -ru + dw), (ua2 - 1.0, -rv - 1.7, -ru + dw),
           (ua2 - 4.0, -rv - 2.0, -ru + dw + 0.8), (ua2 - 7.5, -rv - 2.8, -ru + dw + 3.0)]
    return np.vstack([wp1, np.array(wp2, float)]), unit([-0.3, -0.2, 0.93])


def parnell_wp(F, ua=0.6, ua2=-2.8, ru=1.65, rt=3.6, rv=3.6, pitch=3.0, tv=2.4, dw=1.55, vf=-4.4):
    """Parnell (as defined here, 2026-11-27, from the usual tennis description 'under the anchor, back over itself,
    under the anchor again, then back through both loops'): wrap 1 = hitch 1 (S under the anchor, 360 deg, end over S);
    wrap 2 on the hole side, wound TOWARD the hole (negative pitch); the end then runs back +U through both loops,
    crossing OVER its own incoming leg and OVER S (between each of them and the anchor), so both standing strands nip it
    against the anchor; it leaves straight out of the frame."""
    wp1, _ = half_hitch_wp(F, ua=ua, ru=ru, rt=rt, rv=rv, pitch=pitch, tv=tv, dw=dw)
    wp1 = wp1[:-3]
    w0 = -ru + dw
    wp2 = [(ua - 1.6, -rv - tv, w0), (ua2 + 1.4, -rv - tv - 0.8, -ru + 0.6), (ua2 + 0.3, -rv - tv - 2.6, -ru), (ua2, -rv - tv - 0.6, -ru),
           (ua2 + 0.1, -rv - 0.6, -ru), (ua2 - 0.3, 0.0, -ru), (ua2 - 0.8, rv * 0.8, -ru * 0.4), (ua2 - 1.1, rv, 0.6),
           (ua2 - 1.4, rv * 0.7, rt * 0.75), (ua2 - 1.7, 0.0, rt), (ua2 - 2.0, -rv * 0.7, rt * 0.75), (ua2 - 2.5, -rv, 0.6),
           (ua2 - 2.3, -rv - 0.6, w0 + 0.5), (ua2 - 1.2, vf, w0), (ua2, vf, w0), (ua2 + 1.7, vf, w0 + 0.1), (ua, vf, w0),
           (ua + 0.9, vf, w0 + 0.8), (ua + 1.3, vf - 0.1, w0 + 3.0)]
    return np.vstack([wp1, np.array(wp2, float)]), unit([0.2, -0.1, 0.97])


KNOT_WP = {"half_hitch": half_hitch_wp, "double_half_hitch": double_half_hitch_wp, "parnell": parnell_wp}


def tail_curve(F, knot="half_hitch", **kw):
    h = F.hole
    din = unit(h["dir"])
    wp, out_dir = KNOT_WP[knot](F, **kw)
    wout = F.world(wp * 1e-3)
    c = catmull(np.vstack([h["exit"] + din * INNER, h["exit"], wout]), n=80)
    Lout = np.sum(np.linalg.norm(np.diff(catmull(wout, 80), axis=0), axis=1))
    dirw = unit(F.world(np.array([out_dir]))[0] - F.O)
    end = c[-1] + dirw * (TAIL_OUT - Lout + 0.01)
    return np.vstack([c, np.linspace(c[-1], end, 60)[1:]])


def anchor_curve(F):
    s = F.standoff
    out = []
    for h, sg in ((F.h0, -1), (F.h1, 1)):
        din = unit(h["dir"])
        Ul = F.local(h["entry"])[0]
        leg = [h["exit"] + din * LEG_IN, h["exit"], h["entry"], F.world([Ul + np.array([0, 0, 0.0012])])[0],
               F.world([np.array([Ul[0] - sg * 0.0015, 0, -0.0008])])[0]]
        out.append(leg if sg < 0 else leg[::-1])
    a, b = out
    mid = [F.world([np.array([u, 0, 0])])[0] for u in np.linspace(F.local(a[-1])[0, 0] + 0.0015, F.local(b[0])[0, 0] - 0.0015, 4)]
    return catmull(np.vstack(a + mid + b), n=80)


def tail_points(F, fine_seg=0.0015, fine_len=0.100, knot="half_hitch", **kw):
    c = tail_curve(F, knot, **kw)
    _, s = densify(c)
    cd, _ = densify(c)
    s_mouth = s[int(np.argmin(np.linalg.norm(cd - F.hole["entry"], axis=1)))]

    def segfun(a):
        if fine_seg and s_mouth - 0.003 <= a < s_mouth + fine_len:
            return fine_seg
        return 0.005
    return chords_var(c, segfun)


def chain_lengths(pts, fine_seg):
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return [20 if (fine_seg and abs(sg - fine_seg) < 1e-4) else 10 for sg in segs]


# --------------------------------------------------------------------------------------------- model
def build(F, tail_pts, anchor_pts, fine_seg, plastic, damp_scale=1.0, grommet=False):
    spec = scene_fc.build_spec(with_string=False)
    if grommet:                                   # experimental tie-off grommet on C15+y (kpr_grommet), racket body
        import kpr_grommet as KG
        m0 = spec.compile()
        d0 = mujoco.MjData(m0)
        d0.qpos[:] = m0.key_qpos[0]
        mujoco.mj_forward(m0, d0)
        b = m0.body("racket").id
        KG.INFO = KG.add(spec, F.hole, F.w, d0.xmat[b].reshape(3, 3).copy(), d0.xpos[b].copy())
    spec.option.timestep = DT
    spec.option.noslip_iterations = NOSLIP
    spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    KM.add_string(spec, tail_pts, "tail", chain_lengths(tail_pts, fine_seg), damp_scale=damp_scale)
    KM.add_string(spec, anchor_pts, "anchor", [20] * (len(anchor_pts) - 1), rgba=(0.30, 0.75, 1.0, 1),
                  rgba_tip=(0.30, 0.75, 1.0, 1), damp_scale=damp_scale)
    na = len(anchor_pts) - 1
    for body, name in (("tail_0", "kpr_clamp"), ("anchor_0", "kpr_anchor0"), (f"anchor_{na - 1}", "kpr_anchor1")):
        spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=name, name1="world", name2=body, objtype=mujoco.mjtObj.mjOBJ_BODY,
                          data=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], solref=KM.SB.WELD_SOLREF, solimp=KM.SB.WELD_SOLIMP)
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[:NQ_MACHINE] = m.key_qpos[0, :NQ_MACHINE]
    d.ctrl[:] = m.key_ctrl[0]
    d.qpos[:7] = HOME
    # hold every machine position servo at its joint's current position (the keyframe's ctrl is all zero: with it the
    # turntable servo turned the racket from 270 deg toward 0 from the first step - found 2026-11-27, it also affected
    # the knot_physics_validation runs next to the frame)
    for i in range(m.nu):
        if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            d.ctrl[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
    d.ctrl[:7] = HOME
    J = KM.Joints(m, ["tail", "anchor"])
    if not plastic:
        J.set_straight_rest(m)                 # elastic ablations: the baseline's straight rest shape (full stress)
    mujoco.mj_forward(m, d)
    return m, d, J
