r"""carry_plan4.py - PLANNER ONLY (2026-11-26, user task "Fix M10 carry - prevent string wrapping").

The T10M carry (carry_plan3) backed the hand out on the +x side and up from under the handle: the tail (M09-throat ->
fingers) was dragged UNDER the left throat arm (arm_wrap_probe: after_T10B no crossing; after_T10M over + under).

TOPOLOGY RULE (new): the straight segment M09-throat entry -> pad - the tail's taut limit; a slack tail can wrap an arm
only if this segment passes through it - stays >= TAIL_CLEAR from every racket geom (both throat arms, the handle) and
every TF7000 part, at every sample. Also, as carry_plan3: IK continuous (<= 0.3 rad / sample), hand vs solids (closed
fingers, full Panda), held string ahead of the fingers >= TIP_CLEAR from every solid, pad <= 158 mm from M09-throat.

Route candidates from after_T10B:
  (1) slide toward the racket UNDER the throat (-y; escape_probe: 38 mm free), optionally lower
  (2) turn part of the way there (fraction `turn_under` of the turn to the entry orientation)
  (3) rise to `rise` above the start pose while finishing the turn (through the throat opening)
  (4) lower onto the 9 deg down / 2.5 deg side / roll 15 entry line (T10M's start pose)
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\carry_plan4.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE,
          SIX / "experimental" / "side_b_manual"):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa: E402  (mj_step disabled)
import m10_tilt_run as R  # noqa: E402
from loop_access import load  # noqa: E402

mj = F.mujoco
TIP_CLEAR = 0.002            # planning margin for the swept held string (real curled shape; T10M swing ~0.8 mm); NOT a safety limit
TAIL_CLEAR = 0.002
R_STR = 0.000625
PAD_MAX = 0.158


def slerp(Ra, Rb, t):
    Rr = Ra.T @ Rb
    ang = np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return Ra.copy()
    ax = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
    if np.linalg.norm(ax) < 1e-9:
        w, v = np.linalg.eigh((Rr + Rr.T) / 2)
        ax = v[:, np.argmax(w)]
    ax /= np.linalg.norm(ax)
    a = ang * t
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return Ra @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K)


def ang_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


class Checker:
    def __init__(self, run):
        self.run = run
        S = run.S
        m = self.m = S.model
        d = self.d = mj.MjData(m)
        d.qpos[:] = S.data.qpos
        mj.mj_forward(m, d)
        self.lead = run.grip_point_arc()
        self.p0 = S.pad().copy()
        self.R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
        self.M9 = np.asarray(run.h["M09-throat"]["entry"])
        self.sgn = 1.0 if (S.tip() - self.p0) @ self.R0[:, 0] > 0 else -1.0
        strg = set(S.string_geoms)
        self.solids = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in strg
                       and m.geom_bodyid[g] not in S.robot]
        self.far9 = [g for g in self.solids if np.linalg.norm(d.geom_xpos[g] - self.M9) > 0.008 + m.geom_rbound[g]]
        self.probe = m.geom("string_g0").id
        self.rprobe, self.half = float(m.geom_size[self.probe][0]), float(m.geom_size[self.probe][1])
        self.ft = np.zeros(6)
        # the REAL held string (end B's tip to 5 mm before the fingers), in the hand frame: carried rigidly
        pts = S.string_points("A")
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        sel = pts[arc <= self.lead - 0.005]
        self.lead_local = (sel - self.p0) @ self.R0                 # rows: local coordinates
        self.lead_dev_mm = round(float(np.max(np.linalg.norm(np.cross(sel - self.p0, self.sgn * self.R0[:, 0]), axis=1))) * 1000, 1)

    def seg_clear(self, a0, t, L, geoms, skip_end=0.0):
        m, d = self.m, self.d
        best = (1.0, None)
        xx = np.cross(t, [0.3, 0.5, 0.8])
        xx /= np.linalg.norm(xx)
        for s_ in np.arange(self.half, L - skip_end, self.half):
            c = a0 + t * s_
            d.geom_xpos[self.probe] = c
            d.geom_xmat[self.probe] = np.column_stack([xx, np.cross(t, xx), t]).ravel()
            for g in geoms:
                if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > 0.02:
                    continue
                v = mj.mj_geomDistance(m, d, self.probe, g, 0.02, self.ft) + self.rprobe - R_STR
                if v < best[0]:
                    best = (v, m.geom(g).name)
        return best

    def lead_clear(self, p, Rm):
        """Clearance of the real (curled) held string, moved rigidly with the hand, to every solid."""
        m, d = self.m, self.d
        W = p + self.lead_local @ Rm.T
        best = (1.0, None)
        for a, b in zip(W[:-1], W[1:]):
            t = b - a
            Ls = float(np.linalg.norm(t))
            if Ls < 1e-6:
                continue
            t /= Ls
            c = (a + b) / 2
            xx = np.cross(t, [0.3, 0.5, 0.8])
            xx /= np.linalg.norm(xx)
            d.geom_xpos[self.probe] = c
            d.geom_xmat[self.probe] = np.column_stack([xx, np.cross(t, xx), t]).ravel()
            for g in self.solids:
                if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > 0.02:
                    continue
                v = mj.mj_geomDistance(m, d, self.probe, g, 0.02, self.ft) + self.rprobe - R_STR
                if v < best[0]:
                    best = (v, m.geom(g).name)
        return best

    def tail_clear(self, p):
        t = p - self.M9
        L = float(np.linalg.norm(t))
        t /= L
        return self.seg_clear(self.M9 + t * 0.008, t, L - 0.008, self.far9, skip_end=0.010)


def check_poses(run, ck, poses, q0):
    P = run.P
    q, why, qs = q0, None, []
    wl, wt, wd = (1.0, None, None), (1.0, None, None), 0.0
    for k, (pp, Rq) in enumerate(poses):
        q2, pe, ae = P.arm.solve(q, pp, Rq, iters=300)
        if not P.arm.good(pe, ae) or np.max(np.abs(q2 - q)) > 0.3:
            why = f"IK at sample {k}/{len(poses)}"
            break
        hit = P.collision(q2, R.CLOSED_PLAN)
        if hit:
            why = f"hand at sample {k}/{len(poses)}: {hit}"
            break
        wd = max(wd, float(np.linalg.norm(pp - ck.M9)))
        if wd > PAD_MAX:
            why = f"pad {wd * 1000:.1f} mm from M09-throat at sample {k}"
            break
        tc = ck.tail_clear(pp)
        if tc[0] < wt[0]:
            wt = (tc[0], tc[1], k)
        if tc[0] < TAIL_CLEAR:
            why = f"TAIL (taut limit) {tc[0] * 1000:.1f} mm from {tc[1]} at sample {k}/{len(poses)}"
            break
        if k % 2 == 0 or k == len(poses) - 1:
            lc = ck.lead_clear(pp, Rq)
            if lc[0] < wl[0]:
                wl = (lc[0], lc[1], k)
            if lc[0] < TIP_CLEAR:
                why = f"held string {lc[0] * 1000:.1f} mm from {lc[1]} at sample {k}/{len(poses)}"
                break
        qs.append(q2)
        q = q2
    return qs, why, {"pad_to_M09_max_mm": round(wd * 1000, 1), "tail_min_clear_mm": round(wt[0] * 1000, 1),
                     "tail_min_geom": wt[1], "lead_min_clear_mm": round(wl[0] * 1000, 1), "lead_min_geom": wl[1]}


def axis_rot(ax, deg):
    ax = ax / np.linalg.norm(ax)
    a = np.radians(deg)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def route(ck, rotT, pre, d1, dzu, fu, hrise, dx=0.0, mode="slerp", flip_sign=None, flip_deg=180.0):
    p0, R0 = ck.p0, ck.R0
    W1 = p0 + np.array([dx, -d1, dzu])
    W2 = pre + np.array([0, 0, hrise])
    if dzu < -0.015:                       # deep routes: first straight down, then toward the racket (fingers stay under the arm)
        Wd = p0 + np.array([0, 0, dzu])
        poses = [(p0 + (Wd - p0) * s, R0) for s in np.linspace(0, 1, max(2, int(abs(dzu) / 0.002)))[1:]]
        poses += [(Wd + (W1 - Wd) * s, R0) for s in np.linspace(0, 1, max(2, int(np.linalg.norm(W1 - Wd) / 0.002)))[1:]]
    else:
        poses = [(p0 + (W1 - p0) * s, R0) for s in np.linspace(0, 1, max(2, int(np.linalg.norm(W1 - p0) / 0.002)))[1:]]
    if mode == "flip":
        # turn about the hand's own approach axis (z) at W1 so the held string reverses, the hand stays on its side;
        # pick the sign that brings the string closest to the target string direction
        best = None
        for sgn in (1, -1):
            Rf = axis_rot(R0[:, 2], sgn * 180.0) @ R0
            dd = ang_deg(Rf, rotT)
            if best is None or dd < best[0]:
                best = (dd, sgn, Rf)
        _, sgn, Rm = best
        if flip_sign is not None:
            sgn = flip_sign
        Rm = axis_rot(R0[:, 2], sgn * flip_deg) @ R0
        poses += [(W1, axis_rot(R0[:, 2], sgn * flip_deg * s) @ R0) for s in np.linspace(0, 1, max(2, int(flip_deg / 3)) + 1)[1:]]
    elif mode == "pitch":
        # pitch the held string down by flip_deg (fu = pitch angle) about the horizontal axis across it, then turn the
        # hand about the vertical by 180 deg (flip_sign), the string's sweep circle seen from above is small
        t0 = ck.sgn * R0[:, 0]
        ax = np.cross(t0, [0, 0, 1.0])
        ax /= np.linalg.norm(ax)
        Rp = axis_rot(ax, -fu) @ R0 if (axis_rot(ax, -fu) @ t0)[2] < t0[2] else axis_rot(ax, fu) @ R0
        poses += [(W1, slerp(R0, Rp, s)) for s in np.linspace(0, 1, max(2, int(fu / 3)) + 1)[1:]]
        Rm = axis_rot(np.array([0, 0, 1.0]), flip_sign * 180.0) @ Rp
        poses += [(W1, axis_rot(np.array([0, 0, 1.0]), flip_sign * 180.0 * s) @ Rp) for s in np.linspace(0, 1, 61)[1:]]
    else:
        Rm = slerp(R0, rotT, fu)
        if fu > 0:
            poses += [(W1, slerp(R0, Rm, s)) for s in np.linspace(0, 1, max(2, int(ang_deg(R0, Rm) / 3)))[1:]]
    nr = max(2, int(max(np.linalg.norm(W2 - W1) / 0.002, ang_deg(Rm, rotT) / 3)))
    poses += [(W1 + (W2 - W1) * s, slerp(Rm, rotT, s)) for s in np.linspace(0, 1, nr)[1:]]
    poses += [(W2 + (pre - W2) * s, rotT) for s in np.linspace(0, 1, max(2, int(hrise / 0.002)))[1:]]
    return poses


def main():
    run = R.M10Tilt(str(R.LOAD), HERE / "never_written", "_dry")
    load(run, R.LOAD / "after_T10B.pkl")
    S, P = run.S, run.P
    mj.mj_forward(S.model, S.data)
    run.set_side("B")
    run.use("M10-throat", "M10-head")
    S.active = "A"
    run.TV, run.TH, run.ROLL = 9.0, -2.5, 15.0
    ck = Checker(run)
    E, u, L5, ut, C = run._line()
    rotT, _ = run._rl_rot(ut, run.ROLL)
    pre = run._pad_for(-R.PRE, ck.lead)
    P.model.geom_pos[P.caps] = [0, 0, -5.0]
    P.strings_on = 0
    print("start: tail", ck.tail_clear(ck.p0), "lead", ck.lead_clear(ck.p0, ck.R0), "| pre: tail", ck.tail_clear(pre),
          "| turn total deg", round(ang_deg(ck.R0, rotT), 1), flush=True)
    # sanity: the T10M route (carry_plan3) must FAIL the topology rule
    U = ck.p0 - ck.R0[:, 2] * 0.025
    A = np.array([pre[0], pre[1], 1.095])
    via = np.array([U[0], (U[1] + A[1]) / 2, max(U[2], A[2])])
    old = [(ck.p0 + (U - ck.p0) * s, ck.R0) for s in np.linspace(0, 1, 13)[1:]]
    old += [(U + (via - U) * s, ck.R0) for s in np.linspace(0, 1, 30)[1:]]
    _, why_old, info_old = check_poses(run, ck, old, S.q_cmd.copy())
    print("sanity (T10M route, first two legs):", why_old, info_old, flush=True)
    rows, ok = [{"sanity_T10M_route": why_old, **info_old}], []
    print("held string: max deviation from a straight lead", ck.lead_dev_mm, "mm", flush=True)
    grid = [(d1, dzu, mode, fu, sg) for dzu in (-0.030, -0.020, -0.040) for d1 in (0.065, 0.050, 0.080)
            for mode, fu, sg in (("slerp", 1.0, None), ("slerp", 0.5, None), ("flip", None, -1), ("flip", None, 1))]
    for d1, dzu, mode, fu, sg in grid:
        poses = route(ck, rotT, pre, d1, dzu, fu, 0.030, dx=0.0, mode=mode, flip_sign=sg)
        qs, why, info = check_poses(run, ck, poses, S.q_cmd.copy())
        rec = {"mode": mode, "turn_under": fu, "flip_sign": sg, "d1_mm": round(d1 * 1000), "dz_under_mm": round(dzu * 1000),
               "rise_above_pre_mm": 30, "samples": len(poses), "ok": why is None, "why": why, **info}
        rows.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["ok"]:
            ok.append(rec)
        if len(ok) >= 3:
            break
    ok.sort(key=lambda r: -min(r["tail_min_clear_mm"], r["lead_min_clear_mm"]))
    out = {"start": "side_b_m10/from_T10B_branch1/after_T10B (copy of side_b_manual/after_T10B_branch1)",
           "lead_mm": round(ck.lead * 1000, 1), "tail_clear_rule_mm": TAIL_CLEAR * 1000, "rows": rows, "ok": ok}
    (HERE / "carry_plan4.json").write_text(json.dumps(out, indent=1, default=str))
    print("OK", json.dumps(ok, default=str))


if __name__ == "__main__":
    main()
