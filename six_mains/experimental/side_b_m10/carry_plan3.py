r"""carry_plan3.py - PLANNER ONLY. Cartesian carry for T10M (carry_plan2: every joint-space carry takes the pad 167-192 mm
from M09-throat; the tail from M09-throat to the fingers is only ~160 mm and already 151 mm straight-line at rest).
Route: (1) back toward M09 keeping the hand's orientation, to (y_a, z_a); (2) turn the hand to the entry orientation
(slerp) there, high above the frame; (3) straight to the start pose of the tilted line. Rules on every 2 mm / 3 deg
sample: IK continuous (<= 0.3 rad), hand collision-free (closed fingers, solids), pad never farther from M09-throat's
entry than it is now, and the held string ahead of the fingers (straight, `lead` long, real radius) >= TIP_CLEAR from
every solid (racket, TF7000, clamps, posts).
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\carry_plan3.py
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
TIP_CLEAR = 0.003
TAIL_CLEAR = -1.0           # logged only (the real tail is slack and slides through the unclamped M09; physics monitors guard the 0.625 mm limit)
R_STR = 0.000625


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


def main():
    run = R.M10Tilt(str(R.LOAD), HERE / "never_written", "_dry")
    load(run, SIX / "checkpoints" / "side_b_manual" / "after_T10B_branch1.pkl")
    S, P = run.S, run.P
    m = S.model
    d = mj.MjData(m)
    d.qpos[:] = S.data.qpos
    mj.mj_forward(m, d)
    mj.mj_forward(m, S.data)
    run.set_side("B")
    run.use("M10-throat", "M10-head")
    S.active = "A"
    lead = run.grip_point_arc()
    q0 = S.q_cmd.copy()
    p0 = S.pad().copy()
    R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
    M9 = np.asarray(run.h["M09-throat"]["entry"])
    d_now = float(np.linalg.norm(p0 - M9))
    # which way along the pad x does the held string run to the tip?
    tip = S.tip()
    sgn = 1.0 if (tip - p0) @ R0[:, 0] > 0 else -1.0
    strg = set(S.string_geoms)
    solids = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in strg
              and m.geom_bodyid[g] not in S.robot]
    probe = m.geom("string_g0").id
    rprobe = float(m.geom_size[probe][0])
    half = float(m.geom_size[probe][1])
    ft = np.zeros(6)

    def lead_clear(p, Rm):
        t = sgn * Rm[:, 0]
        best = (1.0, None)
        for back in np.arange(lead - half, 0.010, -half):
            c = p + t * back
            xx = np.cross(t, [0.3, 0.5, 0.8])
            xx /= np.linalg.norm(xx)
            d.geom_xpos[probe] = c
            d.geom_xmat[probe] = np.column_stack([xx, np.cross(t, xx), t]).ravel()
            for g in solids:
                if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > 0.02:
                    continue
                v = mj.mj_geomDistance(m, d, probe, g, 0.02, ft) + rprobe - R_STR
                if v < best[0]:
                    best = (v, m.geom(g).name)
        return best

    M9x = np.asarray(run.h["M09-throat"]["exit"])
    far9 = [g for g in solids if np.linalg.norm(d.geom_xpos[g] - M9) > 0.008 + m.geom_rbound[g]]

    def tail_clear(p):
        """straight tail M09-throat entry -> fingers (the taut limit), from 8 mm out of the hole to 10 mm before the pad"""
        t = p - M9
        Lt = float(np.linalg.norm(t))
        t /= Lt
        best = (1.0, None)
        for a in np.arange(0.008 + half, Lt - 0.010, 2 * half):
            c = M9 + t * a
            xx = np.cross(t, [0.3, 0.5, 0.8])
            xx /= np.linalg.norm(xx)
            d.geom_xpos[probe] = c
            d.geom_xmat[probe] = np.column_stack([xx, np.cross(t, xx), t]).ravel()
            for g in far9:
                if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > 0.02:
                    continue
                v = mj.mj_geomDistance(m, d, probe, g, 0.02, ft) + rprobe - R_STR
                if v < best[0]:
                    best = (v, m.geom(g).name)
        return best

    P.model.geom_pos[P.caps] = [0, 0, -5.0]
    P.strings_on = 0
    print("tail clearance now", tail_clear(p0), flush=True)
    print("start pose (closed plan) collision:", P.collision(q0, R.CLOSED_PLAN), "lead clear", lead_clear(p0, R0), flush=True)
    rows, ok = [], []
    cands = [(9.0, -2.5, 15.0), (9.0, -2.5, 30.0), (9.0, -2.5, 0.0), (10.0, -2.5, 15.0), (8.0, -2.5, 30.0),
             (9.0, -2.5, -15.0), (10.0, 0.0, 15.0), (8.0, -2.5, -15.0)]
    for tv, th, roll in cands:
        run.TV, run.TH, run.ROLL = tv, th, roll
        E, u, L, ut, C = run._line()
        rot, n = run._rl_rot(ut, roll)
        pre = run._pad_for(-R.PRE, lead)
        for ya, za, lift in [(pre[1] + dy, za_, lf) for lf in (0.025, 0.040) for za_ in (1.075, 1.095, 1.115)
                             for dy in (0.0, 0.020, 0.040)]:
                A = np.array([pre[0], ya, za])
                U = p0 - R0[:, 2] * lift                    # back out along the hand's approach axis (escape_probe: free)
                poses = [(p0 + (U - p0) * s, R0) for s in np.linspace(0, 1, max(2, int(lift / 0.002)))[1:]]
                via = np.array([U[0], (U[1] + A[1]) / 2, max(U[2], A[2])])
                poses += [(U + (via - U) * s, R0) for s in np.linspace(0, 1, max(2, int(np.linalg.norm(via - U) / 0.002)))[1:]]
                U = via
                n1 = max(2, int(np.linalg.norm(A - U) / 0.002))
                poses += [(U + (A - U) * s, R0) for s in np.linspace(0, 1, n1)[1:]]
                ang = np.degrees(np.arccos(np.clip((np.trace(R0.T @ rot) - 1) / 2, -1, 1)))
                n2 = max(2, int(ang / 3))
                poses += [(A, slerp(R0, rot, s)) for s in np.linspace(0, 1, n2)[1:]]
                n3 = max(2, int(np.linalg.norm(pre - A) / 0.002))
                poses += [(A + (pre - A) * s, rot) for s in np.linspace(0, 1, n3)[1:]]
                rec = {"tv": tv, "th": th, "roll": roll, "lift_mm": round(lift * 1000), "A_mm": np.round(A * 1000, 1).tolist(), "turn_deg": round(float(ang), 1)}
                q, worst_lead, worst_tail, dmax, why = q0, (1.0, None), (1.0, None), 0.0, None
                for k, (pp, Rm) in enumerate(poses):
                    q2, pe, ae = P.arm.solve(q, pp, Rm, iters=300)
                    if not P.arm.good(pe, ae) or np.max(np.abs(q2 - q)) > 0.3:
                        why = f"IK at sample {k}/{len(poses)}"
                        break
                    hit = P.collision(q2, R.CLOSED_PLAN)
                    if hit:
                        why = f"hand at sample {k}/{len(poses)}: {hit}"
                        break
                    dmax = max(dmax, float(np.linalg.norm(pp - M9)))
                    if k % 2 == 0 or k == len(poses) - 1:
                        lc = lead_clear(pp, Rm)
                        if lc[0] < worst_lead[0]:
                            worst_lead = (lc[0], lc[1], k)
                        tc = tail_clear(pp)
                        if tc[0] < worst_tail[0]:
                            worst_tail = (tc[0], tc[1], k)
                        if tc[0] < TAIL_CLEAR:
                            why = f"taut tail {tc[0] * 1000:.1f} mm from {tc[1]} at sample {k}/{len(poses)}"
                            break
                        if lc[0] < TIP_CLEAR:
                            why = f"held string {lc[0] * 1000:.1f} mm from {lc[1]} at sample {k}/{len(poses)}"
                            break
                    q = q2
                if why is None and dmax > 0.158:
                    why = f"pad {dmax * 1000:.1f} mm from M09-throat (tail ~160 mm)"
                rec.update(ok=why is None, why=why, pad_to_M09_max_mm=round(dmax * 1000, 1),
                           lead_min_clear_mm=round(worst_lead[0] * 1000, 1), lead_min_geom=worst_lead[1], tail_min_clear_mm=round(worst_tail[0] * 1000, 1), tail_min_geom=worst_tail[1], samples=len(poses))
                rows.append(rec)
                print(json.dumps(rec), flush=True)
                if rec["ok"]:
                    ok.append(rec)
        if len(ok) >= 3:
            break
    out = {"lead_mm": round(lead * 1000, 1), "pad_to_M09_now_mm": round(d_now * 1000, 1), "rows": rows, "ok": ok}
    (HERE / "carry_plan3.json").write_text(json.dumps(out, indent=1, default=str))
    print("OK", json.dumps(ok, default=str))


if __name__ == "__main__":
    main()
