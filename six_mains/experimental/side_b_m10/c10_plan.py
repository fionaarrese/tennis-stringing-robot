r"""c10_plan.py - PLANNER ONLY (2026-11-26, user task "coordinated string / gripper / clamp planning").

Coordinated M10 sequence C10 from side_b_manual/after_S9E (end B ~67 mm out of M09-throat, clamp B closed on M09):
  C1  two validated T10A' strokes (9 deg rising line, outer-face pivot): tail ~TAIL1 mm, its tip still over the open throat
  C2  grasp from above AT THE INSERTION LEAD (75 mm behind the tip), i.e. ~TAIL1-75 mm out of M09-throat
  C3  keep that grip: strokes along the rising line with IN-PLACE regrips (clamp B closes, fingers open / re-close at
      the same string point) until the pad is PAD_END out -> the lead never changes, the held 75 mm stays in the air
  C4+ T10B swap, carry, T10Q / T10N / T10E (as validated / as t10a_plan's feasible carry from the same end pose)
Checks here (the new parts only):
  a  C1 end: the free tail (straight on the line, TAIL1 long) clear of solids; its tip over the opening (y < 295 mm)
  b  C2: top grasp at the lead point (rolls 0 / +-30): approach + grasp collision-free, hand >= 3 mm from solids
  c  C3: closed-hand poses along the line from the grasp to PAD_END (2 mm samples) and the open-hand regrip poses;
     the held 75 mm (straight along the line beyond the fingers) >= 3 mm from every solid at every sample
  d  the end pose == t10a_plan's feasible carry start (pad PAD_END out, lead 75, roll): carry re-checked here
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\c10_plan.py
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE,
          SIX / "experimental" / "side_b_manual"):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa: E402  (mj_step disabled)
import m10_route_run as Q  # noqa: E402
from carry_plan4 import slerp, ang_deg  # noqa: E402
from loop_access import load  # noqa: E402

mj = F.mujoco
R_STR = 0.000625
LEAD = 0.075
t0 = time.time()
run = Q.M10Route(str(Q.LOAD), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_S9E.pkl")
S, P = run.S, run.P
m = S.model
d = mj.MjData(m)
d.qpos[:] = S.data.qpos
mj.mj_forward(m, d)
run.set_side("B")
h9 = run.h["M09-throat"]
E9, din = np.asarray(h9["entry"]), np.asarray(h9["dir"])
tail0 = float(S.arc_from_tip(E9)[0])
strg = set(S.string_geoms)
solids = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in strg and m.geom_bodyid[g] not in S.robot]
far9 = [g for g in solids if np.linalg.norm(d.geom_xpos[g] - E9) > 0.008 + m.geom_rbound[g]]
probe = m.geom("string_g0").id
rprobe, half = float(m.geom_size[probe][0]), float(m.geom_size[probe][1])
ft = np.zeros(6)
P.model.geom_pos[P.caps] = [0, 0, -5.0]
P.strings_on = 0


def seg_clear(a0, t, L, geoms):
    best = (1.0, None)
    xx = np.cross(t, [0.3, 0.5, 0.8]); xx /= np.linalg.norm(xx)
    for s_ in np.arange(half, L, half):
        c = a0 + t * s_
        d.geom_xpos[probe] = c
        d.geom_xmat[probe] = np.column_stack([xx, np.cross(t, xx), t]).ravel()
        for g in geoms:
            if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > 0.03:
                continue
            v = mj.mj_geomDistance(m, d, probe, g, 0.03, ft) + rprobe - R_STR
            if v < best[0]:
                best = (v, m.geom(g).name)
    return best


def first_q(p, Rq, finger, seeds=None):
    for sd in (seeds or []) + [S.q_cmd] + list(P.arm.seeds)[:12]:
        q, pe, ae = P.arm.solve(sd, p, Rq, iters=400)
        if P.arm.good(pe, ae) and P.collision(q, finger) is None:
            return q
    return None


def chain(poses, q0, finger, clear_min=None):
    q, qs, worst = q0, [], (1e9, None)
    for k, (pp, Rq) in enumerate(poses):
        q2, pe, ae = P.arm.solve(q, pp, Rq, iters=300)
        if not P.arm.good(pe, ae) or np.max(np.abs(q2 - q)) > 0.3:
            return None, f"IK at {k}/{len(poses)}", worst
        hit = P.collision(q2, finger)
        if hit:
            return None, f"hand at {k}/{len(poses)}: {hit}", worst
        if clear_min is not None and k % 3 == 0:
            c = run._solid_clear(q2, finger)
            if c[0] < worst[0]:
                worst = (c[0], c[1], k)
            if c[0] < clear_min:
                return None, f"hand {c[0]} mm from {c[1]} at {k}/{len(poses)}", worst
        qs.append(q2)
        q = q2
    return qs, None, worst


a9 = math.radians(9.0)
dl = -din * math.cos(a9) + np.array([0, 0, 1.0]) * math.sin(a9)
dl /= np.linalg.norm(dl)
on = lambda s_: E9 + dl * s_                                            # noqa: E731
run.TV, run.TH, run.ROLL = 9.0, -2.5, 15.0
E10, u10, L10, ut10, C10 = run._line()
rotT, _ = run._rl_rot(ut10, 15.0)
pre = C10 + ut10 * ((-Q.R.PRE - L10 / 2) / (ut10 @ u10)) - ut10 * LEAD
out = {"tail_now_mm": round(tail0 * 1000, 1), "rows": []}
print("tail now", round(tail0 * 1000, 1), flush=True)
ok = None
for tail1 in (0.105,):
    tip1 = on(tail1)
    a_ = seg_clear(on(0.010), dl, tail1 - 0.010, solids)
    g_out = tail1 - LEAD
    for roll in (0, 30, -30):
        rec = {"tail1_mm": round(tail1 * 1000), "tip_y_mm": round(tip1[1] * 1000), "free_tail_clear_mm": round(a_[0] * 1000, 1),
               "grasp_out_mm": round(g_out * 1000), "roll": roll}
        Rg, nrm = run._rl_rot(dl, roll)
        g = on(g_out)
        qa = first_q(g + nrm * 0.06, Rg, Q.OPEN)
        if qa is None:
            rec["why"] = "b: no approach pose"; out["rows"].append(rec); print(json.dumps(rec), flush=True); continue
        qs, why, worst = chain([(g + nrm * 0.06 * (1 - t), Rg) for t in np.linspace(0, 1, 16)[1:]], qa, Q.OPEN, clear_min=3.0)
        rec["grasp_hand_clear_mm"] = worst[:2]
        if why:
            rec["why"] = f"b grasp: {why}"; out["rows"].append(rec); print(json.dumps(rec, default=str), flush=True); continue
        for pad_end in (0.110,):
            poses = [(on(s_), Rg) for s_ in np.arange(g_out + 0.002, pad_end + 1e-9, 0.002)]
            qc, why, worst = chain(poses, qs[-1], Q.CLOSED_PLAN, clear_min=3.0)
            r2 = dict(rec, pad_end_mm=round(pad_end * 1000), stroke_hand_clear_mm=worst[:2])
            if why is None:                                           # open-hand regrip poses at every 20 mm
                for s_ in np.arange(g_out + 0.020, pad_end + 1e-9, 0.020):
                    if P.collision(first_q(on(s_), Rg, Q.OPEN, [qc[0]]) if False else qc[min(len(qc) - 1, int((s_ - g_out) / 0.002) - 1)], Q.OPEN):
                        why = f"c: open regrip pose at {s_ * 1000:.0f} mm out collides"
                        break
            if why is None:
                lmin = (1.0, None)
                for s_ in np.arange(g_out, pad_end + 1e-9, 0.010):
                    lc = seg_clear(on(s_) + dl * 0.010, dl, LEAD - 0.010, solids)
                    if lc[0] < lmin[0]:
                        lmin = (lc[0], lc[1], round(s_ * 1000))
                r2["held_lead_min_clear_mm"] = [round(lmin[0] * 1000, 1), lmin[1], lmin[2]]
                if lmin[0] < 0.003:
                    why = f"c: held 75 mm {lmin[0] * 1000:.1f} mm from {lmin[1]}"
            if why is None:                                           # d: carry from the end pose (t10a_plan route)
                gE = on(pad_end)
                W1 = gE - dl * 0.040 + np.array([0, 0, 0.015])
                W2 = pre + np.array([0, 0, 0.040])
                cp = [(gE + (W1 - gE) * t, Rg) for t in np.linspace(0, 1, 16)[1:]]
                cp += [(W1 + (W2 - W1) * t, Rg) for t in np.linspace(0, 1, max(2, int(np.linalg.norm(W2 - W1) / 0.002)))[1:]]
                cp += [(W2, slerp(Rg, rotT, t)) for t in np.linspace(0, 1, max(2, int(ang_deg(Rg, rotT) / 3)))[1:]]
                cp += [(W2 + (pre - W2) * t, rotT) for t in np.linspace(0, 1, 21)[1:]]
                qd, why, _ = chain(cp, qc[-1], Q.CLOSED_PLAN)
                tmin, lmin2, dmax, tprev = (1.0, None), (1.0, None), 0.0, dl.copy()
                if why is None:
                    for k, (pp, Rq) in enumerate(cp):
                        dmax = max(dmax, float(np.linalg.norm(pp - E9)))
                        tv = pp - E9; Lt = float(np.linalg.norm(tv))
                        tc = seg_clear(E9 + tv / Lt * 0.008, tv / Lt, Lt - 0.018, far9)
                        if tc[0] < tmin[0]:
                            tmin = (tc[0], tc[1])
                        tdir = Rq[:, 0] if Rq[:, 0] @ tprev > 0 else -Rq[:, 0]
                        tprev = tdir
                        if k % 3 == 0:
                            lc = seg_clear(pp + tdir * 0.010, tdir, LEAD - 0.010, solids)
                            if lc[0] < lmin2[0]:
                                lmin2 = (lc[0], lc[1])
                    if tmin[0] < 0.002:
                        why = f"d TOPOLOGY {tmin[0] * 1000:.1f} mm {tmin[1]}"
                    elif lmin2[0] < 0.002:
                        why = f"d held string {lmin2[0] * 1000:.1f} mm {lmin2[1]}"
                    elif dmax > float(np.linalg.norm(gE - E9)) + 0.001:
                        why = "d pad farther than at the grasp"
                r2.update(carry_tail_min_mm=round(tmin[0] * 1000, 1), carry_lead_min_mm=round(lmin2[0] * 1000, 1))
            r2["why"] = why
            r2["ok"] = why is None
            out["rows"].append(r2)
            print(json.dumps(r2, default=str), flush=True)
            if why is None:
                ok = r2
                break
        if ok:
            break
    if ok:
        break
out["ok"] = ok
out["wall_s"] = round(time.time() - t0)
(HERE / "c10_plan.json").write_text(json.dumps(out, indent=1, default=str))
print("OK", json.dumps(ok, default=str))
