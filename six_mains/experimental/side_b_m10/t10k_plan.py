r"""t10k_plan.py - PLANNER ONLY (2026-11-26, user task "hold-and-lift"). From side_b_manual/after_S9E geometry.

Released, the T10A' tail settles at ~5-6 deg (1.4-8 mm over the handle): with the top-down pinch the open fingers are
vertical plates beside the string and cannot carry it. Hold-roll-lift-slide (T10K), at the end of T10A''s last stroke:
  a  still holding (pad ~SPAD out on the 9 deg outer-face line): roll the hand 90 deg about the string (fingers above
     / below it) - closed fingers vs solids;
  b  lift the held line to PHI above M09-throat's axis (pivot at the outer face);
  c  (clamp B closes on M09) open to the normal opening: the LOWER finger carries the string; slide the open hand out
     along the raised line to the 75 mm lead point - open fingers vs solids, hand >= 3 mm from solids at every sample;
  d  close; carry (back toward M09 + up, over to 40 mm above the validated 9 / -2.5 / roll-15 entry pose, turn, lower)
     with the topology rule (taut tail >= 2 mm from both arms / handle / all solids), held string >= 2 mm,
     pad never farther from M09-throat than at the grasp.
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\t10k_plan.py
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
LEAD, TAIL_TOTAL, SPAD = 0.075, 0.228, 0.053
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


def first_q(p, Rq, finger):
    for sd in [S.q_cmd] + list(P.arm.seeds)[:12]:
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
        if clear_min is not None and k % 2 == 0:
            c = run._solid_clear(q2, finger)
            if c[0] < worst[0]:
                worst = (c[0], c[1], k)
            if c[0] < clear_min:
                return None, f"hand {c[0]} mm from {c[1]} at {k}/{len(poses)}", worst
        qs.append(q2)
        q = q2
    return qs, None, worst


def line_dir(deg):
    a = math.radians(deg)
    v = -din * math.cos(a) + np.array([0, 0, 1.0]) * math.sin(a)
    return v / np.linalg.norm(v)


run.TV, run.TH, run.ROLL = 9.0, -2.5, 15.0
E10, u10, L10, ut10, C10 = run._line()
rotT, _ = run._rl_rot(ut10, 15.0)
pre = C10 + ut10 * ((-Q.R.PRE - L10 / 2) / (ut10 @ u10)) - ut10 * LEAD
rows, ok = [], []
dl9 = line_dir(9.0)
p_end = E9 + dl9 * SPAD
for roll_end in (90, -90, 75, -75, 60, -60):
    R1, _ = run._rl_rot(dl9, 0)
    q_s = first_q(p_end, R1, Q.CLOSED_PLAN)
    if q_s is None:
        rows.append({"roll": roll_end, "why": "no stroke-end pose"}); continue
    for phi in (12.0, 14.0, 10.0):
        dlp = line_dir(phi)
        R1p, _ = run._rl_rot(dlp, 0)
        p_l = E9 + dlp * SPAD + np.array([0, 0, 0.010])            # lift first (+10 mm above the raised line)
        b_poses = [(p_end + (p_l - p_end) * t, slerp(R1, R1p, t)) for t in np.linspace(0, 1, 21)[1:]]
        qb, why, _ = chain(b_poses, q_s, Q.CLOSED_PLAN)
        rec = {"roll": roll_end, "phi_deg": phi, "order": "lift then roll"}
        if why:
            rec.update(stage="b lift", why=why); rows.append(rec); print(json.dumps(rec), flush=True); continue
        Rp, _ = run._rl_rot(dlp, roll_end)
        a_poses = [(p_l, slerp(R1p, Rp, t)) for t in np.linspace(0, 1, 31)[1:]]
        qa, why, _ = chain(a_poses, qb[-1], Q.CLOSED_PLAN)
        if why:
            rec.update(stage="a roll", why=why); rows.append(rec); print(json.dumps(rec), flush=True); continue
        # c: open, slide along the raised string line (outer face -> the lifted pad) to the 75 mm lead point
        dls = (p_l - E9) / np.linalg.norm(p_l - E9)
        Rs, _ = run._rl_rot(dls, roll_end)
        s0 = float(np.linalg.norm(p_l - E9))
        s_g = TAIL_TOTAL - LEAD
        c_poses = [(p_l, slerp(Rp, Rs, t)) for t in np.linspace(0, 1, 4)[1:]]
        c_poses += [(E9 + dls * s_, Rs) for s_ in np.arange(s0 + 0.002, s_g + 1e-9, 0.002)]
        qc, why, worst = chain(c_poses, qa[-1], Q.OPEN, clear_min=3.0)
        g = E9 + dls * s_g
        rec.update(slide_hand_min_clear_mm=worst[:2], grasp_xyz_mm=np.round(g * 1000, 1).tolist(),
                   string_over_handle_at_grasp_mm=round((g[2] - R_STR - Q.HANDLE_TOP) * 1000, 1),
                   line_deg=round(math.degrees(math.asin(dls[2])), 1))
        if why:
            rec.update(stage="c slide", why=why); rows.append(rec); print(json.dumps(rec, default=str), flush=True); continue
        W1 = g - dls * 0.040 + np.array([0, 0, 0.015])
        W2 = pre + np.array([0, 0, 0.040])
        why_all = []
        for variant in ("turn_above", "turn_while_moving"):
            poses = [(g + (W1 - g) * t, Rs) for t in np.linspace(0, 1, 26)[1:]]
            nmv = max(2, int(max(np.linalg.norm(W2 - W1) / 0.002, ang_deg(Rs, rotT) / 3)))
            if variant == "turn_above":
                poses += [(W1 + (W2 - W1) * t, Rs) for t in np.linspace(0, 1, max(2, int(np.linalg.norm(W2 - W1) / 0.002)))[1:]]
                poses += [(W2, slerp(Rs, rotT, t)) for t in np.linspace(0, 1, max(2, int(ang_deg(Rs, rotT) / 2)))[1:]]
            else:
                poses += [(W1 + (W2 - W1) * t, slerp(Rs, rotT, t)) for t in np.linspace(0, 1, nmv)[1:]]
            poses += [(W2 + (pre - W2) * t, rotT) for t in np.linspace(0, 1, 21)[1:]]
            qd, why, _ = chain(poses, qc[-1], Q.CLOSED_PLAN)
            tmin, lmin, dmax = (1.0, None), (1.0, None), 0.0
            if why is None:
                tprev = dls.copy()                      # the held string points to the tip: track it continuously
                for k, (pp, Rq) in enumerate(poses):
                    dmax = max(dmax, float(np.linalg.norm(pp - E9)))
                    tv = pp - E9; Lt = float(np.linalg.norm(tv))
                    tc = seg_clear(E9 + tv / Lt * 0.008, tv / Lt, Lt - 0.018, far9)
                    if tc[0] < tmin[0]:
                        tmin = (tc[0], tc[1], k)
                    tdir = Rq[:, 0] if Rq[:, 0] @ tprev > 0 else -Rq[:, 0]
                    tprev = tdir
                    if k % 3 == 0:
                        lc = seg_clear(pp + tdir * 0.010, tdir, LEAD - 0.010, solids)
                        if lc[0] < lmin[0]:
                            lmin = (lc[0], lc[1], k)
                if tmin[0] < 0.002:
                    why = f"TOPOLOGY taut tail {tmin[0] * 1000:.1f} mm from {tmin[1]}"
                elif lmin[0] < 0.002:
                    why = f"held string {lmin[0] * 1000:.1f} mm from {lmin[1]} at pose {lmin[2]}/{len(poses)}"
                elif dmax > float(np.linalg.norm(g - E9)) + 0.001:
                    why = f"pad {dmax * 1000:.0f} mm from M09 > at grasp"
                elif float((tprev @ ut10)) < 0.9:
                    why = f"held string ends pointing {math.degrees(math.acos(np.clip(tprev @ ut10, -1, 1))):.0f} deg off the entry line"
            why_all.append(f"{variant}: {why}")
            if why is None:
                rec["carry_variant"] = variant
                break
        rec.update(stage="d carry" if why else "all", why=None if why is None else " | ".join(why_all),
                   carry_tail_min_mm=round(tmin[0] * 1000, 1), carry_lead_min_mm=round(lmin[0] * 1000, 1), ok=why is None)
        rows.append(rec); print(json.dumps(rec, default=str), flush=True)
        if why is None:
            ok.append(rec)
            break
    if ok:
        break
out = {"stroke_end_pad_out_mm": SPAD * 1000, "lead_mm": LEAD * 1000, "rows": rows, "ok": ok, "wall_s": round(time.time() - t0)}
(HERE / "t10k_plan.json").write_text(json.dumps(out, indent=1, default=str))
print("OK", json.dumps(ok, default=str))
