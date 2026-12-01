r"""t10a_plan.py - PLANNER ONLY (2026-11-26, user task "Fix M10 string routing before carry").

At side_b_manual/after_S9E (M09 threaded: end B ~65 mm out of M09-throat, clamp B closed on M09 11 mm inside the
head, clamp A holds the division on M08, the Panda free). T10A (branch 1) pulled 160 mm more out ALONG M09-throat's
axis (at plane height): the free tail beyond the fingers then lay UNDER the racket handle (which starts ~125 mm out),
T10R could only grasp it from the side under the handle, and every carry from there wraps the tail round the left
throat arm (carry_plan4: ~216 routes).

T10A' (same validated stroke mechanics, 20 mm strokes with clamp-B regrips) pulls along a line that RISES theta deg out of
M09-throat (through the channel's mid-depth centre; theta <= 10.4 deg = the channel's aim rule, straight pass 12.64 deg).
Checks for each theta:
  A  channel band;
  B  the stroke hand poses (pad 25-60 mm out on the line, hand from above / rolled): IK + full hand vs solids, open
     and closed fingers;
  C  the free tail beyond the fingers (straight along the line, as long as it is after each stroke, up to the final
     tail) >= TAIL_CLEAR from the handle, both throat arms and every solid (margin for the curl seen in T10M, ~4.5 mm);
  D  T10R': the grasp at lead 75-95 mm (approach from above / rolled) and its hand-to-solid clearance;
  E  the carry from that grasp to the validated 9 / -2.5 / roll-15 M10 entry pose (lift, over, turn above, lower),
     with carry_plan4's TOPOLOGY RULE (straight M09-throat -> pad segment >= 2 mm from both arms / handle / all solids),
     held string (straight, `lead`) >= 2 mm, pad <= tail length - 5 mm from M09-throat, IK + hand vs solids.
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\t10a_plan.py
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
import m10_tilt_run as R  # noqa: E402
from carry_plan4 import slerp, ang_deg, axis_rot  # noqa: E402
from loop_access import load  # noqa: E402

mj = F.mujoco
R_STR = 0.000625
PULL = 0.160                  # as T10A
TAIL_CLEAR = 0.005
LEAD_CLEAR = 0.002
TOPO_CLEAR = 0.002
BACK, LIFT = 0.040, 0.015    # carry leg 1: back toward M09-throat along the tail, and up
t_start = time.time()

run = R.M10Tilt(str(R.LOAD), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_S9E.pkl")
S, P = run.S, run.P
m = S.model
d = mj.MjData(m)
d.qpos[:] = S.data.qpos
mj.mj_forward(m, d)
mj.mj_forward(m, S.data)
run.set_side("B")
run.use("M09-head", "M09-throat")
h9 = run.h["M09-throat"]
E9, X9, din = np.asarray(h9["entry"]), np.asarray(h9["exit"]), np.asarray(h9["dir"])     # din: into the bed
L9 = float((X9 - E9) @ din)
out = -din
C9 = E9 + din * (L9 / 2)
tail0 = float(S.arc_from_tip(E9)[0])
strg = set(S.string_geoms)
solids = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in strg
          and m.geom_bodyid[g] not in S.robot]
far9 = [g for g in solids if np.linalg.norm(d.geom_xpos[g] - E9) > 0.008 + m.geom_rbound[g]]
probe = m.geom("string_g0").id
rprobe, half = float(m.geom_size[probe][0]), float(m.geom_size[probe][1])
ft = np.zeros(6)


def seg_clear(a0, t, L, geoms):
    best = (1.0, None)
    xx = np.cross(t, [0.3, 0.5, 0.8])
    xx /= np.linalg.norm(xx)
    for s_ in np.arange(half, L, half):
        c = a0 + t * s_
        d.geom_xpos[probe] = c
        d.geom_xmat[probe] = np.column_stack([xx, np.cross(t, xx), t]).ravel()
        for g in geoms:
            if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > 0.03:
                continue
            v = mj.mj_geomDistance(m, d, probe, g, 0.03, ft) + rprobe - R_STR
            if v < best[0]:
                best = (v, m.geom(g).name, round(s_ * 1000))
    return best


def chain(poses, q0, finger):
    q, qs = q0, []
    for k, (pp, Rq) in enumerate(poses):
        q2, pe, ae = P.arm.solve(q, pp, Rq, iters=300)
        if not P.arm.good(pe, ae) or np.max(np.abs(q2 - q)) > 0.3:
            return None, f"IK at {k}/{len(poses)}"
        hit = P.collision(q2, finger)
        if hit:
            return None, f"hand at {k}/{len(poses)}: {hit}"
        qs.append(q2)
        q = q2
    return qs, None


def first_q(p, Rq, finger):
    for sd in [S.q_cmd] + list(P.arm.seeds)[:10]:
        q, pe, ae = P.arm.solve(sd, p, Rq, iters=400)
        if P.arm.good(pe, ae) and P.collision(q, finger) is None:
            return q
    return None


P.model.geom_pos[P.caps] = [0, 0, -5.0]
P.strings_on = 0
run.TV, run.TH, run.ROLL = 9.0, -2.5, 15.0
E10, u10, L10, ut10, C10 = run._line()
rotT, _ = run._rl_rot(ut10, 15.0)
report = {"checkpoint": "side_b_manual/after_S9E", "M09_throat_channel_mm": round(L9 * 1000, 2),
          "tail_out_of_M09_throat_now_mm": round(tail0 * 1000, 1), "pull_mm": PULL * 1000, "thetas": []}
print("tail now", round(tail0 * 1000, 1), "mm; final", round((tail0 + PULL) * 1000, 1), flush=True)
for th in (9.0, 10.0, 8.0):
    a = math.radians(th)
    dl = out * math.cos(a) + np.array([0, 0, 1.0]) * math.sin(a)
    dl /= np.linalg.norm(dl)
    rec = {"theta_deg": th, "channel_band_mm": round(2.75 - L9 * 1000 * math.tan(a), 2)}
    on_line = lambda s_: C9 + dl * (s_ + L9 / 2)                                   # noqa: E731  s_ = distance out of the entry
    # B: stroke hand poses (pad 25-60 mm out), roll 0 / +-30
    rec["strokes"] = {}
    best_roll = None
    for roll in (0, 30, -30, 60, -60):
        rot, nrm = run._rl_rot(dl, roll)
        q0 = first_q(on_line(0.030), rot, R.CLOSED_PLAN)
        if q0 is None:
            rec["strokes"][roll] = "no start pose"
            continue
        qs, why = chain([(on_line(s_), rot) for s_ in np.arange(0.025, 0.0605, 0.005)], q0, R.CLOSED_PLAN)
        if why is None:
            qs2, why = chain([(on_line(s_), rot) for s_ in np.arange(0.025, 0.0605, 0.005)], q0, R.OPEN)
        rec["strokes"][roll] = "ok" if why is None else why
        if why is None and best_roll is None:
            best_roll = roll
    rec["stroke_roll"] = best_roll
    # C: the free tail after every stroke: from the fingers (pad ~33 mm out) along the line, length = tail - 33 mm
    worst = (1.0, None, None)
    for k in range(0, 9):
        Lt = tail0 + PULL * k / 8 - 0.033
        c = seg_clear(on_line(0.033) + dl * 0.010, dl, Lt - 0.010, solids)
        if c[0] < worst[0]:
            worst = (c[0], c[1], k)
    rec["free_tail_min_clear_mm"] = [round(worst[0] * 1000, 1), worst[1], f"after stroke {worst[2]}"]
    tail_ok = worst[0] >= TAIL_CLEAR
    # tail position over the handle at its start (y ~ 300 mm)
    s300 = float((0.300 - C9[1]) / dl[1]) if abs(dl[1]) > 1e-6 else None
    rec["tail_z_at_y300_mm"] = round(float((C9 + dl * s300)[2]) * 1000, 1) if s300 and s300 > 0 else None
    # D + E: T10R' grasp and the carry
    rec["grasp_carry"] = []
    final_tail = tail0 + PULL
    for lead in (0.075, 0.085):
        g = on_line(final_tail - lead)
        for roll in (0, 30, -30):
            rot, nrm = run._rl_rot(-dl, roll)                 # hand x toward the TIP (outward)... string along pads
            rot_in, _ = run._rl_rot(dl, roll)
            row = {"lead_mm": round(lead * 1000), "roll": roll}
            qg = None
            for Rg in (rot_in, rot):
                qa = first_q(g + nrm * 0.06, Rg, R.OPEN)
                if qa is None:
                    continue
                qs, why = chain([(g + nrm * 0.06 * (1 - t_), Rg) for t_ in np.linspace(0, 1, 13)[1:]], qa, R.OPEN)
                if why is None:
                    qg, Rgr = qs[-1], Rg
                    break
                row["approach"] = why
            if qg is None:
                row["ok"] = False
                rec["grasp_carry"].append(row)
                continue
            # carry: from g (closed), lift 30 mm, over to 40 mm above the pre-pose, turn there, lower
            pre = C10 + ut10 * ((-R.PRE - L10 / 2) / (ut10 @ u10)) - ut10 * lead
            W1 = g - dl * BACK + np.array([0, 0, LIFT])        # back toward M09-throat along the (straight) tail: slack
            W2 = pre + np.array([0, 0, 0.040])
            poses = [(g + (W1 - g) * t_, Rgr) for t_ in np.linspace(0, 1, 16)[1:]]
            poses += [(W1 + (W2 - W1) * t_, Rgr) for t_ in np.linspace(0, 1, max(2, int(np.linalg.norm(W2 - W1) / 0.002)))[1:]]
            poses += [(W2, slerp(Rgr, rotT, t_)) for t_ in np.linspace(0, 1, max(2, int(ang_deg(Rgr, rotT) / 3)))[1:]]
            poses += [(W2 + (pre - W2) * t_, rotT) for t_ in np.linspace(0, 1, 21)[1:]]
            qs, why = chain(poses, qg, R.CLOSED_PLAN)
            tmin, lmin, dmax = (1.0, None), (1.0, None), 0.0
            tail_len = final_tail - lead
            if why is None:
                for k, (pp, Rq) in enumerate(poses):
                    dmax = max(dmax, float(np.linalg.norm(pp - E9)))
                    tvec = pp - E9
                    Ltv = float(np.linalg.norm(tvec))
                    tc = seg_clear(E9 + tvec / Ltv * 0.008, tvec / Ltv, Ltv - 0.018, far9)
                    if tc[0] < tmin[0]:
                        tmin = (tc[0], tc[1], k)
                    if k % 3 == 0:
                        tdir = Rq[:, 0] if (Rq[:, 0] @ (dl if k < 16 else ut10)) > 0 else -Rq[:, 0]
                        lc = seg_clear(pp + tdir * 0.010, tdir, lead - 0.010, solids)
                        if lc[0] < lmin[0]:
                            lmin = (lc[0], lc[1], k)
                if tmin[0] < TOPO_CLEAR:
                    why = f"TOPOLOGY: taut tail {tmin[0] * 1000:.1f} mm from {tmin[1]} at pose {tmin[2]}"
                elif lmin[0] < LEAD_CLEAR:
                    why = f"held string {lmin[0] * 1000:.1f} mm from {lmin[1]} at pose {lmin[2]}"
                elif dmax > float(np.linalg.norm(g - E9)) + 0.001:
                    why = f"pad {dmax * 1000:.0f} mm from M09-throat, more than at the grasp ({np.linalg.norm(g - E9) * 1000:.0f} mm)"
            row.update(ok=bool(why is None and tail_ok), why=why if why else (None if tail_ok else "free tail clearance"),
                       grasp_clear_mm=None, carry_tail_min_mm=round(tmin[0] * 1000, 1), carry_tail_geom=tmin[1],
                       carry_lead_min_mm=round(lmin[0] * 1000, 1), carry_lead_geom=lmin[1], pad_to_M09_max_mm=round(dmax * 1000, 1))
            if qg is not None:
                try:
                    c = run._solid_clear(qg, R.OPEN)
                    row["grasp_clear_mm"] = c
                except Exception as e:                 # (diagnostic only)
                    row["grasp_clear_mm"] = str(e)[:60]
            rec["grasp_carry"].append(row)
            print(json.dumps({"theta": th, **row}, default=str), flush=True)
            if row["ok"]:
                break
        if any(r_["ok"] for r_ in rec["grasp_carry"]):
            break
    rec["feasible"] = bool(any(r_["ok"] for r_ in rec["grasp_carry"]) and best_roll is not None and tail_ok)
    report["thetas"].append(rec)
    print("THETA", json.dumps({k: v for k, v in rec.items() if k != "grasp_carry"}, default=str), flush=True)
report["wall_s"] = round(time.time() - t_start)
(HERE / "t10a_plan.json").write_text(json.dumps(report, indent=1, default=str))
print("FEASIBLE", [(t["theta_deg"], t["feasible"]) for t in report["thetas"]], flush=True)
