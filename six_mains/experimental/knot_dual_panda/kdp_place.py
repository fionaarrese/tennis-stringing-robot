r"""kdp_place.py - PLANNER ONLY: where can Panda 2 stand (floor pedestal, same height as Panda 1) so that the handoff at
the C15-y tie-off is feasible?  Panda 1 keeps the validated single-Panda push plan (knot_tip_recovery
plan_minus_nokink.json, depth 60 mm). Per candidate base (yaw facing the tie-off):
  T0 pedestal clear of the machine / tray / Panda 1 pedestal (>= 30 mm)
  T1 Panda 2 open-finger grasp pose 10 or 20 mm above the tip (V -60, slot plane) with Panda 1 at its push end (closed)
  T2 Panda 2 straight 100 mm approach to it
  T3 Panda 1 opens and retreats (planned retreat pose, joint path) while Panda 2 holds (closed)
  T4 Panda 2 pulls the tail through (pad to one of the knot_tip_recovery pull-through end points) with Panda 1 retreated
String contacts are ignored here (checked live in physics). Output results/placement.json
    .venv\Scripts\python.exe six_mains\experimental\knot_dual_panda\kdp_place.py
"""
import json
import math
import time

import mujoco
import numpy as np

import kdp_core as C

PULL_TO = [(-141, 141), (-120, 160), (-160, 120), (-100, 120), (-150, 60)]


def main():
    t0 = time.time()
    F = C.KS.Frame()
    plan = json.loads((C.EXP / "knot_tip_recovery" / "results" / "plan_minus_nokink.json").read_text())
    rows = [r for r in plan if r.get("ok") and r["depth_mm"] == 60]
    pts = C.tail_points(F)
    apts = C.KS.chords_var(C.KS.anchor_curve(F), lambda a: C.KS.ANCHOR_SEG)
    base0, yaw0 = (-0.6, 0.6), 0.0
    m, d = C.build_dual(F, pts, apts, base0, yaw0)
    mL, _ = C.build_dual(F, None, None, base0, yaw0, strings=False)
    P = C.Planner(m, d, mL)
    P.tail_check = "ignore"
    ped = m.geom("p2_pedestal").id
    others = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in P.rgeom[1]
              and g not in P.rgeom[2] and g != ped and m.geom(g).name != "floor" and g not in P.tail and g not in P.anchor]
    P0 = F.world(np.array([[C.UA, 0, -1.65]]) * 1e-3)[0]
    tip = F.world(np.array([[C.UA, -60, -1.65]]) * 1e-3)[0]
    sdir = -F.v
    cands = []
    for x in np.arange(-0.85, -0.19, 0.1):
        for y in np.arange(-0.5, 0.81, 0.1):
            cands.append((round(x, 2), round(y, 2)))
    for x in np.arange(0.25, 0.66, 0.1):
        for y in np.arange(-0.3, 0.61, 0.1):
            cands.append((round(x, 2), round(y, 2)))
    def uw(x, y):
        dlt = np.array([x, y, 0.0]) - F.O
        return float(dlt @ F.u), float(dlt @ F.w)
    # skip bases behind Panda 1 (straight out from the tie-off: Panda 1's own workspace); sides first
    cands = [c for c in cands if not (uw(*c)[1] > 0.2 and abs(uw(*c)[0]) < 0.3)]
    cands.sort(key=lambda c: (abs(abs(uw(*c)[0]) - 0.4), c[0] > 0))
    out = []
    ft = np.zeros(6)
    n_ok = 0
    for (x, y) in cands:
        if n_ok >= 4:
            break
        hd = math.hypot(tip[0] - x, tip[1] - y)
        if not (0.25 <= hd <= 0.78) or math.hypot(x + 0.30, y - 0.10) < 0.34:
            continue
        yaw = math.atan2(tip[1] - y, tip[0] - x)
        for mm in (m, mL):
            C.set_p2_base(mm, (x, y), yaw)
        mujoco.mj_forward(m, d)
        mujoco.mj_forward(mL, mujoco.MjData(mL))
        clr = 1.0
        for g in others:
            if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[ped]) - m.geom_rbound[g] - m.geom_rbound[ped] > 0.03:
                continue
            clr = min(clr, mujoco.mj_geomDistance(m, d, ped, g, 0.03, ft))
        r = {"base": [float(x), float(y)], "UW_local_m": [round(v, 3) for v in uw(x, y)], "yaw_deg": round(math.degrees(yaw), 1), "dist_to_tip_m": round(hd, 3), "pedestal_clear_mm": round(clr * 1000, 1)}
        if clr < 0.03:
            r["fail"] = "T0 pedestal"
            out.append(r)
            continue
        ok = None
        why_all = {}
        for row in rows:
            behind = row["regrasp_behind_mm"]
            q1e, q1r = np.array(row["P1"]["q"]), np.array(row["P2"]["q"])
            pad3 = tip - sdir * behind * 1e-3
            P.cfg = {1: (q1e, C.CLOSED_PLAN), 2: (P.arm[2].home, C.OPEN)}
            P3, why = P.poses(2, pad3, sdir, C.OPEN, step=20, nmax=6)
            for k_, v_ in why.items():
                why_all["T1 " + k_] = why_all.get("T1 " + k_, 0) + v_
            for z3, R3, q3 in P3:
                qa, _, h = P.move(2, q3, pad3, pad3 - z3 * 0.10, R3, R3, C.OPEN)
                if h:
                    why_all["T2 " + h[:50]] = why_all.get("T2 " + h[:50], 0) + 1
                    continue
                P.cfg = {1: (q1e, C.OPEN), 2: (q3, C.CLOSED_PLAN)}
                h = P.path(1, q1e, q1r, C.OPEN)
                if h:
                    why_all["T3 " + h[:50]] = why_all.get("T3 " + h[:50], 0) + 1
                    continue
                P.cfg = {1: (q1r, C.OPEN), 2: (q3, C.CLOSED_PLAN)}
                for V, W in PULL_TO:
                    p4 = F.world(np.array([[C.UA, V, W]]) * 1e-3)[0]
                    R4 = C.held_R(C.unit(p4 - P0), R3)
                    q4, _, h = P.move(2, q3, pad3, p4, R3, R4, C.CLOSED_PLAN, step_mm=4.0)
                    if h:
                        why_all["T4 " + h[:50]] = why_all.get("T4 " + h[:50], 0) + 1
                        continue
                    cl = P.clearance({1: (q1e, C.CLOSED_PLAN), 2: (q3, C.OPEN)})
                    ok = {"behind_mm": behind, "P2_approach_local": np.round(F.local(F.O + z3)[0], 2).tolist(),
                          "pull_to_VW": [V, W], "q3": np.round(q3, 4).tolist(), "q3_approach": np.round(qa, 4).tolist(),
                          "q4": np.round(q4, 4).tolist(), "q1_push_end": row["P1"]["q"], "q1_retreat": row["P2"]["q"],
                          "q1_start": row["P1"]["q_start"], "handoff_clearance_mm": cl}
                    break
                if ok:
                    break
            if ok:
                break
        if ok:
            n_ok += 1
            r.update(ok=True, **ok)
        else:
            r.update(ok=False, fail=sorted(why_all.items(), key=lambda kv: -kv[1])[:4])
        out.append(r)
        print(r["base"], r["yaw_deg"], r.get("ok"), (r.get("handoff_clearance_mm") or {}).get("panda1_panda2") if r.get("ok") else r.get("fail"),
              round(time.time() - t0), "s", flush=True)
    C.RES.mkdir(parents=True, exist_ok=True)
    (C.RES / "placement.json").write_text(json.dumps(out, indent=1, default=str))
    print("DONE", sum(1 for r in out if r.get("ok")), "feasible of", len(out), round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
