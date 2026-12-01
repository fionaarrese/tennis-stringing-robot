r"""single_stroke_check.py - PLANNER ONLY. Follow-up of single_stroke_plan.py for its best families: the stroke at
the shortest workable grip lead, checked at 1 mm steps on one continuous IK chain, with
  - the robot's clearance to the racket, the TF7000 (supports, clamp A, clamp B), the residual loop and other string,
  - the FREE STRING itself (entry -> pad along the path, real radius 0.625 mm) vs the racket / TF7000 / clamps and the
    residual loop / other string (single_stroke_plan checked only the robot),
  - which side the path bends to (toward the racket centre or not), the bend radius and turn, and the buckling load of
    the free span (fixed in the fingers, guided by the hole: 2.05 pi^2 EI / L^2).
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\single_stroke_check.py [m06_long|m06]
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
sys.path.insert(0, str(HERE.parent / "next_hole_first"))
sys.path.insert(0, str(HERE))
if len(sys.argv) < 2:
    sys.argv.append("m06_long")
import single_stroke_plan as SP  # noqa: E402  (loads the checkpoint; its search runs only under __main__)
from m07_feasibility import CLOSED_PLAN, unit, pdist, p_clamp_geoms, robot_geoms  # noqa: E402

mj, run, S, P, M6, V = SP.mj, SP.run, SP.S, SP.P, SP.M6, SP.V
T0 = time.time()
m = P.model
E5, ax = SP.E5, SP.ax_out
RAC = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("racket_col") and (m.geom_contype[g] | m.geom_conaffinity[g])]
TF = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("tf7000") and "clamp" not in m.body(m.geom_bodyid[g]).name
      and (m.geom_contype[g] | m.geom_conaffinity[g])]
CA, CB, ROB = p_clamp_geoms(P, "A"), p_clamp_geoms(P, "B"), robot_geoms(P)
pts, aA = run._rl_arcs()
o = run._old()
lo, hi = o[5], o[6]
a6t = run.at_hole_from_A("M06-throat")
keep = aA > a6t + 0.020
isres = (aA >= lo - 0.003) & (aA <= hi + 0.003)
RES, OTH = pts[keep & isres], pts[keep & ~isres]
centre_side = unit(M6.rot_dir(ax, -10, 0) - ax)        # negative yaw = toward the racket centre (natural_loop_study)
PROBE = int(P.caps[-1])
R_PLAN = float(m.geom_size[PROBE][0])
R_STR = 0.000625
d0 = json.loads((HERE / f"single_stroke_plan_{SP.CKD}.json").read_text())
rows = {(r["yaw"], r["pitch"], r["R"], r["phi"]): r for r in d0["rows"]}
CANDS = [(-8, 0, 160.0, 0), (-10, 0, 160.0, 0), (-4, 0, 100.0, 0), (-6, 0, 100.0, 0), (-8, 0, 100.0, 0), (0, 0, 60.0, 0),
         (8, 0, None, None), (6, 0, None, None), (0, 0, 60.0, 180), (-6, 0, 60.0, 180), (-8, 0, 100.0, 45), (-6, 0, 100.0, 45)]


def seg_dist(P0, P1, Q):
    d = P1 - P0
    t = np.clip(((Q - P0) @ d) / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(Q - (P0 + np.outer(t, d)), axis=1)


def string_clear(cfun, s_pad):
    """Free string from the entry (s = 0.5 mm) to the pad: REAL clearance (mm) to the racket / TF7000 / clamps
    (probe capsule distance + planner radius - real radius) and real string-string gaps to the residual loop / other
    string (centre distance - 2 x 0.625 mm)."""
    ss = np.arange(0.5, s_pad + 1e-9, 1.0)
    P_ = [cfun(s)[0] for s in ss]
    best = {"racket": 0.05, "TF7000": 0.05, "clamps": 0.05}
    sbest = {"residual_loop": 1.0, "other_string": 1.0}
    who = {}
    ft = np.zeros(6)
    pos0, quat0, size0 = m.geom_pos[PROBE].copy(), m.geom_quat[PROBE].copy(), m.geom_size[PROBE].copy()
    cd = P.cdata
    cd.qpos[:] = P.template
    for k in range(len(P_) - 1):
        a, b = P_[k], P_[k + 1]
        m.geom_pos[PROBE] = (a + b) / 2
        q = np.zeros(4)
        mj.mju_quatZ2Vec(q, unit(b - a))
        m.geom_quat[PROBE] = q
        m.geom_size[PROBE][1] = np.linalg.norm(b - a) / 2
        mj.mj_kinematics(m, cd)
        for nm, grp in (("racket", RAC), ("TF7000", TF), ("clamps", CA + CB)):
            for g in grp:
                if np.linalg.norm(cd.geom_xpos[g] - cd.geom_xpos[PROBE]) - m.geom_rbound[g] - m.geom_rbound[PROBE] > best[nm]:
                    continue
                v = mj.mj_geomDistance(m, cd, PROBE, g, best[nm], ft)
                if v < best[nm]:
                    best[nm], who[nm] = v, (m.geom(g).name, round(float(ss[k]), 1))
        for nm, Q in (("residual_loop", RES), ("other_string", OTH)):
            if len(Q):
                v = float(seg_dist(a, b, Q).min())
                if v < sbest[nm]:
                    sbest[nm], who[nm] = v, round(float(ss[k]), 1)
    m.geom_pos[PROBE], m.geom_quat[PROBE], m.geom_size[PROBE] = pos0, quat0, size0
    out = {nm: {"real_mm": round((v + R_PLAN - R_STR) * 1000, 2), "at": who.get(nm)} for nm, v in best.items()}
    out.update({nm: {"real_mm": round((v - 2 * R_STR) * 1000, 2), "at_s_mm": who.get(nm)} for nm, v in sbest.items()})
    return out


def stroke(cfun, roll, L):
    """Pad from s = L + 6 down to L - 38.7 mm, 1 mm steps, one IK chain from the start pose."""
    ss = np.arange(L + SP.PRE, L - SP.TARGET - 1e-9, -1.0)
    p, t = cfun(ss[0])
    rot, _ = run._rl_rot(-t, roll)
    q = None
    for sd in SP.SEEDS:
        qq, pe, ae = P.arm.solve(sd, p, rot, iters=300)
        if P.arm.good(pe, ae) and not SP.solids(qq):
            q = qq
            break
    if q is None:
        return {"ok": False, "why": "no start pose"}
    qs, mx = [q], 0.0
    for s in ss[1:]:
        p, t = cfun(s)
        rot, _ = run._rl_rot(-t, roll)
        q2, pe, ae = P.arm.solve(qs[-1], p, rot, iters=200)
        if not P.arm.good(pe, ae) or np.max(np.abs(q2 - qs[-1])) > 0.15:
            return {"ok": False, "why": f"IK / joint jump at pad {s:.0f} mm", "depth_mm": round(L - s - 1, 1)}
        h = SP.solids(q2)
        if h:
            return {"ok": False, "why": f"{h} at pad {s:.0f} mm", "depth_mm": round(L - s - 1, 1)}
        mx = max(mx, float(np.max(np.abs(q2 - qs[-1]))))
        qs.append(q2)
    sub = qs[::3] + [qs[-1]]
    m.geom_pos[P.caps] = [0, 0, -5.0]
    P.strings_on = 0
    cl = {nm: min(pdist(P, q, CLOSED_PLAN, ROB, grp)[0] for q in sub) for nm, grp in
          (("racket", RAC), ("TF7000_supports", TF), ("clamp_A", CA), ("clamp_B", CB))}
    go, gx, _ = run._g4_gaps(sub, CLOSED_PLAN, SP.skip)
    sc_start, sc_end = string_clear(cfun, ss[0]), string_clear(cfun, ss[-1])
    st = {k: min(sc_start[k]["real_mm"], sc_end[k]["real_mm"]) for k in sc_start}
    return {"ok": True, "pad_from_to_mm": [float(ss[0]), float(ss[-1])], "max_joint_step_rad": round(mx, 3),
            "robot_min_mm": {**{k: round(v * 1000, 1) if v < 1 else v for k, v in cl.items()},
                             "residual_loop_planner": round(go * 1000, 1), "other_string_planner": round(gx * 1000, 1)},
            "free_string_real_mm": st, "free_string_detail_start": sc_start, "free_string_detail_end": sc_end,
            "buckling_load_start_N": round(2.046 * math.pi ** 2 * SP.EI / (ss[0] / 1000) ** 2, 2),
            "buckling_load_end_N": round(2.046 * math.pi ** 2 * SP.EI / (ss[-1] / 1000) ** 2, 2), "qs": qs}


OUT = {"checkpoint": SP.CKD, "probe_planner_radius_mm": R_PLAN * 1000, "cands": []}
for key in CANDS:
    r = rows.get(key)
    if r is None or not r["best"].get("valid_run_mm"):
        continue
    b = r["best"]
    yaw, pitch, R, phi = key
    u = M6.rot_dir(ax, yaw, pitch)
    cfun = SP.path(u, R, phi)
    e1 = unit(np.cross(u, [0, 0, 1.0]))
    e2 = np.cross(e1, u)
    side = None
    if R is not None:
        n = math.cos(math.radians(phi)) * e1 + math.sin(math.radians(phi)) * e2
        side = {"toward_centre": round(float(n @ centre_side), 2), "up": round(float(n[2]), 2)}
    a = b["valid_run_mm"][0]
    Lmin = math.ceil(a + SP.TARGET + 1.0)
    res = {"yaw": yaw, "pitch": pitch, "R_mm": R, "phi": phi, "roll": b["roll"], "bend_side": side,
           "search_valid_run_mm": b["valid_run_mm"], "strokes": []}
    for L in (Lmin, Lmin + 6, Lmin + 12):
        if L + SP.PRE > b["valid_run_mm"][1]:
            continue
        st = stroke(cfun, b["roll"], L)
        st.pop("qs", None)
        st["lead_mm"] = L
        if R is not None:
            st["turn_at_start_deg"] = round(math.degrees((L + SP.PRE) / R), 1)
        res["strokes"].append(st)
        print(json.dumps({k: v for k, v in res.items() if k != "strokes"}),
              json.dumps({k: v for k, v in st.items() if not k.startswith("free_string_detail")}, default=float),
              f"t={time.time() - T0:.0f}s", flush=True)
    OUT["cands"].append(res)
    (HERE / f"single_stroke_check_{SP.CKD}.json").write_text(json.dumps(OUT, indent=1, default=float))
print("wall", round(time.time() - T0))
