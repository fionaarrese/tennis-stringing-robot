r"""g5_m06leg_check.py - PLANNER ONLY. After G5a try 1 (finger pressed 1.34 N on the M06 leg of the U loop): do the
G5 push poses (roll 0, yaw toward the centre, pad 21 -> 7 mm out of M05-throat) keep the fingers off the string
leaving M06-throat, 12.6 mm to the side? The leg's first 25 mm is modelled straight out of the hole and bent down
at 0 / 30 / 60 / 90 deg from the exit; robot real geometry vs that leg (string surface, capsule radius removed).
"""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent / "m07_feasibility")); sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F
from m07_feasibility import CLOSED_PLAN, OPEN, unit
import nhf_test as N
import reserve_loop as RL
from loop_access import load
mj = F.mujoco
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / "m06" / "after_G4c.pkl")
S, P = run.S, run.P
m, cd = P.model, P.cdata
ROB = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
CAP_R = float(m.geom_size[P.caps[0]][0])
h5, h6 = run._rl_h("M05-throat"), run._rl_h("M06-throat")
E5, E6 = np.asarray(h5["entry"]), np.asarray(h6["entry"])
o6 = -np.asarray(h6["dir"])
def rot_dir(t, yaw, pitch):
    a = math.radians(yaw); c, s = math.cos(a), math.sin(a)
    t1 = np.array([c*t[0]-s*t[1], s*t[0]+c*t[1], t[2]]); side = unit(np.cross(t1, [0, 0, 1.0])); b = math.radians(pitch)
    return unit(t1*math.cos(b) + np.cross(side, t1)*math.sin(b))
def leg(bend):
    pts = [E6]
    d = o6.copy()
    for k in range(1, 26):
        if k > 2:                                 # straight 2 mm out of the bore, then turns down to `bend` deg
            ang = math.radians(min(bend, bend * (k - 2) / 8))
            d = unit(o6 * math.cos(ang) + np.array([0, 0, -1.0]) * math.sin(ang))
        pts.append(pts[-1] + d * 0.001)
    return np.array(pts)
def place(poly):
    m.geom_pos[P.caps] = [0, 0, -5.0]; caps = []
    for i in range(0, len(poly) - 2, 2):
        g = int(P.caps[len(caps)]); a, b = poly[i], poly[i + 2]
        m.geom_pos[g] = (a + b) / 2; q = np.zeros(4); mj.mju_quatZ2Vec(q, unit(b - a)); m.geom_quat[g] = q
        m.geom_size[g][1] = np.linalg.norm(b - a) / 2
        caps.append(g)
    return caps
size0 = m.geom_size[P.caps].copy()
def gap(q, caps, finger):
    cd.qpos[:] = P.template; cd.qpos[P.arm.qadr] = q; cd.qpos[P.arm.fadr] = finger; mj.mj_kinematics(m, cd)
    best, who, ft = 0.05, None, np.zeros(6)
    for a in ROB:
        for b in caps:
            d = mj.mj_geomDistance(m, cd, a, b, best, ft)
            if d < best: best, who = d, m.body(m.geom_bodyid[a]).name
    return best + CAP_R - 0.000625, who            # real surface gap to a 0.625 mm string
q0 = S.q_cmd.copy(); seeds = [q0] + list(P.arm.seeds)[:6]
R = []
for yaw in (-6, -8, -10, -12):
    u = rot_dir(-np.asarray(h5["dir"]), yaw, 0.0); rot, n = run._rl_rot(-u, 0)
    qs, qq = [], None
    for pad in np.arange(0.021, 0.0069, -0.002):
        p = E5 + u * pad
        for sd in ([qq] if qq is not None else seeds):
            q, pe, ae = P.arm.solve(sd, p, rot, iters=300)
            if P.arm.good(pe, ae): break
        else:
            q = None
        if q is None: break
        qs.append((round(pad * 1000), q)); qq = q
    row = {"yaw": yaw}
    for bend in (0, 30, 60, 90):
        caps = place(leg(bend))
        g = [(pd, *gap(q, caps, CLOSED_PLAN)) for pd, q in qs]
        go = [(pd, *gap(q, caps, OPEN)) for pd, q in qs]
        row[f"bend{bend}"] = {"closed_min_mm": round(min(x[1] for x in g) * 1000, 1), "open_min_mm": round(min(x[1] for x in go) * 1000, 1),
                              "by": min(g, key=lambda x: x[1])[2], "per_pad_closed_mm": {x[0]: round(x[1] * 1000, 1) for x in g}}
    m.geom_size[P.caps] = size0
    R.append(row); print(json.dumps(row), flush=True)
(HERE / "g5_m06leg_check.json").write_text(json.dumps(R, indent=1))
