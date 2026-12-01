r"""m10_clamp_plan.py - PLANNER ONLY. At side_b_manual/after_S9E (M09 threaded, end B ~65 mm out of M09-throat, clamp B
closed on M09 11 mm inside the head, clamp A on M08 80 mm inside the head = the division): can clamp B travel to
M10-throat (FROM_WALL inside its inner end) - open, lower, across to M10, along the rail, raise - without touching
clamp A (two-rail model?), the racket, the string (real geoms), the Panda (as it stands)?
    .venv\Scripts\python.exe six_mains\experimental\side_b_manual\m10_clamp_plan.py [from_wall_mm] [checkpoint]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first"):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa: E402
import m06_test as M6  # noqa: E402
from loop_access import load  # noqa: E402

mj = F.mujoco
FW = float(sys.argv[1]) / 1000 if len(sys.argv) > 1 else 0.011
CK = sys.argv[2] if len(sys.argv) > 2 else "after_S9E.pkl"
KEY = sys.argv[3] if len(sys.argv) > 3 else "B"                 # the clamp that moves
HOLE = sys.argv[4] if len(sys.argv) > 4 else "M10-throat"
OTHER_AT = sys.argv[5] if len(sys.argv) > 5 else None           # "hole:from_wall_mm": the other clamp placed there first
OK = "A" if KEY == "B" else "B"
run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / CK)
S = run.S
m = S.model
d = mj.MjData(m)
d.qpos[:] = S.data.qpos
mj.mj_kinematics(m, d)
sc = M6.N.scene_fc
qa = {n: m.jnt_qposadr[m.joint(f"tf7000_clamp{KEY}_{n}").id] for n in ("rail", "cross", "lift", "jaw0", "jaw1")}
sc0 = M6.N.scene_fc
if OTHER_AT:
    oh, ow = OTHER_AT.split(":")
    ox, oy = sc0._clamp_spot(oh, float(ow) / 1000)
    d.qpos[m.jnt_qposadr[m.joint(f"tf7000_clamp{OK}_rail").id]] = ox
    d.qpos[m.jnt_qposadr[m.joint(f"tf7000_clamp{OK}_cross").id]] = oy
    d.qpos[m.jnt_qposadr[m.joint(f"tf7000_clamp{OK}_lift").id]] = 0.0
    mj.mj_kinematics(m, d)
G = {k: [g for g in range(m.ngeom) if f"clamp{k}" in m.body(m.geom_bodyid[g]).name and (m.geom_contype[g] | m.geom_conaffinity[g])] for k in "AB"}
RAC = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("racket_col") and (m.geom_contype[g] | m.geom_conaffinity[g])]
STR = sorted(S.string_geoms)
ROB = [g for g in range(m.ngeom) if m.geom_bodyid[g] in S.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
ft = np.zeros(6)


def dist(A, B, dmax=0.05):
    best, who = dmax, None
    for a in A:
        for b in B:
            if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best:
                continue
            v = mj.mj_geomDistance(m, d, a, b, best, ft)
            if v < best:
                best, who = v, (m.geom(a).name, m.geom(b).name)
    return round(best * 1000, 2), who


B0 = {n: float(d.qpos[qa[n]]) for n in ("rail", "cross", "lift")}
x, y = sc._clamp_spot(HOLE, FW)
LD = sc.LIFT_DOWN
path = ([("open+lower", B0["rail"], B0["cross"], LD * t) for t in np.linspace(0, 1, 5)] +
        [("across", B0["rail"], B0["cross"] + (y - B0["cross"]) * t, LD) for t in np.linspace(0, 1, 5)] +
        [("along the rail", B0["rail"] + (x - B0["rail"]) * t, y, LD) for t in np.linspace(0, 1, 61)] +
        [("raise at target", x, y, LD * (1 - t)) for t in np.linspace(0, 1, 7)])
rows = []
for ph, rr, cc, ll in path:
    d.qpos[qa["rail"]], d.qpos[qa["cross"]], d.qpos[qa["lift"]] = rr, cc, ll
    d.qpos[qa["jaw0"]] = d.qpos[qa["jaw1"]] = 0.0
    mj.mj_kinematics(m, d)
    rows.append({"phase": ph, "rail": round(rr, 4), "cross": round(cc, 4), "lift": round(ll, 4), "B_clampA": dist(G[KEY], G[OK]),
                 "B_racket": dist(G[KEY], RAC), "B_string": dist(G[KEY], STR), "B_robot": dist(G[KEY], ROB)})
summ = {k: min(rows, key=lambda r: r[k][0]) for k in ("B_clampA", "B_racket", "B_string", "B_robot")}
out = {"checkpoint": CK, "spot": [round(x, 4), round(y, 4)], "from_wall_mm": FW * 1000, "clamp_A": {n: round(float(d.qpos[m.jnt_qposadr[m.joint(f'tf7000_clampA_{n}').id]]), 4) for n in ("rail", "cross", "lift")},
       "min": {k: v[k] for k, v in summ.items()}, "where": {k: [v["phase"], v["rail"], v["cross"], v["lift"]] for k, v in summ.items()}}
print(json.dumps(out, indent=1, default=str))
(HERE / f"clamp_plan_{KEY}_{HOLE}_{round(FW * 1000)}mm{'_other_' + OTHER_AT.replace(':', '_') if OTHER_AT else ''}.json").write_text(json.dumps({"summary": out, "rows": rows}, indent=1, default=str))
