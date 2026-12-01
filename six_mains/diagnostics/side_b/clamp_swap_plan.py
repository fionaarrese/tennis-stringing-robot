r"""clamp_swap_plan.py - PLANNER ONLY (kinematics on a copy of the state; no mj_step). Clamp-role exchange step X1:
clamp A (open) leaves M06, lowered under the strings, crosses to M08, runs along the rail to its spot near M08-throat,
rises around M08 and closes; then (X2) clamp B opens, lowers and parks. Each pose: clamp A / B geoms vs the racket,
the other clamp and the REAL string (string geoms, real radius) at the checkpoint's shape.
    .venv\Scripts\python.exe six_mains\diagnostics\side_b\clamp_swap_plan.py [depth_mm]
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first"):
    sys.path.insert(0, str(p))
import m07_feasibility as F
import m06_test as M6
from loop_access import load
mj = F.mujoco
run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
load(run, SIX / "checkpoints" / "m06" / "after_G3.pkl")
S = run.S
m = S.model
d = mj.MjData(m)
d.qpos[:] = S.data.qpos
sc = M6.N.scene_fc
arg = sys.argv[1] if len(sys.argv) > 1 else "11"
HOLE = "M08-head" if arg.startswith("h") else "M08-throat"
depth = float(arg.lstrip("h")) / 1000
x8, y8 = sc._clamp_spot(HOLE, depth)
qa = {k: {n: m.jnt_qposadr[m.joint(f"tf7000_clamp{k}_{n}").id] for n in ("rail", "cross", "lift", "jaw0", "jaw1")} for k in "AB"}
G = {k: [g for g in range(m.ngeom) if f"clamp{k}" in m.body(m.geom_bodyid[g]).name and (m.geom_contype[g] | m.geom_conaffinity[g])] for k in "AB"}
RAC = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("racket_col") and (m.geom_contype[g] | m.geom_conaffinity[g])]
STR = sorted(S.string_geoms)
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


def pose(k, rail, cross, lift, jaw=0.0):
    d.qpos[qa[k]["rail"]], d.qpos[qa[k]["cross"]], d.qpos[qa[k]["lift"]] = rail, cross, lift
    d.qpos[qa[k]["jaw0"]] = d.qpos[qa[k]["jaw1"]] = jaw
    mj.mj_kinematics(m, d)


A0 = {n: float(d.qpos[qa["A"][n]]) for n in ("rail", "cross", "lift")}
B0 = {n: float(d.qpos[qa["B"][n]]) for n in ("rail", "cross", "lift")}
LD = sc.LIFT_DOWN
# centre on the string as move_clamp(center_on_string=True) does: the M08 string point nearest the jaw centre
pose("A", x8, y8, LD)
JB = [m.body(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]
jc = (d.xpos[JB[0]] + d.xpos[JB[1]]) / 2
pts = S.string_points("A")
near = pts[int(np.argmin(np.linalg.norm(pts[:, :2] - jc[:2], axis=1)))]
jx = m.joint("tf7000_clampA_cross")
axis = d.xmat[m.jnt_bodyid[jx.id]].reshape(3, 3) @ m.jnt_axis[jx.id]
shift = float((near - jc)[:2] @ axis[:2])
SIGN = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
shift *= SIGN
y8c = y8 + shift
path = ([("A lower at M06", A0["rail"], A0["cross"], LD * t) for t in np.linspace(0, 1, 5)] +
        [("A across to M08", A0["rail"], A0["cross"] + (y8 - A0["cross"]) * t, LD) for t in np.linspace(0, 1, 9)] +
        [("A along the rail", A0["rail"] + (x8 - A0["rail"]) * t, y8, LD) for t in np.linspace(0, 1, 25)] +
        [("A centre on the string", x8, y8 + shift * t, LD) for t in np.linspace(0, 1, 5)] +
        [("A raise around M08", x8, y8c, LD * (1 - t)) for t in np.linspace(0, 1, 7)])
rows = []
for ph, r_, c_, l_ in path:
    pose("A", r_, c_, l_)
    rows.append({"phase": ph, "rail": round(r_, 4), "cross": round(c_, 4), "lift": round(l_, 4),
                 "A_racket": dist(G["A"], RAC), "A_string": dist(G["A"], STR), "A_clampB": dist(G["A"], G["B"])})
pose("A", x8, y8c, 0.0, 0.0015)
closed = {"A_racket": dist(G["A"], RAC), "A_string": dist(G["A"], STR), "A_clampB": dist(G["A"], G["B"])}
# X2: clamp B opens, lowers, parks along its rail toward the head (out of the way), A closed on M08
pose("B", B0["rail"], B0["cross"], B0["lift"], 0.0)
x2 = []
for ph, r_, c_, l_ in ([("B lower", B0["rail"], B0["cross"], LD * t) for t in np.linspace(0, 1, 5)]):
    pose("B", r_, c_, l_)
    x2.append({"phase": ph, "lift": round(l_, 4), "B_racket": dist(G["B"], RAC), "B_string": dist(G["B"], STR), "B_clampA": dist(G["B"], G["A"])})
summ = {"spot": f"{HOLE} +{depth * 1000:.0f} mm", "spot_rail_cross": [round(x8, 4), round(y8, 4)], "centre_shift_mm": round(shift * 1000, 2), "clamp_A_now": A0, "clamp_B_now": B0,
        "X1_min": {k: min(rr[k][0] for rr in rows) for k in ("A_racket", "A_string", "A_clampB")},
        "X1_worst": {k: min(rows, key=lambda rr: rr[k][0]) for k in ("A_racket", "A_string")},
        "A_closed_on_M08": closed,
        "X2_min": {k: min(rr[k][0] for rr in x2) for k in ("B_racket", "B_string", "B_clampA")}}
print(json.dumps(summ, indent=1, default=str))
(HERE / f"clamp_swap_plan_{arg}mm.json").write_text(json.dumps({"summary": summ, "X1": rows, "X2": x2}, indent=1, default=str))
