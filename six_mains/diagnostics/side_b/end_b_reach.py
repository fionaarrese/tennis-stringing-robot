r"""end_b_reach.py - PLANNER ONLY. Which part of the side-B string (M08-head -> end B) can the Panda grasp?
For every 25 mm of arc from M08-head: position, whether IK reaches a top-down or sideways grasp there (planner arm,
collision-free with solids), and the tray / floor / machine parts nearby."""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first"):
    sys.path.insert(0, str(p))
import m07_feasibility as F
from m07_feasibility import OPEN, unit
import m06_test as M6
from loop_access import load
mj = F.mujoco
run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
load(run, SIX / "checkpoints" / "m06" / "after_G3.pkl")
S, P = run.S, run.P
m, d = S.model, S.data
pts = S.string_points("A")
arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])   # pts[0] = end B (string_0)
L = arcB[-1]
arc = L - arcB                     # arc from end A
aH = run.at_hole_from_A("M08-head")
P.model.geom_pos[P.caps] = [0, 0, -5.0]; P.strings_on = 0
rows = []
for sB in np.arange(0.0, L - aH + 1e-9, 0.025):           # arc from M08-head toward end B
    a = aH + sB
    i = int(np.argmin(np.abs(arc - a)))
    p = pts[i]
    t = unit(pts[min(i + 2, len(pts) - 1)] - pts[max(i - 2, 0)])
    ok = None
    for roll in (0, 90, 270, 180, 45, 315):
        rot, n = run._rl_rot(t, roll)
        for sd in [S.q_cmd] + list(P.arm.seeds)[:6]:
            q, pe, ae = P.arm.solve(sd, p, rot, iters=300)
            if P.arm.good(pe, ae):
                h = P.collision(q, OPEN)
                if h is None:
                    ok = roll
                    break
        if ok is not None:
            break
    rows.append({"from_M08_head_mm": round(sB * 1000), "xyz": np.round(p, 3).tolist(), "grasp_roll": ok})
reach = [r["from_M08_head_mm"] for r in rows if r["grasp_roll"] is not None]
trays = sorted({m.geom(g).name for g in range(m.ngeom) if (m.geom(g).name or "").startswith("fc_")})
tpos = {n: np.round(d.geom_xpos[m.geom(n).id], 3).tolist() for n in trays}
out = {"side_B_string_mm": round((L - aH) * 1000, 1), "reachable_arcs_from_M08_head_mm": reach, "rows": rows, "tray_parts": tpos,
       "robot_base": list(M6.N.scene_fc.ROBOT_BASE)}
print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
for r in rows:
    print(r)
(HERE / "end_b_reach.json").write_text(json.dumps(out, indent=1))
