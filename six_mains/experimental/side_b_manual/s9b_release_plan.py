r"""s9b_release_plan.py - PLANNER ONLY. S9B try 1 stopped: after clamp B closed on end B, the open hand's straight 30 mm
lift touched tf7000_post_head_L (right finger). At side_b_manual/after_S9A (the Panda holds end B 22 mm outside
M09-head, hand tilted 14 deg, on the hole axis): the distance of every robot geom to the TF7000 posts / racket along
candidate release moves (open fingers): straight up; back out along the string, then up; up and away from the post.
    .venv\Scripts\python.exe six_mains\experimental\side_b_manual\s9b_release_plan.py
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
from m07_feasibility import OPEN, pdist, robot_geoms  # noqa: E402
import m06_test as M6  # noqa: E402
from loop_access import load  # noqa: E402

mj = F.mujoco
run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_S9A.pkl")
S, P = run.S, run.P
m = P.model
P.sync(S, [S.pad()])
P.model.geom_pos[P.caps] = [0, 0, -5.0]
P.strings_on = 0
ROB = robot_geoms(P)
POST = [g for g in range(m.ngeom) if "post" in (m.geom(g).name or "") and (m.geom_contype[g] | m.geom_conaffinity[g])]
RAC = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(("racket_col", "tf7000")) and (m.geom_contype[g] | m.geom_conaffinity[g])]
q0 = S.data.qpos[S.arm.qadr].copy()
rot = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
pad0 = S.pad().copy()
u = np.asarray(run.h["M09-head"]["dir"])
post_xyz = {m.geom(g).name: np.round(P.cdata.geom_xpos[g] * 1000, 1).tolist() for g in POST}
side = np.cross([0, 0, 1.0], u)
out = {"pad_mm": np.round(pad0 * 1000, 1).tolist(), "posts_mm": post_xyz, "now_open": {}, "candidates": {}}
for w in (OPEN, 0.0056, 0.010):
    out["now_open"][f"{w * 1000:.1f}"] = pdist(P, q0, w, ROB, POST)
cands = {"up30": [[0, 0, 0.03]], "back15_up30": [-u * 0.015, -u * 0.015 + [0, 0, 0.03]],
         "back25_up40": [-u * 0.025, -u * 0.025 + [0, 0, 0.04]]}
for sgn in (1, -1):
    cands[f"side{'+' if sgn > 0 else '-'}8_up30"] = [side * 0.008 * sgn, side * 0.008 * sgn + [0, 0, 0.03]]
for name, wps in cands.items():
    q, rows, ok = q0.copy(), [], True
    pts = [pad0]
    for w in wps:
        pts.append(pad0 + np.asarray(w))
    for a, b in zip(pts[:-1], pts[1:]):
        for t in np.linspace(0, 1, 7)[1:]:
            pp = a + (b - a) * t
            q2, pe, ae = P.arm.solve(q, pp, rot, iters=200)
            if not P.arm.good(pe, ae):
                ok = False
                rows.append({"pad_mm": np.round(pp * 1000, 1).tolist(), "ik": False})
                break
            q = q2
            rows.append({"pad_mm": np.round(pp * 1000, 1).tolist(), "post_mm": pdist(P, q, OPEN, ROB, POST)[0],
                         "solids": P.collision(q, OPEN)})
        if not ok:
            break
    out["candidates"][name] = {"ik_ok": ok, "min_post_mm": min((r.get("post_mm", 1e9) for r in rows), default=None),
                               "any_solid_hit": [r["solids"] for r in rows if r.get("solids")][:2], "rows": rows}
print(json.dumps({k: (v if k != "candidates" else {n: {kk: vv for kk, vv in c.items() if kk != "rows"} for n, c in v.items()})
                  for k, v in out.items()}, indent=1, default=str))
(HERE / "s9b_release_plan.json").write_text(json.dumps(out, indent=1, default=str))
