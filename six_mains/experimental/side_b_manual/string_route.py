r"""string_route.py - PLANNER ONLY: where the side-B string runs at side_b/after_X3 (every 50 mm from M08-head to end B):
position and the nearest solid (tray / TF7000 / racket / floor), and whether it passes under the tray."""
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
load(run, SIX / "checkpoints" / (sys.argv[1] if len(sys.argv) > 1 else "side_b") / (sys.argv[2] if len(sys.argv) > 2 else "after_X3.pkl"))
S = run.S; m = S.model; d = S.data
mj.mj_forward(m, d)
pts = S.string_points("A")
arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
L = arcB[-1]; aH = run.at_hole_from_A("M08-head")
strg = set(S.string_geoms)
G = [g for g in range(m.ngeom) if g not in strg and (m.geom_contype[g] | m.geom_conaffinity[g]) and m.geom_bodyid[g] not in S.robot]
probe = m.geom("string_g0").id
ft = np.zeros(6)
rows = []
for sB in np.arange(0, L - aH + 1e-9, 0.05):
    i = int(np.argmin(np.abs(arcB - (L - aH - sB))))
    p = pts[i]
    d2 = mj.MjData(m); d2.qpos[:] = d.qpos; mj.mj_kinematics(m, d2)
    d2.geom_xpos[probe] = p
    best, who = 0.2, None
    for g in G:
        if np.linalg.norm(d2.geom_xpos[g] - p) - m.geom_rbound[g] > best:
            continue
        v = mj.mj_geomDistance(m, d2, probe, g, best, ft)
        if v < best:
            best, who = v, m.geom(g).name
    rows.append({"from_M08_head_mm": round(sB * 1000), "xyz_mm": np.round(p * 1000).tolist(), "nearest": who, "gap_mm": round(best * 1000, 1)})
tray = [(m.geom(g).name, np.round(d.geom_xpos[g] * 1000).tolist(), np.round(m.geom_size[g] * 1000).tolist()) for g in G if "tray" in (m.geom(g).name or "")]
print(json.dumps({"tray_geoms": tray[:12]}, default=str))
for r in rows: print(json.dumps(r))
(HERE / f"string_route_{Path(sys.argv[2] if len(sys.argv) > 2 else 'after_X3').stem}.json").write_text(json.dumps({"tray": tray, "rows": rows}, indent=1, default=str))
