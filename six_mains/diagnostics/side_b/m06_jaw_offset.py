"""PLANNER ONLY: the M06 string inside clamp A's jaws at after_G3 - its x / z offset from the jaw centre and the
gap to each OPEN jaw (does lowering the open clamp drag it?)."""
import sys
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
S = run.S; m = S.model
d = mj.MjData(m); d.qpos[:] = S.data.qpos
qa = {n: m.jnt_qposadr[m.joint(f"tf7000_clampA_{n}").id] for n in ("jaw0", "jaw1", "cross")}
d.qpos[qa["jaw0"]] = d.qpos[qa["jaw1"]] = 0.0
mj.mj_kinematics(m, d)
JB = [m.body(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]
JG = [m.geom(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]
jc = (d.xpos[JB[0]] + d.xpos[JB[1]]) / 2
pts = S.string_points("A")
i = int(np.argmin(np.linalg.norm(pts[:, :2] - jc[:2], axis=1)))
ft = np.zeros(6)
gaps = {}
for k, g in enumerate(JG):
    best = 1.0
    for sg in S.string_geoms:
        if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[sg]) > 0.03:
            continue
        best = min(best, mj.mj_geomDistance(m, d, g, sg, 0.05, ft))
    gaps[f"jaw{k}_open_gap_mm"] = round(best * 1000, 2)
jx = m.joint("tf7000_clampA_cross")
axis = d.xmat[m.jnt_bodyid[jx.id]].reshape(3, 3) @ m.jnt_axis[jx.id]
print({"jaw_centre_mm": np.round(jc * 1000, 1).tolist(), "string_there_mm": np.round(pts[i] * 1000, 1).tolist(),
       "offset_along_cross_mm": round(float((pts[i] - jc)[:2] @ axis[:2]) * 1000, 2), "z_offset_mm": round(float(pts[i][2] - jc[2]) * 1000, 2),
       **gaps, "piece": i})
