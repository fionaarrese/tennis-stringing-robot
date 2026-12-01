"""PLANNER ONLY: where the M08 main string really lies inside the bed (world x vs the clamp jaw centre) along the rail."""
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
pts = S.string_points("A")
arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]); arcA = arcB[-1] - arcB
a1, a2 = run.at_hole_from_A("M08-throat"), run.at_hole_from_A("M08-head")
sel = (arcA > a1) & (arcA < a2)
M8 = pts[sel]
qa = {n: m.jnt_qposadr[m.joint(f"tf7000_clampA_{n}").id] for n in ("rail", "cross", "lift")}
JB = [m.body(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]
sc = M6.N.scene_fc
for dep in (0.011, 0.020, 0.030):
    x8, y8 = sc._clamp_spot("M08-throat", dep)
    d.qpos[qa["rail"]], d.qpos[qa["cross"]], d.qpos[qa["lift"]] = x8, y8, 0.0
    mj.mj_kinematics(m, d)
    jc = (d.xpos[JB[0]] + d.xpos[JB[1]]) / 2
    i = int(np.argmin(np.abs(M8[:, 1] - jc[1])))
    print(f"depth {dep*1000:.0f} mm: jaw centre world {np.round(jc*1000,1)}, M08 string there {np.round(M8[i]*1000,1)}, "
          f"x offset string-jaw {1000*(M8[i][0]-jc[0]):+.2f} mm, z offset {1000*(M8[i][2]-jc[2]):+.2f} mm; jaw0 x {d.xpos[JB[0]][0]*1000:.1f} jaw1 x {d.xpos[JB[1]][0]*1000:.1f}")
