r"""jaw_check.py - PLANNER ONLY. At side_b_m10/after_T10N: where does end B's string run through clamp A's open jaws
(height and sideways offset vs the jaw boxes, along the 6 mm jaw length)? Can the jaws close on it?"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE, SIX / "experimental" / "side_b_manual"):
    sys.path.insert(0, str(p))
import m07_feasibility as F
import m10_tilt_run as R
from tf7000 import JAW
from loop_access import load
run = R.M10Tilt(str(R.LOAD), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_m10" / "after_T10N.pkl")
S = run.S; m, d = S.model, S.data
F.mujoco.mj_forward(m, d); run.set_side("B"); S.active = "A"
u = np.asarray(run.h["M10-throat"]["dir"])
side = np.cross(u, [0, 0, 1.0]); side /= np.linalg.norm(side)
j0, j1 = (d.geom_xpos[m.geom(f"tf7000_clampA_jaw{k}").id].copy() for k in (0, 1))
jc = (j0 + j1) / 2
pts = S.string_points("A")[:20]
rows = []
for i, p in enumerate(pts):
    a = float((p - jc) @ u)
    if abs(a) <= JAW[1] + 0.004:
        rows.append({"piece_pt": i, "along_mm": round(a * 1000, 1), "up_mm": round(float(p[2] - jc[2]) * 1000, 2),
                     "side_mm": round(float((p - jc) @ side) * 1000, 2)})
out = {"jaw_centre_mm": np.round(jc * 1000, 2).tolist(), "jaw_half_height_mm": JAW[2] * 1000,
       "jaw_inner_faces_gap_mm": round(float(abs((j0 - j1) @ side)) * 1000 - 2 * JAW[0] * 1000, 2),
       "string_in_jaw_zone": rows, "tip_mm": np.round(pts[0] * 1000, 1).tolist(),
       "string_bottom_lowest_vs_jaw_bottom_mm": round(min(r["up_mm"] for r in rows) - 0.625 + JAW[2] * 1000, 2) if rows else None,
       "lift_qpos": float(d.qpos[m.jnt_qposadr[m.joint("tf7000_clampA_lift").id]])}
print(json.dumps(out, indent=1))
