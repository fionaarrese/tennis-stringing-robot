r"""lip_probe.py - PLANNER ONLY. Where are string piece 63 and tf7000_lip_throat_L at after_T10B_branch1; the tail's
shape from M09-throat to the fingers; distance M09-throat exit -> T10M via / start pose."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE, SIX / "experimental" / "side_b_manual"):
    sys.path.insert(0, str(p))
import m07_feasibility as F
import m10_tilt_run as R
from loop_access import load
run = R.M10Tilt(str(R.LOAD), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_T10B_branch1.pkl")
S = run.S; m, d = S.model, S.data
F.mujoco.mj_forward(m, d); run.set_side("B"); run.use("M10-throat", "M10-head")
g = m.geom("tf7000_lip_throat_L").id
pts = S.string_points("A")
lead = run.grip_point_arc()
pre = run._pad_for(-R.PRE, lead)
h9 = run.h["M09-throat"]
out = {"lip_pos_mm": np.round(d.geom_xpos[g] * 1000, 1).tolist(), "lip_size_mm": np.round(m.geom_size[g] * 1000, 1).tolist(),
       "lip_type": int(m.geom_type[g]),
       "piece63_mm": np.round(pts[63] * 1000, 1).tolist(), "pieces_40_80_z_mm": [round(float(pts[i][2]) * 1000, 1) for i in range(40, 81, 5)],
       "pieces_0_50_mm": [np.round(pts[i] * 1000, 1).tolist() for i in range(0, 51, 10)],
       "M09_throat_entry_exit_mm": [np.round(np.asarray(h9["entry"]) * 1000, 1).tolist(), np.round(np.asarray(h9["exit"]) * 1000, 1).tolist()],
       "pad_mm": np.round(S.pad() * 1000, 1).tolist(), "pre_mm": np.round(pre * 1000, 1).tolist(),
       "M10_entry_mm": np.round(np.asarray(run.h["M10-throat"]["entry"]) * 1000, 1).tolist()}
print(json.dumps(out, indent=1))
