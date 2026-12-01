r"""g5a_fail_shape.py - PLANNER ONLY. G5a try 1 (2026-11-24) stopped: right finger pressed 1.34 N on the tail (U loop
M06-throat -> grip) while lowering in front of M05-throat. Loads after_G4c, replays the last recorded qpos of run
_m06g4b, and reports where the tail lies relative to the hand / M05 entry line (string-plane coordinates).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F  # noqa: E402
import m06_test as M6  # noqa: E402
from loop_access import load  # noqa: E402

run = M6.M06Run(str(M6.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / "m06" / "after_G4c.pkl")
S = run.S
rec = np.load(HERE.parents[1] / "results" / ((sys.argv[1] if len(sys.argv) > 1 else "six_recording_m06g4b.npz")))
q, t = rec["qpos"], rec["t"]
out = {}
for label, idx in (("after_G4c", None), ("last_frame", -1), ("2s_before", int(np.searchsorted(t, t[-1] - 2.0)))):
    if idx is not None:
        S.data.qpos[:] = q[idx]
        F.mujoco.mj_forward(S.model, S.data)
    pts, aA = run._rl_arcs()
    a6t = run.at_hole_from_A("M06-throat")
    e5, e6 = np.asarray(run._rl_h("M05-throat")["entry"]), np.asarray(run._rl_h("M06-throat")["entry"])
    tail = pts[aA < a6t]
    pad = S.pad()
    lf = S.data.xpos[S.model.body("left_finger").id]
    rf = S.data.xpos[S.model.body("right_finger").id]
    rel = lambda p: np.round((p - e5) * 1000, 1).tolist()   # noqa: E731
    d_rf = np.linalg.norm(tail - rf, axis=1)
    out[label] = {"t": None if idx is None else float(t[idx]), "pad_rel_M05_entry_mm": rel(pad),
                  "right_finger_rel_mm": rel(rf), "left_finger_rel_mm": rel(lf), "M06_entry_rel_mm": rel(e6),
                  "tail_every_20mm_rel": [rel(p) for p in tail[::-4]],
                  "tail_nearest_to_right_finger_mm": round(float(d_rf.min()) * 1000, 1),
                  "its_arc_from_A_mm": round(float(aA[aA < a6t][int(np.argmin(d_rf))]) * 1000, 1),
                  "tail_len_mm": round(a6t * 1000, 1), "grip_from_tip_mm": round(run.grip_point_arc() * 1000, 1)}
print(json.dumps(out, indent=1))
(HERE / "g5a_fail_shape.json").write_text(json.dumps(out, indent=1))
