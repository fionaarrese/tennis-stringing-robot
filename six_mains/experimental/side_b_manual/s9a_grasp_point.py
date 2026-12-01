r"""s9a_grasp_point.py - PLANNER ONLY: re-run S9A's deterministic grasp search on side_b_manual/after_I1 and print the
grasp point (the string's natural rest point where S9A gripped it before moving it onto the axis)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa  (mj_step disabled)
import side_b_mains as X
from loop_access import load
run = X.SideBM09(str(X.OUT), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_I1.pkl")
F.mujoco.mj_forward(run.S.model, run.S.data)
run.set_side("B"); run.use("M09-head", "M09-throat"); run.S.active = "B"
p, rot, info = run._grasp_outside_head()
out = {"grasp_point_m": [float(v) for v in p], **{k: v for k, v in info.items() if k != "refused"}}
print(json.dumps(out, default=str))
(HERE / "s9a_grasp_point.json").write_text(json.dumps(out, indent=1, default=str))
