r"""side_b_status.py - PLANNER ONLY: side-B string budget at a checkpoint: arc from end B to each side-B hole (outer
ends), head link M08-head -> M09-head, tail beyond the last hole, clamp joints."""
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
ck = sys.argv[1] if len(sys.argv) > 1 else "side_b_manual/after_S9E.pkl"
run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
load(run, SIX / "checkpoints" / ck)
S = run.S; m, d = S.model, S.data
mj.mj_forward(m, d)
pts = S.string_points("A")
arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
def at(h):
    hh = run._rl_h(h); c = (np.asarray(hh["entry"]) + np.asarray(hh["exit"])) / 2
    dd = np.linalg.norm(pts - c, axis=1); i = int(np.argmin(dd))
    return (round(float(arcB[i]) * 1000, 1) if dd[i] < 0.003 else None)
holes = ["M08-head", "M09-head", "M09-throat", "M10-throat", "M10-head", "M11-head", "M11-throat"]
a = {h: at(h) for h in holes}
cj = {f"{k}_{n}": round(float(d.qpos[m.jnt_qposadr[m.joint(f'tf7000_clamp{k}_{n}').id]]), 4) for k in "AB" for n in ("rail", "cross", "lift")}
out = {"checkpoint": ck, "t": round(float(d.time), 2), "arc_from_end_B_mm": a, "clamps": cj,
       "head_link_M08_M09_mm": round(a["M08-head"] - a["M09-head"], 1) if a["M08-head"] and a["M09-head"] else None,
       "tail_end_B_to_last_hole_mm": min(v for v in a.values() if v is not None), "end_B_mm": np.round(pts[0] * 1000, 1).tolist()}
print(json.dumps(out, indent=1))
