r"""u_loop_baseline.py - PLANNER ONLY. Baseline for Option 1 (longer U loop): the 262 mm tail's shape and its load on
the grip (a) at after_G5a (held 6 mm before M05-throat) and (b) at the last frame before the G5b try-1 release
(recording six_recording_m06g5.npz, qpos only: forces from mj_forward at zero velocity).
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\u_loop_baseline.py [ckpt_dir after_X.pkl recording.npz]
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

ck_dir = sys.argv[1] if len(sys.argv) > 1 else "m06"
ck = sys.argv[2] if len(sys.argv) > 2 else "after_G5a.pkl"
rec_name = sys.argv[3] if len(sys.argv) > 3 else "six_recording_m06g5.npz"
run = M6.M06Run(str(M6.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / ck_dir / ck)
S = run.S
out = {"checkpoint": f"{ck_dir}/{ck}", "held": run.tail_shape()}
if rec_name != "-":
    rec = np.load(HERE.parents[1] / "results" / rec_name)
    q, t, mt, mx = rec["qpos"], rec["t"], rec["marks_t"], rec["marks_text"]
    rel = [float(a) for a, b in zip(mt, mx) if "release after stroke 1" in str(b)] or [1170.37]   # monitor: release began 1170.37-1170.47
    if rel:
        i = max(0, int(np.searchsorted(t, rel[0])) - 1)
        S.data.qpos[:] = q[i]
        S.data.qvel[:] = 0
        F.mujoco.mj_forward(S.model, S.data)
        out["before_release_stroke1"] = {"t": float(t[i]), **run.tail_shape(), "tip_depth_mm": round(run.m05_depth() * 1000, 1)}
print(json.dumps(out, indent=1))
(HERE / f"u_loop_baseline_{ck_dir}_{Path(ck).stem}.json").write_text(json.dumps(out, indent=1))
