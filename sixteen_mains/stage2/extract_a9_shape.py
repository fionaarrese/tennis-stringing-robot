r"""
extract_a9_shape.py - reads run 10's state after step A9 (six_mains/checkpoints/run10_grip41_pull110/after_A9.pkl,
read only) and saves, for loop_test.py:
  * the string's centre line from 60 mm inside M08-throat, out through M08-throat, around the outside loop,
    to end A (held 41 mm behind the tip, tip 6 mm in front of M07-throat), tail first;
  * the robot's arm joints, hand rotation and grip point.
    .venv\Scripts\python.exe sixteen_mains\stage2\extract_a9_shape.py   -> stage2/results/a9_shape_run10.npz
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "six_mains"))
import six_run  # noqa: E402
from six_run import SixRun  # noqa: E402

INSIDE_M08 = 0.060
R = SixRun()
S, m, d = R.S, R.S.model, R.S.data
ex = S.load(six_run.CKPT / "run10_grip41_pull110" / "after_A9.pkl")
R.side = None
R.set_side(ex["side"])
pts = S.string_points("A")[::-1]                       # piece joints from end A (tip) towards end B
pts = np.vstack([S.tip(), pts])
cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
a8 = S.arc_from_A(R.h["M08-throat"]["entry"])[0]
L = a8 + R.h["M08-throat"]["length"] + INSIDE_M08
keep = pts[cum <= L + 1e-9]
grip = R.grip_point_arc()
q_arm = d.qpos[S.arm.qadr].copy() if hasattr(S.arm, "qadr") else None
np.savez(HERE / "results" / "a9_shape_run10.npz", path_tail_to_tip=keep[::-1], length=float(cum[len(keep) - 1]),
         grip_from_tip=float(grip), rot=d.site_xmat[S.arm.site].reshape(3, 3).copy(), pad=S.pad(), tip=S.tip())
print("length mm", round(cum[len(keep) - 1] * 1000, 1), "points", len(keep), "grip from tip mm", round(grip * 1000, 1),
      "pad", np.round(S.pad(), 4), "tip", np.round(S.tip(), 4), "tail", np.round(keep[-1], 4))
