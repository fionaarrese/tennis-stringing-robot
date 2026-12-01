r"""escape_probe.py - PLANNER ONLY. From the hand pose at after_T10B_branch1 (holding end B): which straight moves
(fixed orientation, 2 mm samples, up to 40 mm) are collision-free with closed fingers?"""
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
S, P = run.S, run.P
F.mujoco.mj_forward(S.model, S.data)
q0 = S.q_cmd.copy(); p0 = S.pad().copy(); R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
P.model.geom_pos[P.caps] = [0, 0, -5.0]; P.strings_on = 0
dirs = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1],
        "hand_back(-z_hand)": -R0[:, 2], "hand_x+": R0[:, 0], "hand_x-": -R0[:, 0], "hand_y+": R0[:, 1], "hand_y-": R0[:, 1] * -1}
for a in (30, 60):
    for b in (-30, 30):
        v = np.array([0, 0, 1.0]) * np.cos(np.radians(a)) + np.array([np.sin(np.radians(b)), np.cos(np.radians(b)) * 0, 0]) 
dirs.update({"up+x": [0.7, 0, 0.7], "up-x": [-0.7, 0, 0.7], "up+y": [0, 0.7, 0.7], "up-y": [0, -0.7, 0.7]})
print("pad", np.round(p0 * 1000, 1).tolist(), "hand z axis", np.round(R0[:, 2], 3).tolist(), "x", np.round(R0[:, 0], 3).tolist())
for k, v in dirs.items():
    v = np.asarray(v, float); v /= np.linalg.norm(v)
    q, free, hit = q0, 0.0, None
    for s in np.arange(0.002, 0.0401, 0.002):
        q2, pe, ae = P.arm.solve(q, p0 + v * s, R0, iters=300)
        if not P.arm.good(pe, ae): hit = "IK"; break
        h = P.collision(q2, R.CLOSED_PLAN)
        if h: hit = h; break
        free, q = s, q2
    print(f"{k:22s} free {free * 1000:5.1f} mm  {hit or ''}")
