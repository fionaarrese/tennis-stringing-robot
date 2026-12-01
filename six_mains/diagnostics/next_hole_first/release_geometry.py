r"""release_geometry.py - ANALYSIS ONLY (recorded states; no physics). Where the tip leg (grip -> clamped end A in N)
lies relative to the hand during a transfer stroke and its release.
    .venv\Scripts\python.exe six_mains\diagnostics\next_hole_first\release_geometry.py <frames.npz> t0 t1 [dt]
Per sampled frame: grip arc from W, closest robot body to the tip leg (string beyond +-30 mm of the grip toward N),
and the first 120 mm of the tip leg in the hand frame (x along the pads, y, z = hand pointing; mm)."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa: E402,F401  (disables mj_step)
import nhf_test as N  # noqa: E402
from loop_access import load  # noqa: E402

f, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
dt = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, N.OUT / "after_T01.pkl")
run.S.active = "A"
S = run.S
m, d = S.model, S.data
z = np.load(f)
Q, T = z["qpos"], z["t"]
nstr = S.n
sg = [m.geom(f"string_g{i}").id for i in range(nstr)]
rob = [g for g in range(m.ngeom) if m.geom_bodyid[g] in S.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
out = []
ft = np.zeros(6)
for tt in np.arange(t0, t1 + 1e-9, dt):
    k = int(np.clip(np.searchsorted(T, tt), 0, len(T) - 1))
    d.qpos[:] = Q[k]
    mujoco.mj_forward(m, d)
    pts, aA = run._rl_arcs()
    aw, an = run.at_hole_from_A(run.RL_WORK), run.at_hole_from_A(run.RL_NEXT)
    pad = S.pad()
    R = d.site_xmat[S.arm.site].reshape(3, 3)
    ig = int(np.argmin(np.linalg.norm(pts - pad, axis=1)))
    a_g = aA[ig]
    dist_g = float(np.linalg.norm(pts[ig] - pad))
    # pieces: arc from A of piece i ~ 3.3 - 0.005 i (string_{n-1} is end A's tip)
    best, who = 0.05, None
    for i, g in enumerate(sg):
        a_i = 3.3 - 0.005 * i
        if not (an + 0.0 < a_i < a_g - 0.030):
            continue
        for r in rob:
            if np.linalg.norm(d.geom_xpos[r] - d.geom_xpos[g]) - m.geom_rbound[r] - m.geom_rbound[g] > best:
                continue
            dd = mujoco.mj_geomDistance(m, d, r, g, best, ft)
            if dd < best:
                best, who = dd, (round((a_g - a_i) * 1000), m.body(m.geom_bodyid[r]).name)
    leg = []
    for s_ in (10, 30, 60, 90, 120):
        j = int(np.argmin(np.abs(aA - (a_g - s_ / 1000))))
        leg.append([s_] + np.round(R.T @ (pts[j] - pad) * 1000, 1).tolist())
    wsg = [round((aA[j] - a_g) * 1000) for j in [int(np.argmin(np.abs(aA - (a_g + 0.03))))]]
    out.append({"t": round(float(T[k]), 2), "grip_from_W_mm": round((aw - a_g) * 1000, 1), "pad_to_string_mm": round(dist_g * 1000, 1),
                "loop_mm": round((aw - an) * 1000, 1), "hand_z_world": np.round(R[:, 2], 2).tolist(),
                "hand_x_world": np.round(R[:, 0], 2).tolist(),
                "tip_leg_min_gap_mm": round(best * 1000, 1), "who(mm beyond grip, body)": who,
                "tip_leg_in_hand_frame(s, x, y, z)": leg, "fingers_mm": round(float(np.mean(d.qpos[S.arm.fadr])) * 1000, 2)})
    print(json.dumps(out[-1]), flush=True)
