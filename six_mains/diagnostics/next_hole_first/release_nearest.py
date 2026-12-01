r"""release_nearest.py - ANALYSIS ONLY (recorded states). Nearest string piece to the robot over time, with its arc
relative to a reference arc (the grip at the release).  args: frames.npz t0 t1 dt a_ref_from_A_m"""
import json, sys
from pathlib import Path
import mujoco, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa
import nhf_test as N  # noqa
from loop_access import load  # noqa
f, t0, t1, dt = sys.argv[1], *map(float, sys.argv[2:5])
a_ref = float(sys.argv[5]) if len(sys.argv) > 5 else None
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, N.OUT / "after_T01.pkl"); run.S.active = "A"
S = run.S; m, d = S.model, S.data
z = np.load(f); Q, T = z["qpos"], z["t"]
sg = [m.geom(f"string_g{i}").id for i in range(S.n)]
rob = [g for g in range(m.ngeom) if m.geom_bodyid[g] in S.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
ft = np.zeros(6)
for tt in np.arange(t0, t1 + 1e-9, dt):
    k = int(np.clip(np.searchsorted(T, tt), 0, len(T) - 1))
    d.qpos[:] = Q[k]; mujoco.mj_forward(m, d)
    pts, aA = run._rl_arcs(); pad = S.pad()
    ig = int(np.argmin(np.linalg.norm(pts - pad, axis=1)))
    best, who = 0.05, None
    for i, g in enumerate(sg):
        for r in rob:
            if np.linalg.norm(d.geom_xpos[r] - d.geom_xpos[g]) - m.geom_rbound[r] - m.geom_rbound[g] > best: continue
            dd = mujoco.mj_geomDistance(m, d, r, g, best, ft)
            if dd < best: best, who = dd, (i, m.body(m.geom_bodyid[r]).name)
    rel = None if who is None or a_ref is None else round((a_ref - (3.3 - 0.005 * who[0])) * 1000)
    print(json.dumps({"t": round(float(T[k]), 2), "gap_mm": round(best * 1000, 1), "piece": who, "arc_rel_ref_mm(+ toward N)": rel,
                      "pad_to_string_mm": round(float(np.linalg.norm(pts[ig] - pad)) * 1000, 1),
                      "nearest_string_arc_from_A_m": round(float(aA[ig]), 4), "fingers_mm": round(float(np.mean(d.qpos[S.arm.fadr])) * 1000, 2)}), flush=True)
