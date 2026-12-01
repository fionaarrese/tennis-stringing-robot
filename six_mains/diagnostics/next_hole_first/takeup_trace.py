r"""takeup_trace.py - ANALYSIS ONLY (recorded states; no physics). Old-loop length / slack / bulge and the deepest
string-frame penetration (piece, geom, arc from M07-throat) over a recording window.
    .venv\Scripts\python.exe six_mains\diagnostics\next_hole_first\takeup_trace.py <recording.npz> t0 t1 [dt]"""
import json, sys
from pathlib import Path
import mujoco, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa  (disables mj_step)
import nhf_test as N
from loop_access import load
f, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); dt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / "nhf_transfer" / "after_T06.pkl"); run.S.active = "A"
S = run.S; m, d = S.model, S.data
z = np.load(f); Q, T = z["qpos"], z["t"]
sg = {m.geom(f"string_g{i}").id: i for i in range(S.n)}
rac = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "racket"}
for tt in np.arange(t0, t1 + 1e-9, dt):
    k = int(np.clip(np.searchsorted(T, tt), 0, len(T) - 1)); d.qpos[:] = Q[k]; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    me = run.rl_metrics(); a07 = run.at_hole_from_A("M07-throat")
    deep = (0, None)
    for c in d.contact[:d.ncon]:
        for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if g1 in sg and g2 in rac and -c.dist > deep[0]:
                deep = (-c.dist, (sg[g1], m.geom(g2).name, round((3.3 - 0.005 * sg[g1] - a07) * 1000)))
    print(json.dumps({"t": round(float(T[k]), 2), "old_loop": me["old_loop_mm"], "slack": me["old_slack_mm"],
                      "bulge": me["old_bulge_mm"], "W_excess": me["main_W_excess_mm"], "new_loop": me["new_loop_mm"],
                      "jawsA": me["clamp_A"]["string_at_jaws_from_end_A_mm"],
                      "deepest_frame_mm": round(deep[0] * 1000, 3), "piece/geom/arc_from_M07thr_mm": deep[1]}), flush=True)
