r"""t10r_leads_probe.py - PLANNER ONLY. At side_b_m10r/after_T10A (T10A' 12 deg): height of the tail over the handle /
opening at leads 25-130 mm, and whether T10R's grasp (approach 60 mm along the hand normal, rolls 0/+-30/+-60) is
planner-accepted with the hand >= 3 mm from solids."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE, SIX / "experimental" / "side_b_manual"):
    sys.path.insert(0, str(p))
import m07_feasibility as F
import m10_route_run as Q
from loop_access import load
run = Q.M10Route(str(Q.LOAD), HERE / "never_written", "_dry")
load(run, Q.OUT / "after_T10A.pkl")
S, P = run.S, run.P
F.mujoco.mj_forward(S.model, S.data); run.set_side("B"); run.use("M09-head", "M09-throat")
TT = Q.TT
rows = []
for lead in (0.025, 0.032, 0.040, 0.050, 0.060, 0.075, 0.090, 0.110, 0.120, 0.130):
    S.arc_window = 0.40
    g = S.point_at_distance_from_tip(lead); g2 = S.point_at_distance_from_tip(lead + 0.010)
    S.arc_window = None
    t = (g - g2) / np.linalg.norm(g - g2)
    over = "handle" if g[1] > 0.295 else "opening"
    rec = {"lead_mm": round(lead * 1000), "xyz_mm": np.round(g * 1000, 1).tolist(), "over": over,
           "above_handle_top_mm": round((g[2] - 0.000625 - Q.HANDLE_TOP) * 1000, 1) if over == "handle" else None, "ok_rolls": []}
    for roll in (0, 30, -30, 60, -60):
        rot, nrm = run._rl_rot(t, roll)
        try:
            P.sync(S, [S.pad(), g + nrm * 0.06])
            q1 = [q for _, qs in P.goto(S.q_cmd, g + nrm * 0.06, rot, TT.OPEN, "probe") for q in qs][-1]
            P.sync(S, [S.pad(), g])
            qg = np.asarray(P.line(q1, g, rot, TT.OPEN, "probe")[-1])
            c = run._solid_clear(qg, TT.OPEN)
            if c[0] >= 3.0:
                rec["ok_rolls"].append((roll, c[0]))
        except Exception as e:
            pass
    rows.append(rec); print(json.dumps(rec), flush=True)
(HERE / "t10r_leads_probe.json").write_text(json.dumps(rows, indent=1))
