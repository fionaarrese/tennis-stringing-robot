r"""m10_tilt_plan.py - PLANNER ONLY. At side_b_manual/after_T10B_branch1 (the Panda holds end B 75 mm behind its tip,
clamp B holds the division on M08, clamp A open at M10-throat 11 mm in): T10C (b9) was refused - the level pre-pose
(tip 6 mm before M10-throat, hand lead + 6 mm out on the axis) lies in the racket handle. Does an entry line tilted
DOWN into the hole (coming from above, inside the straight-pass cone) keep the hand clear? For tilt 0..12 deg and the
hand's roll 0 / +-30: IK + collision (closed fingers, solids only) at the pre-pose and along the push to WALL_CLEAR.
    .venv\Scripts\python.exe six_mains\experimental\side_b_manual\m10_tilt_plan.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa: E402
from m07_feasibility import CLOSED_PLAN  # noqa: E402
import side_b_mains as X  # noqa: E402
from loop_access import load  # noqa: E402

run = X.SideBM10(str(X.OUT), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_T10B_branch1.pkl")
S, P = run.S, run.P
F.mujoco.mj_forward(S.model, S.data)
run.set_side("B")
lead = run.grip_point_arc()
h = run.h["M10-throat"]
E, u = np.asarray(h["entry"]), np.asarray(h["dir"])
L5 = float((np.asarray(h["exit"]) - E) @ u)
P.model.geom_pos[P.caps] = [0, 0, -5.0]
P.strings_on = 0
rows = []
for tilt in (0, 4, 6, 8, 10, 12):
    a = math.radians(tilt)
    ut = u * math.cos(a) + np.array([0, 0, -math.sin(a)])          # moving along ut goes INTO the hole, downward
    ut /= np.linalg.norm(ut)
    for roll in (0, 30, -30):
        rot, _ = run._rl_rot(ut, roll)
        res = {"tilt_deg": tilt, "roll_deg": roll, "band_mm": round(2.0 - 1.25 - L5 * math.tan(a), 2)}
        q, ok = None, True
        pts = [E - ut * (lead + 0.006 + 0.05)] + [E - ut * s for s in np.arange(lead + 0.006, 0.004 - 1e-9, -0.005)]
        for k, pp in enumerate(pts):
            seeds = [q] if q is not None else [S.q_cmd] + list(P.arm.seeds)[:6]
            got = None
            for sd in seeds:
                qq, pe, ae = P.arm.solve(sd, pp, rot, iters=300)
                if P.arm.good(pe, ae) and (q is None or np.max(np.abs(qq - q)) < 0.3):
                    hit = P.collision(qq, CLOSED_PLAN)
                    if hit is None:
                        got = qq
                        break
                    res.setdefault("hits", []).append(f"pad {round(float((E - pp) @ ut) * 1000)} mm out: {hit}")
            if got is None:
                ok = False
                res["blocked_at_mm_out"] = round(float((E - pp) @ ut) * 1000)
                break
            q = got
        res["ok"] = ok
        res["hits"] = res.get("hits", [])[:2]
        rows.append(res)
        print(json.dumps(res), flush=True)
out = {"lead_mm": round(lead * 1000, 1), "channel_mm": round(L5 * 1000, 1), "rows": rows,
       "feasible": [(r["tilt_deg"], r["roll_deg"]) for r in rows if r["ok"]]}
print("FEASIBLE", out["feasible"])
(HERE / "m10_tilt_plan.json").write_text(json.dumps(out, indent=1, default=str))
