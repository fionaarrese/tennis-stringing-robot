r"""m06_exit_grasp.py - PLANNER ONLY (mj_step disabled; reads a checkpoint; writes m06_exit_grasp_<ck>.json here).
G4 of the M06 study: after end A is pushed out of M06-throat (the throat arm limits that to < 48.7 mm along the axis),
the Panda must grasp it outside the hole. For grasp points 8-40 mm out on the axis and 12 hand rolls about the string:
collision-free IK (open fingers, racket / TF7000 / clamps / floor), then the robot's real geometry to ALL existing
string (the tail itself is not yet modelled: it is the grasped part), split into the old loop (M08-throat -> M07-throat)
and everything else; and the 13 mm open-finger rule (grasp point to the nearest other string).
Also the old loop's nearest approach to M06-throat's exit axis.
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\m06_exit_grasp.py [ck]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F  # noqa: E402,F401  (disables mj_step)
import nhf_test as N  # noqa: E402
import reserve_loop as RL  # noqa: E402
import tip_holder_test as THT0  # noqa: E402
from nhf_test import OPEN, V  # noqa: E402
from loop_access import load  # noqa: E402

ck = sys.argv[1] if len(sys.argv) > 1 else "nhf_takeup/after_M07_partially_seated"
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / f"{ck}.pkl")
run.S.active = "A"
S, P = run.S, run.P
lo, hi = sorted((run.at_hole_from_A("M08-throat"), run.at_hole_from_A("M07-throat")))
pts, aA = run._rl_arcs()
old = pts[(aA > lo) & (aA < hi)]
h = run._rl_h("M06-throat")
t = -np.asarray(h["dir"])
out = {"checkpoint": ck, "old_loop_mm": run.rl_metrics()["old_loop_mm"], "axis": []}
for s in range(0, 50, 5):
    p = h["entry"] + t * s / 1000
    out["axis"].append({"out_mm": s, "old_loop_nearest_mm": round(float(np.linalg.norm(old - p, axis=1).min()) * 1000, 1)})
print("old loop to M06-throat axis:", out["axis"], flush=True)
q0 = S.q_cmd.copy()
rows = []
for s in (8, 12, 16, 20, 25, 30, 35, 40):
    g = h["entry"] + t * s / 1000
    others = pts[np.linalg.norm(pts - g, axis=1) > 0]            # no tail yet: all existing string is "other"
    row = {"out_mm": s, "open_finger_rule": {"nearest_string_mm": round(float(np.linalg.norm(others - g, axis=1).min()) * 1000, 1),
                                             "needs_mm": THT0.FINGER_CLEAR * 1000}, "rolls": {}}
    for roll in RL.RL_ROLLS:
        rot, n = run._rl_rot(t, roll)
        run._rl_place(lambda s_: False)
        res = None
        for seed in [q0] + list(P.arm.seeds):
            q, pe, ae = P.arm.solve(seed, g, rot, iters=400)
            if not P.arm.good(pe, ae):
                continue
            try:
                if P.collision(q, OPEN):
                    continue
            except Exception:
                continue
            gp, who = run._rl_gap([q], -10.0)
            a = who[0]
            kind = None if a is None else ("old loop" if lo - 0.005 <= a <= hi + 0.005 else f"string at arc {a * 1000:.0f} mm")
            if res is None or gp > res["gap_mm"] / 1000:
                res = {"gap_mm": round(gp * 1000, 1), "nearest": kind, "body": who[1], "approach_n": np.round(n, 2).tolist()}
            if gp >= V.PATH_MARGIN:
                break
        row["rolls"][roll] = res or "no collision-free IK"
    row["ok_rolls"] = [r for r, v in row["rolls"].items() if isinstance(v, dict) and v["gap_mm"] >= V.PATH_MARGIN * 1000]
    rows.append(row)
    print(s, row["open_finger_rule"], {r: (v if isinstance(v, str) else (v["gap_mm"], v["nearest"], v["body"]))
                                       for r, v in row["rolls"].items() if not isinstance(v, str)}, flush=True)
out["grasps"] = rows
(HERE / f"m06_exit_grasp_{Path(ck).name}.json").write_text(json.dumps(out, indent=1, default=float))
