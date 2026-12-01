r"""m06_access.py - PLANNER ONLY (mj_step disabled; reads a checkpoint; writes only m06_access_<ck>.json here).
Does the residual old loop M08-throat -> M07-throat block the next main? M06 runs head -> throat: end A leaves
M06-throat and goes into M05-throat (next hole first), so the hand works outside the throat next to the old loop.
For hypothetical grasp points on the string's future path (out of M06-throat along its axis, and in front of M05-throat
along its axis) and 12 hand rolls about that path: IK + collision-free (racket, TF7000, clamps, floor) with the open
fingers, and the robot's real geometry >= 10 mm (V.PATH_MARGIN) from ALL existing string. Nearest string reported as
old loop / M07 main / other.
    .venv\Scripts\python.exe six_mains\diagnostics\next_hole_first\m06_access.py [nhf_transfer/after_T06]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa: E402,F401  (disables mj_step)
import nhf_test as N  # noqa: E402
import reserve_loop as RL  # noqa: E402
from nhf_test import OPEN  # noqa: E402
from loop_access import load  # noqa: E402

ck = sys.argv[1] if len(sys.argv) > 1 else "nhf_transfer/after_T06"
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / f"{ck}.pkl")
run.S.active = "A"
S, P = run.S, run.P
t0 = time.time()
lo, hi = sorted((run.at_hole_from_A("M08-throat"), run.at_hole_from_A("M07-throat")))
a07h = run.at_hole_from_A("M07-head")


def kind(a):
    if a is None:
        return None
    if lo - 0.005 <= a <= hi + 0.005:
        return f"old loop ({(a - lo) * 1000:.0f} mm from M07-throat side)" if run.at_hole_from_A("M07-throat") == lo \
            else f"old loop ({(hi - a) * 1000:.0f} mm from M07-throat)"
    if min(lo, hi) > a > a07h or a07h > a > max(lo, hi):
        return "M07 main (in the bed)"
    return f"other string (arc from A {a * 1000:.0f} mm)"


out = {"checkpoint": ck, "metrics": run.rl_metrics(), "targets": []}
q0 = S.q_cmd.copy()
for hole, ss in (("M06-throat", (20, 40, 60, 90, 120)), ("M05-throat", (20, 40, 60, 90))):
    h = run._rl_h(hole)
    t = -np.asarray(h["dir"])                                 # outward along the hole axis
    for s in ss:
        g = h["entry"] + t * s / 1000
        row = {"hole": hole, "out_mm": s, "rolls": {}}
        best = None
        for roll in RL.RL_ROLLS:
            rot, n = run._rl_rot(t, roll)
            res = None
            run._rl_place(lambda s_: False)
            for seed in [q0] + list(P.arm.seeds):
                q, pe, ae = P.arm.solve(seed, g, rot, iters=400)
                if not P.arm.good(pe, ae):
                    continue
                try:
                    if P.collision(q, OPEN):
                        continue
                except Exception:
                    continue
                gp, who = run._rl_gap([q], -10.0)              # nothing excluded: the gap to ALL existing string
                if res is None or gp > res[0]:
                    res = (gp, who)
                if gp >= RL.RL_GAP_MIN:
                    break
            if res is None:
                row["rolls"][roll] = "no collision-free IK"
                continue
            row["rolls"][roll] = {"gap_mm": round(res[0] * 1000, 1), "nearest": kind(res[1][0]), "body": res[1][1]}
            if best is None or res[0] > best[0]:
                best = (res[0], roll, kind(res[1][0]))
        row["ok_rolls"] = [r for r, v in row["rolls"].items() if isinstance(v, dict) and v["gap_mm"] >= RL.RL_GAP_MIN * 1000]
        row["best"] = None if best is None else {"gap_mm": round(best[0] * 1000, 1), "roll": best[1], "nearest": best[2]}
        out["targets"].append(row)
        print(json.dumps({k: row[k] for k in ("hole", "out_mm", "ok_rolls", "best")}), flush=True)
out["wall_s"] = round(time.time() - t0)
(HERE / f"m06_access_{Path(ck).name}.json").write_text(json.dumps(out, indent=1, default=float))
print("wall", out["wall_s"], "s")
