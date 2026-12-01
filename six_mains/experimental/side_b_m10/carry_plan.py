r"""carry_plan.py - PLANNER ONLY. T10M's carry (after_T10B_branch1 -> start pose of the tilted M10-throat entry line):
self.goto (string-synced joint planner) to `dz` above the start pose, then the straight lowering, for the lines and
rolls m10_entry_plan_focus.json accepted. Reports which (line, roll, dz) has a complete planner-accepted carry.
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\carry_plan.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE,
          SIX / "experimental" / "side_b_manual"):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa: E402  (mj_step disabled)
import m10_tilt_run as R  # noqa: E402
from loop_access import load  # noqa: E402

foc = json.loads((SIX / "experimental" / "side_b_manual" / "m10_entry_plan_focus.json").read_text())
cands = [(g["tv"], g["th"], g["roll"]) for g in foc["feasible"]]
cands.sort(key=lambda c: (abs(c[0] - 8.5), abs(c[2])))
run = R.M10Tilt(str(R.LOAD), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_T10B_branch1.pkl")
S, P = run.S, run.P
F.mujoco.mj_forward(S.model, S.data)
run.set_side("B")
run.use("M10-throat", "M10-head")
S.active = "A"
lead = run.grip_point_arc()
q0 = S.q_cmd.copy()
rows, ok = [], []
for tv, th, roll in cands:
    run.TV, run.TH, run.ROLL = tv, th, roll
    E, u, L, ut, C = run._line()
    rot, n = run._rl_rot(ut, roll)
    pre = run._pad_for(-R.PRE, lead)
    for dz in (0.05, 0.08, 0.12):
        rec = {"tv": tv, "th": th, "roll": roll, "dz_mm": round(dz * 1000)}
        try:
            run._sync(pre + [0, 0, dz], R.CLOSED_PLAN)
            sg = P.goto(q0, pre + np.array([0, 0, dz]), rot, R.CLOSED_PLAN, "carry")
            qa = sg[-1][1][-1]
            dn = P.line(qa, pre, rot, R.CLOSED_PLAN, "lower")
            rec.update(ok=True, n_carry=sum(len(s) for _, s in sg), n_lower=len(dn))
        except Exception as e:                      # Failure / FatalError = refused
            rec.update(ok=False, why=str(e)[:160])
        rows.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["ok"]:
            ok.append(rec)
            break
    if len(ok) >= 3:
        break
(HERE / "carry_plan.json").write_text(json.dumps({"lead_mm": round(lead * 1000, 1), "rows": rows, "ok": ok}, indent=1))
print("OK", ok)
