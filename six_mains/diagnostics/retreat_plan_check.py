r"""
retreat_plan_check.py - PLANNER ONLY (no physics stepped): step_L_test.StepLRun.plan_retreat() on a saved step-L state
(default checkpoints/step_L/after_L5.pkl, the hand parked after L5's wide release and 50 mm lift). Prints every
candidate retreat (IK / collision with the string as obstacle, clearance from the loop's predicted swing, the next
grasp's approach planned from the retreat pose) and writes diagnostics/retreat_plan_<ckpt>.json.

    .venv\Scripts\python.exe six_mains\diagnostics\retreat_plan_check.py [after_L5]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import step_L_test as SL          # noqa: E402
import validation as V             # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "after_L5"
run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_retreatcheck")
S = run.S
extra = S.load(SL.OUT / f"{name}.pkl")
run.log, run.grasp_count, run.notes = extra["log"], extra["grasp_count"], extra["notes"]
run.flags, run.clamp_of = extra["flags"], extra.get("clamp_of", {"A": "A", "B": "B"})
run.side = None
run.set_side("A")
run.use(*extra["use"])
S.active = "A"
run.use_clamp, run.keep_clamp = True, True
run.rot = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
run._val = V.Validator(S.model, S.robot, S.finger_geoms["left"] | S.finger_geoms["right"], getattr(S, "base", None))
n = int(run.notes.get("L_strokes_done", 5)) + 1
run._aware_closed, run._option1 = True, True
run._stroke2_tracking, run._cur_grip, run._grip_base, run._step_tag = True, n, n - 1, f"L{n}"
run.grasp_log, run._active_hole = [], "M08-throat"
q_before = S.data.qpos.copy()
res = run.plan_retreat()
assert np.array_equal(q_before, S.data.qpos), "physics state changed"
e8, u, w = run._throat_frame()
p = S.pad() - e8
print(f"state {name} t {S.data.time:.3f}: pad in M08-throat frame u {p @ u * 1000:.0f}, w {p @ w * 1000:.0f}, z {p[2] * 1000:.0f} mm; "
      f"rise allowed {res['rise_allowed_mm']} mm")
for r in res["tried"]:
    print(json.dumps(r, default=float))
print("RESULT", "ok" if res["ok"] else "NO SAFE RETREAT", json.dumps(res.get("chosen"), default=float))
(HERE / f"retreat_plan_{name}.json").write_text(json.dumps({"state": name, "t": S.data.time, **{k: v for k, v in res.items() if k not in ("rot", "targets")},
                                                           "targets_mm": [np.round(np.asarray(x) * 1000, 1).tolist() for x in res.get("targets", [])]},
                                                          indent=1, default=float))
