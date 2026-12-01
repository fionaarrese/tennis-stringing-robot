r"""rl_dry_run.py - PLANNER ONLY (mj_step disabled). reserve_loop.rl_metrics / rl_completion / rl_plan at a checkpoint.
    .venv\Scripts\python.exe six_mains\diagnostics\next_hole_first\rl_dry_run.py [after_N5]"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa: E402,F401  (disables mj_step)
import nhf_test as N  # noqa: E402
from loop_access import load  # noqa: E402

ck = sys.argv[1] if len(sys.argv) > 1 else "after_N5"
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, N.OUT / f"{ck}.pkl")
run.S.active = "A"
t0 = time.time()
out = {"metrics": run.rl_metrics()}
run.notes["rl_start"] = out["metrics"]
out["completion"] = run.rl_completion()
try:
    p = run.rl_plan()
    out["plan"] = p["record"]
except Exception as e:
    out["plan_failure"] = str(e)
    out["plan_record"] = run.notes.get("rl_plans", [None])[-1]
out["wall_s"] = round(time.time() - t0)
(HERE / f"rl_dry_run_{Path(ck).name}.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float)[:9000])
