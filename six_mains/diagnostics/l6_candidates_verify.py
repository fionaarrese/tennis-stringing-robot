r"""
l6_stroke_length_probe.py - PLANNER-ONLY check (no physics stepped, nothing changed in the main simulation) of why L6
(Setting A run, 2026-11-16) stopped before its grasp, and whether a shorter stroke would clear the approved reach rule.

The state is taken from the recorded frames of that run (results/six_recording_stepL_A2.npz, positions only, 30 fps):
the reach envelope is rebuilt from the last 3 s of frames (the run samples every 20 ms, so this is an approximation;
the 150 mm row is compared with the run's own logged value to show how close it is). For each stroke length the
unchanged reach_rules() is called: string-tracking grasp, the 10 pull-line candidates, the planner with the string as
obstacle, the moving string's range + 10 mm (PATH_MARGIN, unchanged) against the planned hand path.

    .venv\Scripts\python.exe six_mains\diagnostics\l6_stroke_length_probe.py
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import step_L_test as SL          # noqa: E402
import tail_method                 # noqa: E402
import validation as V             # noqa: E402

RES = HERE.parent / "results"
z = np.load(RES / "six_recording_stepL_A2.npz")
Q, T = z["qpos"], z["t"]
log = json.loads((RES / "six_log_stepL_A2.json").read_text())
l6 = [s for s in log["steps"] if s["step"] == "L6"][-1]
logged = l6["option1_per_grip"][-1]["settle_rows"][-1]

run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_l6probe")
S, m, d = run.S, run.S.model, run.S.data
extra = S.load(SL.OUT / "after_L5.pkl")
run.log, run.grasp_count, run.notes = extra["log"], extra["grasp_count"], extra["notes"]
run.flags, run.clamp_of = extra["flags"], extra.get("clamp_of", {"A": "A", "B": "B"})
run.side = None
run.set_side("A")
run.use(*extra["use"])
S.active = "A"
run.use_clamp, run.keep_clamp = True, True
run._watch_setup() if hasattr(run, "_watch_setup") else None
run._val = V.Validator(S.model, S.robot, S.finger_geoms["left"] | S.finger_geoms["right"], getattr(S, "base", None))
run._aware_closed, run._option1 = True, True
run._stroke2_tracking, run._cur_grip, run._grip_base, run._step_tag = True, 6, 5, "L6"
run.grasp_log, run._active_hole = [], "M08-throat"


def set_frame(k):
    d.qpos[:] = Q[k]
    d.qvel[:] = 0
    d.time = float(T[k])
    mujoco.mj_forward(m, d)


def probe(t_end, strokes):
    k1 = int(np.searchsorted(T, t_end))
    k1 = min(k1, len(T) - 1)
    ks = [k for k in range(len(T)) if T[k1] - V.ENVELOPE_WINDOW - 1e-9 <= T[k] <= T[k1]]
    out = []
    for st in strokes:
        rs = V.ReachSettle(run._val)
        for k in ks:
            set_frame(k)
            rs.sample(d.time, S.string_points("A"))
        set_frame(k1)
        rs.energy(d, d.time)
        old = tail_method.TAIL_STROKE
        tail_method.TAIL_STROKE = st
        try:
            row = run.reach_rules(rs)
        finally:
            tail_method.TAIL_STROKE = old
        best = None
        for c in row.get("pull_line_candidates_tried") or []:
            gpp = c.get("stroke_gap_to_moving_range_mm")
            if gpp is not None and (best is None or gpp > best[1]):
                best = (c["line"], gpp)
        print("   tried:", json.dumps(row.get("pull_line_candidates_tried"), default=float))
        out.append({"t": round(float(T[k1]), 3), "stroke_mm": round(st * 1000), "ok": row["ok"], "why": row.get("why"),
                    "pull_line_chosen": row.get("pull_line_chosen"),
                    "approach_gap_mm": row.get("approach_gap_to_moving_range_mm"),
                    "stroke_gap_mm (chosen or first)": row.get("stroke_gap_to_moving_range_mm"),
                    "best_candidate": best, "near_grasp_mm_s": row.get("near_grasp_max_mm_s"),
                    "moving_points": row.get("moving_points_elsewhere")})
        print(json.dumps(out[-1]), flush=True)
    return out


print("logged by the run at t", logged["t"], ": approach", logged["approach_gap_to_moving_range_mm"], "stroke",
      logged["stroke_gap_to_moving_range_mm"], flush=True)
res = {"logged_last_row": {k: logged.get(k) for k in ("t", "approach_gap_to_moving_range_mm", "stroke_gap_to_moving_range_mm",
                                                       "near_grasp_max_mm_s", "why")},
       "probe": probe(T[-1], [0.15])}
(HERE / "l6_candidates_verify.json").write_text(json.dumps(res, indent=1, default=float))
# (l6_candidates_verify: the same probe on run 2's recorded final L6 state with the IMPLEMENTED candidate list
#  - STROKE_LINES first, then SIDE_LINES - to verify the sideways pull before physics)
for c in run.stroke_candidates(-run.h["M08-throat"]["dir"], np.array([0.0, 1.0, 0.1])):
    print("  candidate order:", c["label"], c.get("bend_at_M08_deg"))
