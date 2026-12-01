r"""s9_plan.py - PLANNER ONLY (mj_step disabled). M09 start at side_b_manual/after_I1 (end B parked 45.6 mm in
M09-head, nothing holds it, clamp B open and lowered under M08):
  S9a  the Panda grasps end B in the bed, pad centre PAD_PAST mm past M09-head's inner end (= clamp B's jaw centre
       J_FROM_WALL + JAW half 3 mm + 5.5 mm, the validated beyond-the-clamp regrasp distance) - planner approach / close;
       clearance of the hand to the M08 string / other string, to the racket
  S9b  clamp B (open) moves to M09 J_FROM_WALL mm inside the head and rises around end B while the Panda holds it:
       clamp B vs the robot (closed fingers at the grasp pose), vs the racket, vs clamp A, along its path
    .venv\Scripts\python.exe six_mains\experimental\side_b_manual\s9_plan.py [J_FROM_WALL_mm]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first"):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa: E402
from m07_feasibility import CLOSED_PLAN, OPEN, pdist, p_clamp_geoms, robot_geoms  # noqa: E402
import m06_test as M6  # noqa: E402
from loop_access import load  # noqa: E402
from tf7000 import JAW  # noqa: E402

mj = F.mujoco
JW = float(sys.argv[1]) / 1000 if len(sys.argv) > 1 else 0.008
PAD_PAST = JW + JAW[1] + 0.0055
run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_I1.pkl")
S, P = run.S, run.P
run.set_side("B")
run.use("M09-head", "M09-throat")
sc = M6.N.scene_fc
h9 = run.h["M09-head"]
X9, u = np.asarray(h9["exit"]), np.asarray(h9["dir"])
want = X9 + u * PAD_PAST
S.arc_window = 0.1
s_arc, dist = S.arc_from_tip(want)
g = S.point_at_distance_from_tip(s_arc)
S.arc_window = None
out = {"J_from_wall_mm": JW * 1000, "pad_past_inner_end_mm": round(PAD_PAST * 1000, 1), "grasp_point_mm": np.round(g * 1000, 2).tolist(),
       "grasp_from_end_B_mm": round(s_arc * 1000, 1), "string_off_wanted_mm": round(dist * 1000, 2),
       "string_off_axis_mm": round(float(np.linalg.norm((g - X9) - u * ((g - X9) @ u))) * 1000, 2)}
try:
    P.sync(S, [S.pad(), g + [0, 0, 0.06]])
    q1 = [q for _, qs in P.goto(S.q_cmd, g + [0, 0, 0.06], run.rot, OPEN, "probe") for q in qs][-1]
    P.sync(S, [S.pad(), g])
    res = P.line(q1, g, run.rot, OPEN, "probe")
    out["line_result_type"] = str(type(res))
    try:
        qg = [q for _, qq in res for q in qq][-1]
    except Exception:
        qg = res[-1] if isinstance(res, (list, tuple)) else res
    out["approach"] = "ok"
except Exception as e:
    out["approach"] = f"REFUSED: {str(e)[:300]}"
    qg = None
if qg is not None and not isinstance(qg, str):
    qg = np.asarray(qg)
    ROB = robot_geoms(P)
    RAC = [k for k in range(P.model.ngeom) if (P.model.geom(k).name or "").startswith("racket_col") and (P.model.geom_contype[k] | P.model.geom_conaffinity[k])]
    P.model.geom_pos[P.caps] = [0, 0, -5.0]
    P.strings_on = 0
    out["closed_fingers_collision"] = P.collision(qg, CLOSED_PLAN)
    out["robot_racket_mm"] = round(pdist(P, qg, CLOSED_PLAN, ROB, RAC)[0] * 1000, 2)
    # other string near the fingers (real geometry): the M08 string etc.
    pts = S.string_points("A")
    arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    far = pts[arcB > s_arc + 0.040]
    out["other_string_to_grasp_point_mm"] = round(float(np.min(np.linalg.norm(far - g, axis=1))) * 1000, 1)
    # clamp B path (template = machine state): M08 spot -> M09 spot lowered -> raised, open jaws, vs robot at qg
    m = P.model
    adr = {n: m.jnt_qposadr[m.joint(f"tf7000_clampB_{n}").id] for n in ("rail", "cross", "lift", "jaw0", "jaw1")}
    tm0 = P.template.copy()
    x, y = sc._clamp_spot("M09-head", JW)
    r0, c0 = float(tm0[adr["rail"]]), float(tm0[adr["cross"]])
    CB, CA = p_clamp_geoms(P, "B"), p_clamp_geoms(P, "A")
    rows = []
    for ph, rr, cc, ll in ([("across", r0, c0 + (y - c0) * t, sc.LIFT_DOWN) for t in np.linspace(0, 1, 5)] +
                           [("rail", r0 + (x - r0) * t, y, sc.LIFT_DOWN) for t in np.linspace(0, 1, 7)] +
                           [("raise", x, y, sc.LIFT_DOWN * (1 - t)) for t in np.linspace(0, 1, 6)]):
        P.template[adr["rail"]], P.template[adr["cross"]], P.template[adr["lift"]] = rr, cc, ll
        P.template[adr["jaw0"]] = P.template[adr["jaw1"]] = 0.0
        rows.append({"phase": ph, "rail": round(rr, 4), "cross": round(cc, 4), "lift": round(ll, 4),
                     "B_robot_mm": round(pdist(P, qg, CLOSED_PLAN, ROB, CB)[0] * 1000, 2),
                     "B_racket_mm": round(pdist(P, qg, CLOSED_PLAN, CB, RAC)[0] * 1000, 2),
                     "B_clampA_mm": round(pdist(P, qg, CLOSED_PLAN, CB, CA)[0] * 1000, 2)})
    P.template[:] = tm0
    out["clamp_B_path_min"] = {k: min(r[k] for r in rows) for k in ("B_robot_mm", "B_racket_mm", "B_clampA_mm")}
    out["clamp_B_path"] = rows
print(json.dumps({k: v for k, v in out.items() if k != "clamp_B_path"}, indent=1, default=str))
(HERE / f"s9_plan_{round(JW * 1000)}mm.json").write_text(json.dumps(out, indent=1, default=str))
