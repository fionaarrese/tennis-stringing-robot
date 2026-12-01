r"""old_loop_whatif.py - PLANNER ONLY, hypothetical (mj_step disabled; reads a checkpoint; writes old_loop_whatif.json).
If the residual old loop M08-throat -> M07-throat (71.7 mm, standing IN the string plane) stood up out of the plane
instead (its measured shape turned rigidly about the line through the two hole entries by `tilt` deg, + = up), would
the two M06 blockers clear?
  G4  grasp of end A 12-35 mm outside M06-throat (robot >= 10 mm from all other string, 13 mm open-finger rule)
  G5  entry into M05-throat turned 10-15 deg toward the centre in the string plane (hand holding 15-25 mm behind the tip)
Also: can the Panda reach the loop's apex (the grasp a lay-over move would need), robot >= 10 mm from other string?
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\old_loop_whatif.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F  # noqa: E402  (disables mj_step)
from m07_feasibility import CLOSED_PLAN, OPEN, place_segments, pdist, robot_geoms, unit  # noqa: E402
import nhf_test as N  # noqa: E402
import reserve_loop as RL  # noqa: E402
import tip_holder_test as THT0  # noqa: E402
from nhf_test import V  # noqa: E402
from loop_access import load  # noqa: E402

ck = "nhf_takeup/after_M07_partially_seated"
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / f"{ck}.pkl")
S, P = run.S, run.P
S.active = "A"
pts, aA = run._rl_arcs()
lo, hi = sorted((run.at_hole_from_A("M08-throat"), run.at_hole_from_A("M07-throat")))
sel_old = (aA > lo) & (aA < hi)
e7, e8 = run._rl_h("M07-throat")["entry"], run._rl_h("M08-throat")["entry"]
ax = unit(e8 - e7)
h6, h5 = run._rl_h("M06-throat"), run._rl_h("M05-throat")
t6, t5 = -np.asarray(h6["dir"]), -np.asarray(h5["dir"])
q0 = S.q_cmd.copy()


def rot_about(p, tilt):
    a = math.radians(tilt)
    r = p - e7
    par = ax * (r @ ax)
    perp = r - par
    return e7 + par + perp * math.cos(a) + np.cross(ax, perp) * math.sin(a)


def segs_of(P_):
    return [(P_[i], P_[i + 1]) for i in range(len(P_) - 1)]


rest = [pts[i] for i in np.nonzero(~sel_old)[0]]
rest_segs = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if not sel_old[i] and not sel_old[i + 1]]


def best_gap(g, t, finger, oldsegs, exclude_near=None):
    out = None
    for roll in RL.RL_ROLLS:
        rot, n = run._rl_rot(t, roll)
        for seed in [q0] + list(P.arm.seeds)[:8]:
            q, pe, ae = P.arm.solve(seed, g, rot, iters=300)
            if not P.arm.good(pe, ae):
                continue
            place_segments(P, [])
            try:
                if P.collision(q, finger):
                    continue
            except F.mujoco.FatalError:
                continue
            segs = oldsegs + [s for s in rest_segs if exclude_near is None or
                              min(np.linalg.norm(s[0] - exclude_near), np.linalg.norm(s[1] - exclude_near)) > 0.030]
            k = place_segments(P, segs)
            d = pdist(P, q, finger, robot_geoms(P), [int(c) for c in P.caps[:k]])[0]
            if out is None or d > out[0]:
                out = (d, roll)
            break
    return out


R = {"checkpoint": ck, "tilts": []}
for tilt in (0, 45, 60, 90, -60):
    old = np.array([rot_about(p, tilt) for p in pts[sel_old]])
    osegs = segs_of(old)
    row = {"tilt_deg": tilt, "old_loop_max_z_above_plane_mm": round(float((old[:, 2] - e7[2]).max()) * 1000, 1),
           "old_loop_max_out_of_frame_mm": round(float(((old - e7) @ t6).max()) * 1000, 1)}
    row["old_loop_to_M06_throat_axis_mm"] = {s: round(float(np.linalg.norm(old - (h6["entry"] + t6 * s / 1000), axis=1).min()) * 1000, 1)
                                             for s in (10, 20, 30)}
    g4 = {}
    for s in (12, 20, 30):
        g = h6["entry"] + t6 * s / 1000
        b = best_gap(g, t6, OPEN, osegs)
        g4[s] = None if b is None else {"robot_gap_mm": b[0], "roll": b[1],
                                        "open_finger_rule_mm": round(float(np.linalg.norm(old - g, axis=1).min()) * 1000, 1)}
    row["G4_grasp_outside_M06_throat"] = g4
    g5 = {}
    for yaw in (10, 15):
        u = unit(t5 * math.cos(math.radians(yaw)) + np.array([1.0, 0, 0]) * math.sin(math.radians(yaw)))
        for lead in (0.015, 0.025):
            gp = h5["entry"] + u * (0.006 + lead)
            b = best_gap(gp, -u, CLOSED_PLAN, osegs)
            g5[f"yaw{yaw}_lead{round(lead * 1000)}"] = None if b is None else {"robot_gap_mm": b[0], "roll": b[1]}
    row["G5_entry_M05_turned"] = g5
    R["tilts"].append(row)
    print(json.dumps(row, default=float), flush=True)
# apex of the real loop: reachable for a lay-over grasp?
old = pts[sel_old]
iap = int(np.argmax((old - e7) @ t6))
ap = old[iap]
tl = unit(old[min(iap + 2, len(old) - 1)] - old[max(iap - 2, 0)])
rest_far = [s for s in rest_segs]
osegs_far = [s for s in segs_of(old) if min(np.linalg.norm(s[0] - ap), np.linalg.norm(s[1] - ap)) > 0.030]
b = best_gap(ap, tl, OPEN, osegs_far)
R["apex_grasp"] = {"apex_out_of_frame_mm": round(float((ap - e7) @ t6) * 1000, 1),
                   "robot_gap_to_other_string_mm": None if b is None else b[0], "roll": None if b is None else b[1]}
print(R["apex_grasp"])
(HERE / "old_loop_whatif.json").write_text(json.dumps(R, indent=1, default=float))
