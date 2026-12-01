r"""g5_push_plan.py - PLANNER ONLY (mj_step disabled; reads a checkpoint; writes g5_push_plan.json here).
G5 of M06 (user-approved local exception, 2026-11-24): push end A into M05-throat at a small angle toward the
racket centre. For each entry direction (yaw toward the centre, pitch) and pad lead behind the tip, the hand is
marched along the held string's line from "tip 6 mm before the hole" to the insertion clamp A needs (tip TARGET past
the entry), 2 mm per waypoint, IK chained, closed fingers. Each waypoint: collision-free with solids, robot >= 3.5 mm
(planner) from the residual M08-M07 loop (the exception), >= 10 mm from every other string (V.PATH_MARGIN).
Obstacle string = the checkpoint's string minus end A's part up to 50 mm outside M06-head (it moves: G2-G4), plus
the predicted straight M06 main. The tail M06-throat -> grip is the held / moving string (not an obstacle).
Also reports the narrow release opening at each stroke end (regrasp) and the hole's straight-pass check.
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\g5_push_plan.py
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F  # noqa: E402  (disables mj_step)
from m07_feasibility import CLOSED_PLAN, OPEN, unit  # noqa: E402
import nhf_test as N  # noqa: E402
import reserve_loop as RL  # noqa: E402
from nhf_test import V  # noqa: E402
from loop_access import load  # noqa: E402

mujoco = F.mujoco
T0 = time.time()
EXC = 0.0035                     # approved planner clearance to the residual loop
TARGET = 0.0387                  # tip past M05-throat's entry for clamp A at 11 mm (m06_feasibility G6)
HOLE_W, STR_D = 0.004, 0.00125
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / "nhf_takeup" / "after_M07_partially_seated.pkl")
S, P = run.S, run.P
S.active = "A"
m, cd = P.model, P.cdata
pts, aA = run._rl_arcs()
lo, hi = sorted((run.at_hole_from_A("M08-throat"), run.at_hole_from_A("M07-throat")))
a6h = run.at_hole_from_A("M06-head")
h5, h6h, h6t = run._rl_h("M05-throat"), run._rl_h("M06-head"), run._rl_h("M06-throat")
ROB = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
q0 = S.q_cmd.copy()

# obstacle capsules with labels
segs = []
for i in range(0, len(pts) - 2, 2):
    a = (aA[i] + aA[i + 2]) / 2
    if a < a6h + 0.050:
        continue
    segs.append((pts[i], pts[i + 2], "old" if lo - 0.003 <= a <= hi + 0.003 else "other"))
e0, e1 = np.asarray(h6h["exit"]), np.asarray(h6t["exit"])
nm = int(math.ceil(np.linalg.norm(e1 - e0) / 0.010))
for k in range(nm):
    segs.append((e0 + (e1 - e0) * k / nm, e0 + (e1 - e0) * (k + 1) / nm, "other"))
segs = segs[:P.ncap]
m.geom_pos[P.caps] = [0, 0, -5.0]
CAPS, LAB = [], []
for k, (a, b, lab) in enumerate(segs):
    g = int(P.caps[k])
    m.geom_pos[g] = (a + b) / 2
    qq = np.zeros(4)
    mujoco.mju_quatZ2Vec(qq, unit(b - a))
    m.geom_quat[g] = qq
    CAPS.append(g)
    LAB.append(lab)
POS, QUAT = m.geom_pos[CAPS].copy(), m.geom_quat[CAPS].copy()
LAB = np.array(LAB)


def off():
    m.geom_pos[P.caps] = [0, 0, -5.0]


def on():
    m.geom_pos[CAPS] = POS
    m.geom_quat[CAPS] = QUAT


def gaps(q, finger):
    on()
    cd.qpos[:] = P.template
    cd.qpos[P.arm.qadr] = q
    cd.qpos[P.arm.fadr] = finger
    mujoco.mj_kinematics(m, cd)
    best = {"old": 0.05, "other": 0.05}
    ft = np.zeros(6)
    for j, b in enumerate(CAPS):
        k = LAB[j]
        for a in ROB:
            if np.linalg.norm(cd.geom_xpos[a] - cd.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best[k]:
                continue
            d = mujoco.mj_geomDistance(m, cd, a, b, best[k], ft)
            best[k] = min(best[k], d)
    off()
    return best["old"], best["other"]


def hit(q, finger):
    off()
    try:
        return P.collision(q, finger)
    except mujoco.FatalError as e:
        return f"overflow {e}"


def rot_dir(t, yaw, pitch):
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    t1 = np.array([c * t[0] - s * t[1], s * t[0] + c * t[1], t[2]])
    side = unit(np.cross(t1, [0, 0, 1.0]))
    b = math.radians(pitch)
    return unit(t1 * math.cos(b) + np.cross(side, t1) * math.sin(b))


def ok_gap(go, gx):
    return go >= EXC and gx >= V.PATH_MARGIN


t5 = -np.asarray(h5["dir"])                    # outward
E5 = np.asarray(h5["entry"])
L5 = float(np.linalg.norm(np.asarray(h5["exit"]) - E5))
R = {"exception_planner_mm": EXC * 1000, "target_tip_past_entry_mm": TARGET * 1000, "hole_length_mm": round(L5 * 1000, 1),
     "straight_pass_deg": round(math.degrees(math.atan((HOLE_W - STR_D) / L5)), 1), "runs": []}
seeds = [q0] + list(P.arm.seeds)[:6]
for yaw in (-6, -8, -10, -12):                 # negative = toward the racket centre (natural_loop_study)
    for pitch in (0, -5, 5):
        u = rot_dir(t5, yaw, pitch)            # from the hole out along the held string
        ang = math.degrees(math.acos(np.clip(u @ t5, -1, 1)))
        for lead in (0.015, 0.020, 0.025, 0.030, 0.040):
            best = None
            for roll in RL.RL_ROLLS:
                rot, n = run._rl_rot(-u, roll)
                g = E5 + u * (0.006 + lead)
                q = None
                for sd in seeds:
                    qq, pe, ae = P.arm.solve(sd, g, rot, iters=300)
                    if P.arm.good(pe, ae):
                        q = qq
                        break
                if q is None or hit(q, CLOSED_PLAN):
                    continue
                go, gx = gaps(q, CLOSED_PLAN)
                if not ok_gap(go, gx):
                    continue
                # march in
                qq, depth, rows, why = q, -0.006, [], None
                while depth < TARGET - 1e-9:
                    d2 = min(TARGET, depth + 0.002)
                    p = E5 + u * (lead - d2)
                    q2, pe, ae = P.arm.solve(qq, p, rot, iters=200)
                    if not P.arm.good(pe, ae) or np.max(np.abs(q2 - qq)) > 0.3:
                        why = "IK"
                        break
                    h_ = hit(q2, CLOSED_PLAN)
                    if h_:
                        why = h_
                        break
                    a_, b_ = gaps(q2, CLOSED_PLAN)
                    if not ok_gap(a_, b_):
                        why = f"gap old {a_ * 1000:.1f} / other {b_ * 1000:.1f} mm"
                        break
                    rows.append((round(d2 * 1000, 1), round(a_ * 1000, 1), round(b_ * 1000, 1)))
                    qq, depth = q2, d2
                rel = None
                if rows:
                    rel = next((w for w in (OPEN, 0.0035, 0.0045) if hit(qq, w) is None), None)
                res = {"roll": roll, "start_gap_old_mm": round(go * 1000, 1), "start_gap_other_mm": round(gx * 1000, 1),
                       "max_tip_depth_mm": round(depth * 1000, 1), "stopped_by": why,
                       "min_old_mm": min([r[1] for r in rows], default=None), "min_other_mm": min([r[2] for r in rows], default=None),
                       "release_open_mm_at_end": None if rel is None else round(rel * 1000, 2)}
                if best is None or res["max_tip_depth_mm"] > best["max_tip_depth_mm"]:
                    best = res
                if depth >= TARGET - 1e-9:
                    break
            row = {"yaw": yaw, "pitch": pitch, "angle_deg": round(ang, 1), "lead_mm": round(lead * 1000),
                   "aim_band_mm": round(((HOLE_W - STR_D) - L5 * math.tan(math.radians(ang))) * 1000, 2), "best": best}
            R["runs"].append(row)
            print(json.dumps(row), f"t={time.time() - T0:.0f}s", flush=True)
R["wall_s"] = round(time.time() - T0)
(HERE / "g5_push_plan.json").write_text(json.dumps(R, indent=1, default=float))
print("wall", R["wall_s"])
