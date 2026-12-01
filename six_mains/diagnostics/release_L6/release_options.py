r"""
release_options.py - PLANNER / KINEMATIC check (no physics) of release variants against the recorded L6 release
(results/six_recording_stepL_A3.npz). The string's recorded recoil (free until the contact at ~t 479.02) is replayed
against each hand variant:
  A  as run: wide opening 5.6 mm per finger, closing axis as at the end of the +20 deg stroke
  B  roll the wrist about the groove line (= the held string) before opening, so the closing axis is perpendicular to
     the recoil plane (hole axis back + up); the held string stays in the grooves (rotation about its own axis)
  C  open wider (10 / 15 / 20 / 25 mm per finger), orientation as run
For each: the lateral (closing-axis) excursion of the released pieces inside the finger slot, the room left to each
finger, IK + collision (frame, robot) of the rolled pose, finger clearance to the other strings when opened.
Writes release_options.json here.

    .venv\Scripts\python.exe six_mains\diagnostics\release_L6\release_options.py
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import step_L_test as SL                                   # noqa: E402
from transition_test import CLOSED_PLAN                    # noqa: E402

RES = HERE.parents[1] / "results"
z = np.load(RES / "six_recording_stepL_A3.npz")
Q, T = z["qpos"], z["t"]
run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_relopt")
S, P, m, d = run.S, run.P, run.S.model, run.S.data
S.end = "A"
e8, uu, ww = run._throat_frame()
T_OPEN, T_CONTACT = 478.2, 479.02        # fingers start moving (recorded); contact begins (gap 0.51 mm at 479.000)
FINGER_HALF_X = 0.009                    # finger box extent along the groove (hand x), +-9 mm (recorded geometry)
FINGER_Z = (-0.057, 0.003)               # finger extent along hand z (+ = toward the fingertips)
STRING_R = SL.scene_fc.STRING_R if hasattr(SL, "scene_fc") else 0.00065


def at(t):
    k = min(int(np.searchsorted(T, t)), len(T) - 1)
    d.qpos[:] = Q[k]
    mujoco.mj_kinematics(m, d)
    return float(T[k])


at(477.97)
p0 = S.pad().copy()
R0 = d.site_xmat[S.arm.site].reshape(3, 3).copy()
q_arm0 = d.qpos[S.arm.qadr].copy()
ks = [k for k in range(len(T)) if T_OPEN - 0.05 <= T[k] <= T_CONTACT]
traj = []                                # (t, pad, string points)
for k in ks:
    d.qpos[:] = Q[k]
    mujoco.mj_kinematics(m, d)
    traj.append((float(T[k]), S.pad().copy(), S.string_points("A").copy()))
recoil = traj[-1][2][460] - traj[0][2][460]
r_dir = recoil / np.linalg.norm(recoil)
x = R0[:, 0]


def uwz(v):
    return [round(float(v @ uu), 3), round(float(v @ ww), 3), round(float(v[2]), 3)]


def excursion(R):
    """Released pieces inside the finger slot (|x| <= finger half width, z within the finger): largest |y| (hand frame)
    over the recorded recoil, and which side."""
    best = (0.0, None, None)
    for t, pad, pts in traj:
        loc = (pts[440:482] - pad) @ R
        ins = (np.abs(loc[:, 0]) <= FINGER_HALF_X) & (loc[:, 2] >= FINGER_Z[0]) & (loc[:, 2] <= FINGER_Z[1])
        if ins.any():
            j = int(np.argmax(np.abs(loc[ins, 1])))
            yv = float(loc[ins, 1][j])
            if abs(yv) > abs(best[0]):
                best = (yv, t, float(loc[ins, 2][j]))
    return best


def roll(R, ang):
    c, s = math.cos(ang), math.sin(ang)
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    Rx = np.eye(3) + s * K + (1 - c) * K @ K
    return Rx @ R


out = {"recorded_recoil_of_released_grip_point_mm (u,w,z)": [round(v * 1000, 1) for v in uwz(recoil)],
       "recoil_direction (u,w,z)": uwz(r_dir), "groove_line_x (u,w,z)": uwz(x), "closing_axis_y_as_run (u,w,z)": uwz(R0[:, 1])}
yA = excursion(R0)
out["A_as_run"] = {"opening_per_finger_mm": 5.63, "max_lateral_excursion_mm": round(yA[0] * 1000, 2), "at_t": yA[1],
                   "room_left_mm (finger face - string surface)": round((0.00563 - abs(yA[0]) - STRING_R) * 1000, 2),
                   "recoil_share_across_gap": round(float(abs(r_dir @ R0[:, 1])), 3)}
# B: roll so that y is perpendicular to the recoil (y' = x cross r) -> recoil in the finger plane
y_t = np.cross(x, r_dir)
y_t /= np.linalg.norm(y_t)
if y_t @ R0[:, 1] < 0:
    y_t = -y_t
ang = math.atan2(float(np.cross(R0[:, 1], y_t) @ x), float(R0[:, 1] @ y_t))
rows = []
for a_deg in sorted({round(math.degrees(ang), 1), 10.0, 15.0, 20.0, 25.0, 30.0}, key=lambda v: abs(v - math.degrees(ang))):
    a = math.radians(a_deg) * (1 if ang >= 0 else -1) if a_deg != round(math.degrees(ang), 1) else ang
    Rr = roll(R0, a)
    yB = excursion(Rr)
    row = {"roll_deg": round(math.degrees(a), 1), "recoil_share_across_gap": round(float(abs(r_dir @ Rr[:, 1])), 3),
           "max_lateral_excursion_mm": round(yB[0] * 1000, 2),
           "room_left_mm at 5.6 mm opening": round((0.00563 - abs(yB[0]) - STRING_R) * 1000, 2)}
    # IK + collision for the rolled pose at the same pad, fingers closed (rolled while holding) and wide open
    q, pe, ae = P.arm.solve(q_arm0, p0, Rr, iters=400)
    row["ik_ok"] = bool(P.arm.good(pe, ae))
    P.sync(S, [p0])
    row["collision_closed"] = P.collision(q, CLOSED_PLAN) if row["ik_ok"] else None
    row["collision_wide_open_5.6mm"] = P.collision(q, 0.0056) if row["ik_ok"] else None
    row["wrist_joint7_change_deg"] = round(math.degrees(float(q[6] - q_arm0[6])), 1) if row["ik_ok"] else None
    row["joint_change_max_deg"] = round(math.degrees(float(np.max(np.abs(q - q_arm0)))), 1) if row["ik_ok"] else None
    # the roll as a path (10 steps), IK at each
    okpath = row["ik_ok"]
    qq = q_arm0.copy()
    for f in np.linspace(0, 1, 11)[1:]:
        qq, pe, ae = P.arm.solve(qq, p0, roll(R0, a * f), iters=200)
        if not P.arm.good(pe, ae) or P.collision(qq, CLOSED_PLAN):
            okpath = False
            break
    row["roll_path_ok (10 steps, IK + collision)"] = bool(okpath)
    rows.append(row)
out["B_roll_about_the_string"] = {"exact_roll_for_zero_crossing_deg": round(math.degrees(ang), 1), "variants": rows}
# C: wider opening, orientation as run: finger clearance to the other strings (held section +-20 mm excluded) and frame
P.sync(S, [p0])
crows = []
for w_mm in (5.6, 10, 15, 20, 25):
    hit = P.collision(q_arm0, w_mm / 1000)
    crows.append({"opening_per_finger_mm": w_mm, "planner_collision (string as obstacle, +-20 mm of the grip free)": hit,
                  "room_left_mm vs recorded excursion": round((w_mm / 1000 - abs(yA[0]) - STRING_R) * 1000, 2)})
out["C_wider_opening"] = crows
(HERE / "release_options.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
