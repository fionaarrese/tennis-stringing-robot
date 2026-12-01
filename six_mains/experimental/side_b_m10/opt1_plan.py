r"""opt1_plan.py - PLANNER ONLY (2026-11-26, user task "Option 2 axial rotation -> Option 1 low-angle slack draw").

From side_b_m10r/after_T10B (C10: the Panda holds end B 75 mm behind its tip, pad ~110 mm out of M09-throat on the 9 deg
line, clamp B on M08, clamp A open at M10-throat, M09 unclamped).

Option 2 note (analytic, see HANGING_START_RESULTS): a roll about the M09->grip axis never reverses the held end's
direction, so it cannot reach the validated M10 start pose; any route needs tail >= |M09->pad at the pose| + pi R.

Option 1 route checked here (hand: full Panda IK + collision; held 75 mm: rigid, its direction tracked continuously):
  P  pre-lift straight up until the held end's lowest point is 5 mm over the handle top (as validated in try 9/10)
  D  draw slack: to the point DRAW_D out of M09-throat on a line rising DRAW_DEG (2 mm samples)
  O  over to OVER_Z above the validated entry pose, keeping the hand orientation
  F  flip over the top in the vertical plane: hand x (toward the tip) goes outward-up -> straight up -> toward M10
     (rotT, 9 deg down / 2.5 deg side / roll 15); the held end sweeps a vertical half-circle above the pad
  L  lower onto the entry pose
Rules: IK continuous, hand vs solids (closed fingers), held 75 mm >= 2 mm from every solid at every 3rd sample; the
pad's height over the handle while the held end is outward (D/O); tail angle at M09-throat during D (<= DRAW_DEG + 2).
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\opt1_plan.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE,
          SIX / "experimental" / "side_b_manual"):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa: E402  (mj_step disabled)
import m10_route_run as Q  # noqa: E402
from carry_plan4 import slerp, ang_deg  # noqa: E402
from loop_access import load  # noqa: E402

mj = F.mujoco
R_STR = 0.000625
run = Q.M10Route(str(Q.LOAD), HERE / "never_written", "_dry")
load(run, Q.OUT / "after_T10B.pkl")
S, P = run.S, run.P
m = S.model
d = mj.MjData(m)
d.qpos[:] = S.data.qpos
mj.mj_forward(m, d)
mj.mj_forward(m, S.data)
run.set_side("B")
run.use("M10-throat", "M10-head")
S.active = "A"
run.TV, run.TH, run.ROLL = 9.0, -2.5, 15.0
lead = run.grip_point_arc()
h9 = run.h["M09-throat"]
E9, din = np.asarray(h9["entry"]), np.asarray(h9["dir"])
p0 = S.pad().copy()
R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
strg = set(S.string_geoms)
solids = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in strg and m.geom_bodyid[g] not in S.robot]
probe = m.geom("string_g0").id
rprobe, half = float(m.geom_size[probe][0]), float(m.geom_size[probe][1])
ft = np.zeros(6)
P.model.geom_pos[P.caps] = [0, 0, -5.0]
P.strings_on = 0


def seg_clear(a0, t, L):
    best = (1.0, None)
    xx = np.cross(t, [0.3, 0.5, 0.8]); xx /= np.linalg.norm(xx)
    for s_ in np.arange(half, L, half):
        c = a0 + t * s_
        d.geom_xpos[probe] = c
        d.geom_xmat[probe] = np.column_stack([xx, np.cross(t, xx), t]).ravel()
        for g in solids:
            if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > 0.03:
                continue
            v = mj.mj_geomDistance(m, d, probe, g, 0.03, ft) + rprobe - R_STR
            if v < best[0]:
                best = (v, m.geom(g).name)
    return best


E10, u10, L10, ut10, C10 = run._line()
rotT, _ = run._rl_rot(ut10, 15.0)
pre = run._pad_for(-Q.R.PRE, lead)
tip_dir0 = R0[:, 0] if R0[:, 0] @ (-din) > 0 else -R0[:, 0]
rows, ok = [], None
for draw_deg in (16.0, 14.0, 18.0):
    for draw_d in (0.160, 0.150):
        for over_z in (0.060, 0.090):
            a = math.radians(draw_deg)
            dl = -din * math.cos(a) + np.array([0, 0, 1.0]) * math.sin(a)
            dl /= np.linalg.norm(dl)
            lift = 0.0637                                       # the validated pre-lift (try 9 / 10)
            pP = p0 + np.array([0, 0, lift])
            pD = E9 + dl * draw_d
            pO = pre + np.array([0, 0, over_z])
            # flip: hand x -> up -> toward M10 (rotation in the vertical plane: about the horizontal axis across it)
            xT = rotT[:, 0] if rotT[:, 0] @ ut10 > 0 else -rotT[:, 0]
            axis = np.cross(tip_dir0, xT); axis[2] = 0.0
            ax_h = np.cross(np.array([0, 0, 1.0]), tip_dir0); ax_h /= np.linalg.norm(ax_h)    # horizontal, across the tail
            Rup = None
            for sgn in (1, -1):
                th = sgn * math.radians(90.0 - math.degrees(math.asin(np.clip(tip_dir0[2], -1, 1))))
                K = np.array([[0, -ax_h[2], ax_h[1]], [ax_h[2], 0, -ax_h[0]], [-ax_h[1], ax_h[0], 0]])
                Rr = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
                cand = Rr @ R0
                xc = cand[:, 0] if cand[:, 0] @ tip_dir0 * 0 + 1 else cand[:, 0]
                if abs((Rr @ tip_dir0)[2]) > 0.95:
                    Rup = cand
                    break
            legs = [("P pre-lift", p0, pP, R0, R0), ("D draw", pP, pD, R0, R0), ("O over", pD, pO, R0, R0),
                    ("F1 flip to up", pO, pO, R0, Rup), ("F2 flip to M10", pO, pO, Rup, rotT), ("L lower", pO, pre, rotT, rotT)]
            poses = []
            for name, a_, b_, Ra, Rb in legs:
                n_ = max(2, int(max(np.linalg.norm(b_ - a_) / 0.002, ang_deg(Ra, Rb) / 2)))
                poses += [(name, a_ + (b_ - a_) * t, slerp(Ra, Rb, t)) for t in np.linspace(0, 1, n_)[1:]]
            rec = {"draw_deg": draw_deg, "draw_d_mm": round(draw_d * 1000), "over_z_mm": round(over_z * 1000), "samples": len(poses)}
            q, why, lmin, tprev, tail_ang_max = S.q_cmd.copy(), None, (1.0, None, None), tip_dir0.copy(), 0.0
            for k, (name, pp, Rq) in enumerate(poses):
                q2, pe, ae = P.arm.solve(q, pp, Rq, iters=300)
                if not P.arm.good(pe, ae) or np.max(np.abs(q2 - q)) > 0.3:
                    why = f"IK in {name} ({k}/{len(poses)})"
                    break
                hit = P.collision(q2, Q.CLOSED_PLAN)
                if hit:
                    why = f"hand in {name} ({k}/{len(poses)}): {hit}"
                    break
                tdir = Rq[:, 0] if Rq[:, 0] @ tprev > 0 else -Rq[:, 0]
                tprev = tdir
                if name.startswith("D"):
                    v = pp - E9
                    tail_ang_max = max(tail_ang_max, math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))))
                if k % 3 == 0 and not name.startswith("P"):
                    lc = seg_clear(pp + tdir * 0.010, tdir, lead - 0.010)
                    if lc[0] < lmin[0]:
                        lmin = (lc[0], lc[1], name)
                    if lc[0] < 0.002:
                        why = f"held 75 mm {lc[0] * 1000:.1f} mm from {lc[1]} in {name} ({k}/{len(poses)})"
                        break
                q = q2
            rec.update(ok=why is None, why=why, held_min_mm=round(lmin[0] * 1000, 1), held_min_where=lmin[1:],
                       tail_angle_at_M09_in_draw_max_deg=round(tail_ang_max, 1))
            rows.append(rec)
            print(json.dumps(rec, default=str), flush=True)
            if why is None:
                ok = rec
                break
        if ok:
            break
    if ok:
        break
(HERE / "opt1_plan.json").write_text(json.dumps({"lead_mm": round(lead * 1000, 1), "rows": rows, "ok": ok}, indent=1, default=str))
print("OK", json.dumps(ok, default=str))
