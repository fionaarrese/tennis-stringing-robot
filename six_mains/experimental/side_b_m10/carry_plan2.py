r"""carry_plan2.py - PLANNER ONLY. T10M try 2 (9 / -2.5 / roll 15, via 120 mm above) stopped on the string-support
limit (0.625 mm on tf7000_lip_throat_L): the via put the hand ~156 mm from M09-throat with only ~160 mm of tail.
New rule for the carry: along the WHOLE planned path the pad stays <= SLACK_MAX from M09-throat's entry, the hand
never rises more than DZ_MAX above the start pose.

Candidates per (line, roll) from m10_entry_plan_focus.json:
  direct goto to the start pose; goto to dz above it (20 .. 80 mm) + lowering; goto to s back along the line
  (20 / 35 / 50 mm) + push-in along the line; two-stage: a mid waypoint (half-way, hand half-turned, +dz) then goto.
    .venv\Scripts\python.exe six_mains\experimental\side_b_m10\carry_plan2.py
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

SLACK_MAX = 0.125
foc = json.loads((SIX / "experimental" / "side_b_manual" / "m10_entry_plan_focus.json").read_text())
cands = sorted({(g["tv"], g["th"], g["roll"]) for g in foc["feasible"] if g["tv"] >= 8}, key=lambda c: (abs(c[0] - 8.5), abs(c[2])))
run = R.M10Tilt(str(R.LOAD), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_T10B_branch1.pkl")
S, P = run.S, run.P
F.mujoco.mj_forward(S.model, S.data)
run.set_side("B")
run.use("M10-throat", "M10-head")
S.active = "A"
lead = run.grip_point_arc()
q0 = S.q_cmd.copy()
p0 = S.pad().copy()
R0 = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
M9 = np.asarray(run.h["M09-throat"]["entry"])


def half_rot(Ra, Rb):
    Rr = Ra.T @ Rb
    ang = np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return Ra.copy()
    ax = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
    if np.linalg.norm(ax) < 1e-9:                 # 180 deg: axis from the symmetric part
        w, v = np.linalg.eigh((Rr + Rr.T) / 2)
        ax = v[:, np.argmax(w)]
    ax /= np.linalg.norm(ax)
    a = ang / 2
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return Ra @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K)


def metrics(qs, z0):
    ds, zs, tips = [], [], []
    for q in qs[::3] + [qs[-1]]:
        p, Rm = P.arm.fk(q)
        ds.append(np.linalg.norm(p - M9))
        zs.append(p[2] - z0)
        tips.append(p + Rm[:, 0] * lead)
    return max(ds), max(zs), min(t[2] for t in tips)


rows, ok = [], []
for tv, th, roll in cands:
    run.TV, run.TH, run.ROLL = tv, th, roll
    E, u, L, ut, C = run._line()
    rot, n = run._rl_rot(ut, roll)
    pre = run._pad_for(-R.PRE, lead)
    opts = [("direct", None, None)] + [("above", d_, None) for d_ in (0.02, 0.035, 0.05, 0.065, 0.08)] + \
           [("back", s_, None) for s_ in (0.02, 0.035, 0.05)] + [("mid", d_, None) for d_ in (0.0, 0.03, 0.06)]
    for kind, v, _ in opts:
        rec = {"tv": tv, "th": th, "roll": roll, "kind": kind, "v_mm": None if v is None else round(v * 1000)}
        try:
            run._sync(pre, R.CLOSED_PLAN)
            if kind == "direct":
                segs = P.goto(q0, pre, rot, R.CLOSED_PLAN, "carry")
                qs = [q for _, s in segs for q in s]
            elif kind == "above":
                segs = P.goto(q0, pre + [0, 0, v], rot, R.CLOSED_PLAN, "carry")
                qs = [q for _, s in segs for q in s]
                qs += list(P.line(qs[-1], pre, rot, R.CLOSED_PLAN, "lower"))
            elif kind == "back":
                segs = P.goto(q0, pre - ut * v, rot, R.CLOSED_PLAN, "carry")
                qs = [q for _, s in segs for q in s]
                qs += list(P.line(qs[-1], pre, rot, R.CLOSED_PLAN, "in along the line"))
            else:
                mid = (p0 + pre) / 2 + [0, 0, v]
                rm = half_rot(R0, rot)
                s1 = P.goto(q0, mid, rm, R.CLOSED_PLAN, "carry 1")
                qs = [q for _, s in s1 for q in s]
                s2 = P.goto(qs[-1], pre, rot, R.CLOSED_PLAN, "carry 2")
                qs += [q for _, s in s2 for q in s]
            dmax, zmax, tipz = metrics(qs, pre[2])
            rec.update(planned=True, pad_to_M09_throat_max_mm=round(dmax * 1000, 1), rise_max_mm=round(zmax * 1000, 1),
                       tip_lowest_z_mm=round(tipz * 1000, 1), ok=bool(dmax <= SLACK_MAX), n=len(qs))
        except Exception as e:
            rec.update(planned=False, ok=False, why=str(e)[:140])
        rows.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["ok"]:
            ok.append(rec)
    if len(ok) >= 4:
        break
ok.sort(key=lambda r: r["pad_to_M09_throat_max_mm"])
(HERE / "carry_plan2.json").write_text(json.dumps({"lead_mm": round(lead * 1000, 1), "slack_max_mm": SLACK_MAX * 1000,
                                                   "rows": rows, "ok": ok}, indent=1))
print("OK", json.dumps(ok))
