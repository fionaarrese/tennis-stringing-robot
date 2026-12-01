r"""kpr_panda_plan.py - PLANNER ONLY (no physics): can one Panda with the slim V-groove fingertips make the double
half hitch's passages at the experimental tie-off (outside the frame, +x side of the head, C15+y / C16+y-C17+y)?

Uses the knot physics model itself (racket at 270 deg, machine at its keyframe pose, experimental grommet, anchor and the
designed knot in place) for IK (ms_core.Arm, pad site) and full hand/arm collision (closed fingers when holding, open for
a regrasp). The string is held along the hand x axis (across the pads); the approach axis z is sampled all round the
string (15 deg). For each under-anchor passage of the DHH (hitch 1 at ua, hitch 2 at ua2), both directions (+V: from
below the string plane up, -V: from above down - the mirrored knot):
  POKE  tip 12 mm past the anchor, the hand LEAD behind the tip (40 / 60 / 80 mm); the held lead must clear the frame,
        grommet and machine by 0.3 mm (the anchor gap itself is the passage)
  REGRASP the poked tip (25 mm past the anchor) 8 mm behind it, fingers open (1.5 mm each side), no hand contact with
        the anchor, the frame, the grommet or the machine
    .venv\Scripts\python.exe six_mains\experimental\knot_physics_refined\kpr_panda_plan.py
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kpr_test as T  # noqa: E402
import ms_core  # noqa: E402
from main_string_run import OPEN, CLOSED_PLAN  # noqa: E402

import os
if os.environ.get("KPR_SITE") == "minus":           # mirrored site on the robot side of the head
    T.KS.HOLE_T, T.KS.HOLE_A0, T.KS.HOLE_A1 = "C15-y", "C16-y", "C17-y"
t = T.Test("dhh_g", "_plan")
m, d0 = t.m, t.d
F = t.F
arm = ms_core.Arm(m)
dc = mujoco.MjData(m)
link0 = m.body("link0").id
robot = {b for b in range(m.nbody) if m.body_rootid[b] == link0}
rgeoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in robot]
solids = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and m.geom_bodyid[g] not in robot
          and g not in t.str and m.geom(g).name != "floor"]
probe = t.tg[40]                                         # a 1.5 mm string piece used as a distance probe
pr_half = m.geom_size[probe][1]
ft = np.zeros(6)


def collide(q, finger, allow_strings=False):
    global dc
    dc.qpos[:] = d0.qpos
    dc.qpos[arm.qadr] = q
    dc.qpos[arm.fadr] = finger
    try:
        mujoco.mj_forward(m, dc)
    except mujoco.FatalError:
        dc = mujoco.MjData(m)                    # a failed forward leaves the arena unusable: fresh data
        return "arm deep in solids (contact overflow)"
    for c in dc.contact[:dc.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        r1, r2 = b1 in robot, b2 in robot
        if r1 and r2:
            return "self"
        if r1 or r2:
            o = c.geom2 if r1 else c.geom1
            if o in t.str:
                if o in set(t.ag) or not allow_strings:
                    return f"{m.body(b1 if r1 else b2).name} on {'anchor' if o in set(t.ag) else 'tail'}"
                continue
            if m.geom(o).name == "floor" and link0 in (b1, b2):
                continue
            return f"{m.body(b1 if r1 else b2).name} on {m.geom(o).name}"
    return None


def lead_clear(a, b):
    """min gap of the held string a->b to frame / grommet / machine (probe capsules along it)."""
    tdir = (b - a) / np.linalg.norm(b - a)
    xx = np.cross(tdir, [0.3, 0.5, 0.8]); xx /= np.linalg.norm(xx)
    best = 1.0
    for s in np.arange(pr_half, np.linalg.norm(b - a), pr_half * 2):
        c = a + tdir * s
        dc.qpos[:] = d0.qpos
        mujoco.mj_kinematics(m, dc) if s == pr_half else None
        dc.geom_xpos[probe] = c
        dc.geom_xmat[probe] = np.column_stack([xx, np.cross(tdir, xx), tdir]).ravel()
        for g in solids:
            if np.linalg.norm(dc.geom_xpos[g] - c) - m.geom_rbound[g] > 0.01:
                continue
            best = min(best, mujoco.mj_geomDistance(m, dc, probe, g, 0.01, ft))
    return best


SEEDS = []


def pose_search(pad, sdir, finger, allow_strings, lead_seg=None):
    """any approach about the string axis with IK + no collision (+ lead clearance)."""
    reasons = {}
    for ang in np.arange(0, 360, 15):
        e1 = np.cross(sdir, [0.0, 0.0, 1.0]) if abs(sdir[2]) < 0.9 else np.cross(sdir, [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(sdir, e1)
        z = math.cos(math.radians(ang)) * e1 + math.sin(math.radians(ang)) * e2
        R = np.column_stack([sdir, np.cross(z, sdir), z])
        ok = None
        for seed in SEEDS[-3:] + arm.seeds[:6]:
            q, pe, ae = arm.solve(seed, pad, R, iters=300)
            if not arm.good(pe, ae):
                continue
            hit = collide(q, finger, allow_strings)
            if hit:
                reasons[hit.split(" on ")[-1]] = reasons.get(hit.split(" on ")[-1], 0) + 1
                continue
            ok = q
            SEEDS.append(q)
            break
        if ok is None:
            reasons.setdefault("no IK", 0)
            continue
        if lead_seg is not None:
            gap = lead_clear(*lead_seg)
            if gap < 0.0003:
                reasons["held lead on frame/grommet"] = reasons.get("held lead on frame/grommet", 0) + 1
                continue
            return {"ok": True, "approach_deg": int(ang), "approach_z": np.round(z, 2).tolist(), "lead_gap_mm": round(gap * 1000, 2)}
        return {"ok": True, "approach_deg": int(ang), "approach_z": np.round(z, 2).tolist()}
    return {"ok": False, "blocked_by": reasons}


rows = []
for name, ua in (("hitch 1", -0.6), ("hitch 2", -5.2)):
    P0 = F.world(np.array([[ua, 0.0, -1.65]]) * 1e-3)[0]            # under the anchor (passage point)
    for sgn in (-1, 1):
        sdir = F.v * sgn
        SEEDS.clear()
        for L in (0.040, 0.060, 0.080):
            tip = P0 + sdir * 0.012
            pad = tip - sdir * L
            r = pose_search(pad, sdir, CLOSED_PLAN, allow_strings=True, lead_seg=(pad + sdir * 0.006, P0 - sdir * 0.003))
            rows.append({"passage": name, "dir": "+V (up)" if sgn > 0 else "-V (down)", "step": "poke", "lead_mm": int(L * 1000), **r})
            print(json.dumps(rows[-1]), flush=True)
            if r["ok"]:
                break
        for over, behind in ((0.012, 0.006), (0.018, 0.008), (0.025, 0.008)):
            tip = P0 + sdir * over
            pad = tip - sdir * behind
            r = pose_search(pad, sdir, OPEN, allow_strings=True)
            rows.append({"passage": name, "dir": "+V (up)" if sgn > 0 else "-V (down)",
                         "step": f"regrasp: tip {over * 1000:.0f} mm past the anchor, pad {behind * 1000:.0f} mm behind it", **r})
            print(json.dumps(rows[-1]), flush=True)
(T.RES / ("panda_plan_minus_site.json" if os.environ.get("KPR_SITE") == "minus" else "panda_plan.json")).write_text(json.dumps(rows, indent=1))
