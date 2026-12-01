r"""m10_entry_plan.py - PLANNER ONLY (no mj_step). M10-throat entry study at side_b_manual/after_T10B_branch1
(the Panda holds end B 75 mm behind its tip, clamp B holds the division on M08, clamp A waits OPEN at M10-throat).

A  the real M10-throat channel in the PHYSICS model (rays from the hole axis, collision geoms only): length, width,
   height along the whole channel; the straight-pass angle of a 1.25 mm string per channel axis.
B  entry lines through the channel's MID-DEPTH centre (m10_tilt_plan aimed at the entry centre, which wastes half the
   band), tilted down `tv` and sideways `th` (a square channel: the band applies per axis). For each line and hand
   roll: Panda IK + full-hand collision (closed fingers, solids only) at the pre-pose, along the push in 5 mm steps to
   the end of the push (tip 15 mm past clamp A's jaws - one stroke, no release), and the wide-release + 50 mm retreat.
C  the string on that line (straight cantilever from the fingers to the tip, real radius 0.625 mm, swept as a capsule
   of the model's own string geom) at every 1 mm of tip advance: clearance to every racket collision geom (channel
   walls, throat arm) and to the TF7000 (incl. clamp A's open jaws), and where the tip ends relative to clamp A's
   jaw centre.
    .venv\Scripts\python.exe six_mains\experimental\side_b_manual\m10_entry_plan.py
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa: E402  (mj_step disabled)
from m07_feasibility import CLOSED_PLAN, OPEN  # noqa: E402
import side_b_mains as X  # noqa: E402
from loop_access import load  # noqa: E402
from tf7000 import JAW  # noqa: E402

mj = F.mujoco
R_STR = 0.000625
PAST_JAWS = 0.015                 # four_mains B_INSIDE_PAST_CLAMP
WIDE_LIFT = 0.050
t0 = time.time()

run = X.SideBM10(str(X.OUT), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / "after_T10B_branch1.pkl")
S, P = run.S, run.P
m = S.model
d = mj.MjData(m)
d.qpos[:] = S.data.qpos
mj.mj_forward(m, d)
mj.mj_forward(m, S.data)
run.set_side("B")
S.active = "A"
lead = run.grip_point_arc()
h = run.h["M10-throat"]
E, Xe, u = np.asarray(h["entry"]), np.asarray(h["exit"]), np.asarray(h["dir"])
L = float((Xe - E) @ u)
z = np.array([0, 0, 1.0])
side = np.cross(u, z)
side /= np.linalg.norm(side)
upv = np.cross(side, u)
out = {"checkpoint": "side_b_manual/after_T10B_branch1", "lead_mm": round(lead * 1000, 1),
       "M10_throat": {"entry_mm": np.round(E * 1000, 1).tolist(), "dir": np.round(u, 4).tolist(), "length_mm": round(L * 1000, 2)}}

# ---------------- A: the channel --------------------------------------------------------------------------------
strg = set(S.string_geoms)
col = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in strg]
grp = m.geom_group.copy()
for g in range(m.ngeom):
    if not (m.geom_contype[g] | m.geom_conaffinity[g]) or g in strg:
        m.geom_group[g] = 5
mask = np.array([1, 1, 1, 1, 1, 0], dtype=np.uint8)
gid = np.zeros(1, dtype=np.int32)
rows = []
for s in np.linspace(0.0003, L - 0.0003, 13):
    p = E + u * s
    r = {"depth_mm": round(s * 1000, 1)}
    for k, v in (("+side", side), ("-side", -side), ("up", upv), ("down", -upv)):
        dist = mj.mj_ray(m, d, p, v, mask, 1, -1, gid)
        r[k] = round(dist * 1000, 2) if 0 <= dist < 0.05 else None
        r[k + "_geom"] = m.geom(int(gid[0])).name if 0 <= dist < 0.05 else None
    rows.append(r)
m.geom_group[:] = grp
w_in = min(r["+side"] + r["-side"] for r in rows if r["+side"] and r["-side"])
w_up = min(r["up"] + r["down"] for r in rows if r["up"] and r["down"])
off_side = np.mean([(r["+side"] - r["-side"]) / 2 for r in rows if r["+side"] and r["-side"]]) / 1000
off_up = np.mean([(r["up"] - r["down"]) / 2 for r in rows if r["up"] and r["down"]]) / 1000
out["M10_throat"].update({"min_width_in_plane_mm": w_in, "min_height_mm": w_up, "rays": rows,
                          "axis_offset_from_channel_centre_mm": [round(off_side * 1000, 2), round(off_up * 1000, 2)],
                          "straight_pass_deg_vertical": round(math.degrees(math.atan((w_up - 2000 * R_STR) / (L * 1000))), 2),
                          "straight_pass_deg_in_plane": round(math.degrees(math.atan((w_in - 2000 * R_STR) / (L * 1000))), 2),
                          "aim_rule_0.5mm_deg_vertical": round(math.degrees(math.atan((w_up - 2000 * R_STR - 0.5) / (L * 1000))), 2),
                          "aim_rule_0.5mm_deg_in_plane": round(math.degrees(math.atan((w_in - 2000 * R_STR - 0.5) / (L * 1000))), 2)})
print("A", json.dumps({k: v for k, v in out["M10_throat"].items() if k != "rays"}), flush=True)
C = E + u * (L / 2) + side * off_side + upv * off_up          # the channel's true mid-depth centre

# ---------------- groups for the string clearance -------------------------------------------------------------
groups = {"racket": [], "TF7000_clampA": [], "TF7000_other": [], "robot": [], "other": []}
for g in col:
    nm = m.geom(g).name or ""
    bn = m.body(m.geom_bodyid[g]).name
    if nm.startswith("racket"):
        groups["racket"].append(g)
    elif "clampA" in bn or "clampA" in nm:
        groups["TF7000_clampA"].append(g)
    elif bn.startswith("tf7000") or nm.startswith("tf7000"):
        groups["TF7000_other"].append(g)
    elif m.geom_bodyid[g] in S.robot:
        continue                                   # the hand is checked by the planner (B)
    else:
        groups["other"].append(g)
probe = m.geom("string_g0").id
half = float(m.geom_size[probe][1]) if m.geom_type[probe] == mj.mjtGeom.mjGEOM_CAPSULE else 0.0
rprobe = float(m.geom_size[probe][0])
ft = np.zeros(6)
jc = np.asarray(S.jaw_center())
out["clamp_A_jaw_centre_mm"] = np.round(jc * 1000, 1).tolist()
out["clamp_A_jaw_centre_from_inner_end_mm"] = round(float((jc - Xe) @ u) * 1000, 2)
tip_target = float((jc - E) @ u) + JAW[1] + PAST_JAWS          # tip depth past the entry, along u
out["tip_target_depth_mm"] = round(tip_target * 1000, 1)
jz = [float(S.data.geom_xpos[m.geom(f"tf7000_clampA_jaw{k}").id][2]) for k in (0, 1)]
out["clamp_A_jaw_z_range_mm"] = [round((min(jz) - JAW[2]) * 1000, 1), round((max(jz) + JAW[2]) * 1000, 1)]
out["clamp_A_jaw_gap_mm"] = round(float(np.linalg.norm(S.data.geom_xpos[m.geom("tf7000_clampA_jaw0").id]
                                                      - S.data.geom_xpos[m.geom("tf7000_clampA_jaw1").id])) * 1000 - 4.0, 2)
print("JAW", out["clamp_A_jaw_centre_mm"], out["clamp_A_jaw_z_range_mm"], out["clamp_A_jaw_gap_mm"], flush=True)


def string_clear(ut, tipdep):
    """String = straight line along ut through C; tip at depth tipdep (along u); from the tip back to the fingers."""
    tip = C + ut * ((tipdep - L / 2) / (ut @ u))
    best = {gname: (1.0, None) for gname in groups}
    for back in np.arange(half, lead - 0.004, 2 * half * 0.5):
        c = tip - ut * back
        zz = ut
        xx = np.cross(zz, [0.3, 0.5, 0.8])
        xx /= np.linalg.norm(xx)
        d.geom_xpos[probe] = c
        d.geom_xmat[probe] = np.column_stack([xx, np.cross(zz, xx), zz]).ravel()
        for gname, G in groups.items():
            for g in G:
                if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > 0.03:
                    continue
                v = mj.mj_geomDistance(m, d, probe, g, 0.03, ft) + rprobe - R_STR
                if v < best[gname][0]:
                    best[gname] = (v, m.geom(g).name, round(back * 1000, 1))
    return tip, best


def line_dir(tv, th):
    ut = u * 1.0 - upv * math.tan(math.radians(tv)) + side * math.tan(math.radians(th))
    return ut / np.linalg.norm(ut)


# ---------------- C first (cheap): the string along the whole insertion for each line ---------------------------
import os
TV = [float(x) for x in os.environ.get("M10_TV", "0,4,6,8,9,10,11,12").split(",")]
TH = [float(x) for x in os.environ.get("M10_TH", "-10,-7.5,-5,-2.5,0,2.5,5,7.5,10").split(",")]
lines = []
for tv in TV:
    for th in TH:
        ut = line_dir(tv, th)
        a_v = math.degrees(math.atan2(-(ut @ upv), ut @ u))
        a_h = math.degrees(math.atan2(ut @ side, ut @ u))
        band_v = (w_up - 2000 * R_STR) - L * 1000 * math.tan(math.radians(abs(a_v)))
        band_h = (w_in - 2000 * R_STR) - L * 1000 * math.tan(math.radians(abs(a_h)))
        worst = {gname: (1.0, None) for gname in groups}
        worst_where = {}
        for dep in np.arange(-0.006, tip_target + 1e-9, 0.001):
            tip, b = string_clear(ut, dep)
            for gname in groups:
                if b[gname][0] < worst[gname][0]:
                    worst[gname] = b[gname]
                    worst_where[gname] = round(dep * 1000)
        tip_end = C + ut * ((tip_target - L / 2) / (ut @ u))
        rel = tip_end - jc
        lines.append({"tv": tv, "th": th, "band_vertical_mm": round(band_v, 3), "band_in_plane_mm": round(band_h, 3),
                      "aim_rule_ok": bool(band_v >= 0.5 and band_h >= 0.5), "straight_pass": bool(band_v > 0 and band_h > 0),
                      "min_clear_mm": {k: (round(v[0] * 1000, 3), v[1], worst_where.get(k)) for k, v in worst.items()},
                      "tip_end_vs_jaw_centre_mm": {"along": round(float(rel @ u) * 1000, 1), "side": round(float(rel @ side) * 1000, 2),
                                                   "up": round(float(rel @ upv) * 1000, 2)}})
        print("C", json.dumps(lines[-1], default=str), flush=True)
out["string_lines"] = lines

# ---------------- B: the Panda along each line ------------------------------------------------------------------
P.model.geom_pos[P.caps] = [0, 0, -5.0]
P.strings_on = 0
ROLLS = [-60, -45, -30, -15, 0, 15, 30, 45, 60]


def solve_chain(pts, rot, q0):
    q, qs = None, []
    for pp in pts:
        seeds = [q] if q is not None else [q0] + list(P.arm.seeds)[:8]
        got, hit = None, None
        for sd in seeds:
            qq, pe, ae = P.arm.solve(sd, pp, rot, iters=300)
            if P.arm.good(pe, ae) and (q is None or np.max(np.abs(qq - q)) < 0.3):
                hit = P.collision(qq, CLOSED_PLAN)
                if hit is None:
                    got = qq
                    break
        if got is None:
            return None, (round(float((C - pp) @ u) * 1000), hit or "IK")
        q = got
        qs.append(q)
    return qs, None


hand = []
for ln in lines:
    if not ln["straight_pass"] or ln["min_clear_mm"]["racket"][0] < 0 or ln["min_clear_mm"]["TF7000_clampA"][0] < 0:
        continue                                   # the string itself would hit the racket / clamp A (C)
    ut = line_dir(ln["tv"], ln["th"])
    for roll in ROLLS:
        rot, n = run._rl_rot(ut, roll)
        tip0 = -0.006
        # pad on the line, `lead` behind the tip
        pad_of = lambda dep: C + ut * ((dep - L / 2) / (ut @ u)) - ut * lead  # noqa: E731
        first, why = solve_chain([pad_of(tip0)], rot, S.q_cmd)
        rec = {"tv": ln["tv"], "th": ln["th"], "roll": roll}
        if first is None:
            rec.update(ok=False, blocked=f"start pose: {why}")
            hand.append(rec)
            continue
        push, why = solve_chain([pad_of(dd) for dd in np.arange(tip0, tip_target + 1e-9, 0.005)] + [pad_of(tip_target)],
                                rot, first[0])
        if push is None:
            rec.update(ok=False, blocked=f"push: {why}")
            hand.append(rec)
            continue
        # approach: 50 mm back along the line, or 50 mm above the start pose
        appr = {}
        for nm_, p_ in (("along_line_50", pad_of(tip0) - ut * 0.05), ("above_50", pad_of(tip0) + z * 0.05)):
            qa, w_ = solve_chain([p_ + (pad_of(tip0) - p_) * t for t in np.linspace(0, 1, 6)], rot, first[0])
            appr[nm_] = qa is not None
        # retreat: wide open at the end pose, then 50 mm out along the approach normal n
        qe = push[-1]
        wide = X.fc_run_WIDE() if hasattr(X, "fc_run_WIDE") else OPEN
        hit_w = P.collision(qe, wide)
        ret, w_ = (None, "wide open") if hit_w else solve_chain([pad_of(tip_target) + n * s for s in np.linspace(0, WIDE_LIFT, 6)], rot, qe)
        rec.update(ok=bool(any(appr.values()) and ret is not None), approach=appr,
                   retreat=ret is not None, retreat_blocked=None if ret is not None else str(w_ if w_ else hit_w),
                   pad_end_out_of_entry_mm=round(float((E - pad_of(tip_target)) @ u) * 1000, 1))
        hand.append(rec)
        print("B", json.dumps(rec, default=str), flush=True)
out["hand"] = hand
good = []
for rec in hand:
    if not rec.get("ok"):
        continue
    ln = next(x for x in lines if x["tv"] == rec["tv"] and x["th"] == rec["th"])
    good.append({**rec, "band_v": ln["band_vertical_mm"], "band_h": ln["band_in_plane_mm"], "aim_rule_ok": ln["aim_rule_ok"],
                 "min_clear_mm": ln["min_clear_mm"], "tip_end_vs_jaw": ln["tip_end_vs_jaw_centre_mm"]})
out["feasible"] = good
out["wall_s"] = round(time.time() - t0)
print("FEASIBLE", json.dumps(good, default=str), flush=True)
(HERE / os.environ.get("M10_OUT", "m10_entry_plan.json")).write_text(json.dumps(out, indent=1, default=str))
