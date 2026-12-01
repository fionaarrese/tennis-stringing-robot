r"""single_stroke_plan.py - PLANNER ONLY (mj_step disabled; reads a checkpoint; writes single_stroke_plan.json here).
M05 single-stroke insertion (user, 2026-11-24): can the Panda push end A 38.7 mm into M05-throat in ONE continuous
push (no release / regrasp), with the existing hand and V-groove fingertips?

Model of a single stroke: the tip enters M05-throat along a direction u inside the channel's straight-pass cone
(hole_channel.txt: 4 x 4 mm, 12.7 mm long -> 12.2 deg; aim band >= 0.5 mm -> |angle| <= 10 deg). The free string
between the entry and the pad follows a fixed path C(s) (s = arc length out of the entry): straight along u, or a
constant-curvature arc (radius R, bending toward phi about u) tangent to u at the entry. The pad slides down C with the
hand tangent to C (continuous reorientation for an arc), roll = the approach direction about the string. With a grip
lead L (pad -> tip), a stroke from "tip 6 mm before the entry" to "tip 38.7 mm in" needs every pad position
s in [L - 38.7, L + 6] mm to be: IK-reachable on one continuous chain, free of solids (full Panda collision geometry,
closed fingers), >= 3.5 mm (planner) from the residual M08-M07 loop and >= 10 mm from all other string (the worked
tail tip -> M06-throat + 20 mm is the held string, as in G5b). So the longest valid s-run [a, b] on C gives the
deepest single stroke: depth_max = b - a - 6 mm (lead b - 6).
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\single_stroke_plan.py [m06_long|m06]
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
from m07_feasibility import CLOSED_PLAN, unit  # noqa: E402
import m06_test as M6  # noqa: E402
from nhf_test import V  # noqa: E402
from loop_access import load  # noqa: E402

mj = F.mujoco
T0 = time.time()
CKD = sys.argv[1] if len(sys.argv) > 1 else "m06_long"
TARGET, PRE = 38.7, 6.0                       # mm
NEED = TARGET + PRE                           # contiguous pad travel a single stroke needs (mm)
S_GRID = np.arange(4.0, 100.1, 2.0)           # pad position along the free path (mm out of the entry)
ROLLS = tuple(range(0, 360, 30))
L5, HW, SD = 12.7, 4.0, 1.25
EI = 0.1917 * 0.0025                          # N m^2 (model bending stiffness, step_L_feasibility)

run = M6.M06Run(str(M6.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / CKD / "after_G5a.pkl")
S, P = run.S, run.P
h5 = run._rl_h("M05-throat")
E5, ax_out = np.asarray(h5["entry"]), -np.asarray(h5["dir"])
q_hold = S.q_cmd.copy()
lead_now = run.grip_point_arc()
skip = run._tail_skip(0.020)
run._rl_place(skip)                            # string capsules once (the measured string minus the worked tail)
CAPS_POS = P.model.geom_pos[P.caps].copy()
CAPS_QUAT = P.model.geom_quat[P.caps].copy()
ON = P.strings_on
SEEDS = [q_hold] + list(P.arm.seeds)[:8]


def caps_on():
    P.model.geom_pos[P.caps] = CAPS_POS
    P.model.geom_quat[P.caps] = CAPS_QUAT
    P.strings_on = ON


def solids(q):
    P.model.geom_pos[P.caps] = [0, 0, -5.0]
    P.strings_on = 0
    try:
        return P.collision(q, CLOSED_PLAN)
    except mj.FatalError as e:
        return f"overflow {e}"


def gaps(q):
    caps_on()
    o_, x_ = run._g4_gaps([q], CLOSED_PLAN, skip)[:2]
    return o_, x_


def angle_ok(u):
    a = math.degrees(math.acos(np.clip(u @ ax_out, -1, 1)))
    return a, round((HW - SD) - L5 * math.tan(math.radians(a)), 2)


def path(u, R, phi):
    """C(s), tangent(s) for s in mm: straight (R None) or an arc of radius R (mm) bending toward phi about u."""
    if R is None:
        return lambda s: (E5 + u * s / 1000, u)
    e1 = unit(np.cross(u, [0, 0, 1.0]))          # in the string plane, sideways
    e2 = np.cross(e1, u)                          # out of the plane
    n = math.cos(math.radians(phi)) * e1 + math.sin(math.radians(phi)) * e2

    def c(s):
        th = s / R
        return E5 + (u * R * math.sin(th) + n * R * (1 - math.cos(th))) / 1000, unit(u * math.cos(th) + n * math.sin(th))
    return c


def chain(cfun, roll):
    """IK on one continuous chain over S_GRID, starting at the reachable point nearest the current pad; per point:
    None (IK / jump) or q."""
    order_mid = int(np.argmin(np.abs(S_GRID - lead_now * 1000 - PRE)))
    qs = [None] * len(S_GRID)
    p, t = cfun(S_GRID[order_mid])
    rot, _ = run._rl_rot(-t, roll)
    for sd in SEEDS:
        q, pe, ae = P.arm.solve(sd, p, rot, iters=300)
        if P.arm.good(pe, ae):
            qs[order_mid] = q
            break
    if qs[order_mid] is None:                    # try other starts
        for i in range(len(S_GRID)):
            p, t = cfun(S_GRID[i])
            rot, _ = run._rl_rot(-t, roll)
            for sd in SEEDS[:3]:
                q, pe, ae = P.arm.solve(sd, p, rot, iters=300)
                if P.arm.good(pe, ae):
                    qs[i], order_mid = q, i
                    break
            if qs[order_mid] is not None:
                break
        if qs[order_mid] is None:
            return qs
    for rng_ in (range(order_mid + 1, len(S_GRID)), range(order_mid - 1, -1, -1)):
        prev = qs[order_mid]
        for i in rng_:
            p, t = cfun(S_GRID[i])
            rot, _ = run._rl_rot(-t, roll)
            q, pe, ae = P.arm.solve(prev, p, rot, iters=200)
            if not P.arm.good(pe, ae) or np.max(np.abs(q - prev)) > 0.3:
                break                                # the chain is broken: no continuous trajectory past here
            qs[i] = prev = q
    return qs


def evaluate(cfun, roll):
    qs = chain(cfun, roll)
    flag, why = [], []
    for q in qs:
        if q is None:
            flag.append(False); why.append("IK")
            continue
        h = solids(q)
        if h:
            flag.append(False); why.append(h)
            continue
        flag.append(True); why.append(None)
    # longest solid-free run, then the gaps inside it (gaps are the expensive part)
    best = (0, 0, 0)
    i = 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j + 1 < len(flag) and flag[j + 1]:
                j += 1
            if S_GRID[j] - S_GRID[i] > best[0]:
                best = (S_GRID[j] - S_GRID[i], i, j)
            i = j + 1
        else:
            i += 1
    res = {"solid_free_run_mm": [float(S_GRID[best[1]]), float(S_GRID[best[2]])] if best[0] > 0 else None,
           "blocked_below": why[best[1] - 1] if best[0] > 0 and best[1] > 0 else None,
           "blocked_above": why[best[2] + 1] if best[0] > 0 and best[2] + 1 < len(why) else None}
    if best[0] <= 0:
        res["depth_max_mm"] = 0.0
        return res, qs
    # gaps on the run; shrink to the longest sub-run that keeps the exception and the 10 mm margin
    g = {}
    for k in range(best[1], best[2] + 1):
        g[k] = gaps(qs[k])
    okk = [k for k in range(best[1], best[2] + 1) if g[k][0] >= M6.LOOP_EXC and g[k][1] >= V.PATH_MARGIN]
    sub, cur = (0, None, None), None
    for k in range(best[1], best[2] + 2):
        if k in okk:
            cur = k if cur is None else cur
        else:
            if cur is not None and S_GRID[k - 1] - S_GRID[cur] >= sub[0]:
                sub = (S_GRID[k - 1] - S_GRID[cur], cur, k - 1)
            cur = None
    if sub[1] is None:
        res["depth_max_mm"] = 0.0
        res["gap_limited"] = "no point with the exception / 10 mm margin"
        return res, qs
    a, b = float(S_GRID[sub[1]]), float(S_GRID[sub[2]])
    res.update({"valid_run_mm": [a, b], "depth_max_mm": round(max(0.0, b - a - PRE), 1), "lead_for_max_mm": round(b - PRE, 1),
                "min_gap_residual_loop_mm": round(min(g[k][0] for k in range(sub[1], sub[2] + 1)) * 1000, 1),
                "min_gap_other_string_mm": round(min(g[k][1] for k in range(sub[1], sub[2] + 1)) * 1000, 1),
                "gap_limited": (b - a) < best[0] - 1e-9})
    return res, qs


def main():
    fams = []
    for yaw in (-10, -8, -6, -4, -2, 0, 2, 4, 6, 8):
        for pitch in (-8, -4, 0, 4, 8):
            u = M6.rot_dir(ax_out, yaw, pitch)
            a, band = angle_ok(u)
            if band >= 0.5:
                fams.append({"yaw": yaw, "pitch": pitch, "angle_deg": round(a, 1), "aim_band_mm": band, "R": None, "phi": None})
    for yaw in (-10, -8, -6, -4, 0):
        u = M6.rot_dir(ax_out, yaw, 0)
        a, band = angle_ok(u)
        for R in (60.0, 100.0, 160.0):
            for phi in range(0, 360, 45):
                fams.append({"yaw": yaw, "pitch": 0, "angle_deg": round(a, 1), "aim_band_mm": band, "R": R, "phi": phi})
    OUT = {"checkpoint": f"{CKD}/after_G5a", "lead_now_mm": round(lead_now * 1000, 1), "need_contiguous_pad_travel_mm": NEED,
           "s_grid_mm": [float(S_GRID[0]), float(S_GRID[-1]), 2.0], "rolls": ROLLS, "families": len(fams), "rows": []}
    print(f"{len(fams)} families x {len(ROLLS)} rolls, lead now {lead_now * 1000:.1f} mm", flush=True)
    best_all = None
    for fi, fm in enumerate(fams):
        u = M6.rot_dir(ax_out, fm["yaw"], fm["pitch"])
        cfun = path(u, fm["R"], fm["phi"])
        best = None
        for roll in ROLLS:
            res, _ = evaluate(cfun, roll)
            res["roll"] = roll
            if best is None or res["depth_max_mm"] > best["depth_max_mm"]:
                best = res
        row = {**fm, "best": best}
        OUT["rows"].append(row)
        if best_all is None or best["depth_max_mm"] > best_all["best"]["depth_max_mm"]:
            best_all = row
        print(json.dumps(row, default=float), f"t={time.time() - T0:.0f}s", flush=True)
        if fi % 10 == 9:
            (HERE / f"single_stroke_plan_{CKD}.json").write_text(json.dumps(OUT, indent=1, default=float))

    OUT["best"] = best_all
    if best_all and best_all["best"].get("lead_for_max_mm"):
        Lb = best_all["best"]["lead_for_max_mm"] / 1000
        OUT["best_buckling_free_span_N"] = round(2.046 * math.pi ** 2 * EI / (Lb + PRE / 1000) ** 2, 2)
    OUT["wall_s"] = round(time.time() - T0)
    (HERE / f"single_stroke_plan_{CKD}.json").write_text(json.dumps(OUT, indent=1, default=float))
    print("BEST", json.dumps(best_all, default=float), "wall", OUT["wall_s"], flush=True)


if __name__ == "__main__":
    main()
