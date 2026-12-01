r"""kdp_cross.py - SHORT PLANNER-ONLY check: could the selected dual placement (Panda 1 unchanged at (-0.30, 0.10), Panda 2 at
(0.35, 0.10) on a 0.70 m pedestal) support horizontal cross weaving later?  Crosses run along x between the C..-y holes
(x ~ -0.12, Panda 1's side) and the C..+y holes (x ~ +0.12, Panda 2's side).
  A  hole feed: each arm, an open-finger pose 30 mm outside the outer mouth of every cross hole on ITS side, string along the
     hole axis, collision-free (other arm parked); also the opposite side
  B  bed access: each arm, a closed pose 20 mm above the string plane over the bed (grid), string along x (weaving
     over/under mains), approach from above-ish; and both arms at the same y, 40 mm apart in x (cooperative handoff)
String geometry of the knot model is ignored (tail_check ignore); no mains are modelled here (open bed).
Output results/cross_feasibility.json
"""
import json
import math
import time

import mujoco
import numpy as np

import kdp_core as C
import kdp_run as KR


def main():
    t0 = time.time()
    pl = KR.placement()
    F = C.KS.Frame()
    pts = C.tail_points(F, lead=float(pl["lead_mm"]))
    apts = C.KS.chords_var(C.KS.anchor_curve(F), lambda a: C.KS.ANCHOR_SEG)
    base2, yaw2, bz2 = tuple(pl["base"]), math.radians(pl["yaw_deg"]), pl["base_z_m"]
    m, d = C.build_dual(F, pts, apts, base2, yaw2, bz2=bz2)
    mL, _ = C.build_dual(F, None, None, base2, yaw2, strings=False, bz2=bz2)
    P = C.Planner(m, d, mL)
    P.tail_check = "ignore"
    park = {1: np.array([1.6, 0, 0, -1.57079, 0, 1.57079, -0.7853]), 2: np.array([0.0, -0.6, 0.0, -2.6, 0.0, 2.0, 0.78])}
    zplane = C.KS.scene_fc.hole_world("C10-y")["entry"][2]
    out = {"A_hole_feed": {}, "B_bed": {}}
    for k in (1, 2):
        other = 2 if k == 1 else 1
        res = {}
        for side in ("-y", "+y"):
            ok = 0
            tot = 0
            for i in range(1, 20):
                try:
                    h = C.KS.scene_fc.hole_world(f"C{i:02d}{side}")
                except Exception:
                    continue
                tot += 1
                sd = C.unit(h["dir"])                       # into the bed
                pad = h["entry"] - sd * 0.030
                P.cfg = {other: (park[other], C.OPEN), k: (P.arm[k].home, C.OPEN)}
                got, _ = P.poses(k, pad, sd, C.OPEN, step=30, nmax=1)
                ok += bool(got)
            res[side] = f"{ok}/{tot}"
        out["A_hole_feed"][f"Panda {k}"] = res
        print("A", k, res, round(time.time() - t0), "s", flush=True)
    grid = [(x, y) for x in (-0.08, -0.04, 0.0, 0.04, 0.08) for y in (-0.12, -0.06, 0.0, 0.06, 0.12)]
    sd = np.array([1.0, 0, 0])
    zs = [C.unit(np.array([0, a_, -1.0])) for a_ in (-0.6, -0.3, 0.0, 0.3, 0.6)]
    reach = {1: set(), 2: set()}
    qs = {1: {}, 2: {}}
    for k in (1, 2):
        other = 2 if k == 1 else 1
        for (x, y) in grid:
            P.cfg = {other: (park[other], C.OPEN), k: (P.arm[k].home, C.OPEN)}
            got, _ = P.poses(k, np.array([x, y, zplane + 0.020]), sd, C.CLOSED_PLAN, zs=zs, nmax=1)
            if got:
                reach[k].add((x, y))
                qs[k][(x, y)] = got[0][2]
        out["B_bed"][f"Panda {k} reachable grid points (of {len(grid)})"] = len(reach[k])
    pairs = 0
    tried = 0
    for (x, y) in grid:
        a, b = (round(x - 0.02, 2), y), (round(x + 0.02, 2), y)
        if a in qs[1] or b in qs[2]:
            pass
        # both arms at the same y, Panda 1 at x-20 mm and Panda 2 at x+20 mm (string along x between them)
        pa, pb = np.array([x - 0.02, y, zplane + 0.02]), np.array([x + 0.02, y, zplane + 0.02])
        P.cfg = {1: (park[1], C.OPEN), 2: (park[2], C.OPEN)}
        g1, _ = P.poses(1, pa, sd, C.CLOSED_PLAN, zs=zs, nmax=1)
        if not g1:
            continue
        tried += 1
        P.cfg = {1: (g1[0][2], C.CLOSED_PLAN), 2: (park[2], C.OPEN)}
        g2, _ = P.poses(2, pb, sd, C.CLOSED_PLAN, zs=zs, nmax=1)
        pairs += bool(g2)
    out["B_bed"]["cooperative handoff over the bed (both hold, 40 mm apart in x), feasible/tried"] = f"{pairs}/{tried} (of {len(grid)})"
    out["placement"] = {"panda2_base": base2, "panda2_base_z_m": bz2, "yaw_deg": pl["yaw_deg"]}
    out["runtime_s"] = round(time.time() - t0, 1)
    (C.RES / "cross_feasibility.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
