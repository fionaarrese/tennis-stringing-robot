r"""kdp_place2.py - PLANNER ONLY, joint placement + handoff poses. kdp_place.py (Panda 1 on its single-Panda push plan) found
no Panda 2 base: both hands approach horizontally from the same (+U, +W) quadrant and their wrists collide. Here Panda 1's
push pose is re-planned together with Panda 2 (any horizontal-ish approach, the two hands on different sides).
Per Panda 2 base and push depth (tip at V = -depth, Panda 1 pad at V +30, lead = depth + 30):
  P1 options: pad V +30 (push end) and V +30+depth+15 (start), string along -V, approach z sampled (15 deg, tilt 0/+-25 deg),
              straight descent start -> end, Panda 2 away (its first IK candidate pose is ignored in this check)
  P2 options: open-finger grasp 10/20 mm above the tip, straight 100 mm approach
  pairs:      P2 grasp vs P1 push end (collision, clearance), P1 open + 60 mm straight retreat with P2 closed,
              P2 pull to a pull-through point with P1 retreated
String contacts ignored (checked live in physics). Output results/placement2.json
"""
import json
import math
import time

import mujoco
import numpy as np

import kdp_core as C

PULL_TO = [(-141, 141), (-120, 160), (-160, 120), (-100, 120), (-150, 60), (-170, 40)]
import os
BASES = [tuple(float(v) for v in b.split(":")) for b in os.environ.get("KDP_BASES", "-0.35:0.7,-0.25:0.8,-0.45:0.6,-0.65:0.55,-0.65:-0.3,-0.75:-0.2,-0.55:-0.4,-0.85:0.1").split(",")]
HEIGHTS = [float(x) for x in os.environ.get("KDP_BZ", "0.70,0.85").split(",")]
DEPTHS = [int(x) for x in os.environ.get("KDP_DEPTHS", "80").split(",")]


def main():
    t0 = time.time()
    F = C.KS.Frame()
    pts = C.tail_points(F)
    apts = C.KS.chords_var(C.KS.anchor_curve(F), lambda a: C.KS.ANCHOR_SEG)
    m, d = C.build_dual(F, pts, apts, BASES[0], 0.0)
    mL, _ = C.build_dual(F, None, None, BASES[0], 0.0, strings=False)
    P = C.Planner(m, d, mL)
    P.tail_check = "ignore"
    ped = m.geom("p2_pedestal").id
    others = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in P.rgeom[1]
              and g not in P.rgeom[2] and g != ped and m.geom(g).name != "floor" and g not in P.tail and g not in P.anchor]
    L = lambda u, v, w: F.world(np.array([[u, v, w]]) * 1e-3)[0]   # noqa: E731
    P0 = L(C.UA, 0, -1.65)
    sdir = -F.v
    park2 = np.array([0.0, -0.6, 0.0, -2.6, 0.0, 2.0, 0.78])          # Panda 2 folded (for Panda 1's own checks)
    park1 = np.array([1.6, 0, 0, -1.57079, 0, 1.57079, -0.7853])
    ft = np.zeros(6)
    out = []

    def zset(tilts=(0, 25, -25), step=15):
        zs = []
        for tl in tilts:
            for a in np.arange(0, 360, step):
                h = math.cos(math.radians(a)) * F.u + math.sin(math.radians(a)) * F.w
                zs.append(C.unit(h * math.cos(math.radians(tl)) + F.v * math.sin(math.radians(tl))))
        return zs

    # Panda 1 options do not depend on Panda 2's base (except collision with Panda 2, checked in the pairs)
    P1opt = {}
    for depth in DEPTHS:
        pad_e = L(C.UA, 30, -1.65)
        pad_s = L(C.UA, 30 + depth + 15, -1.65)
        P.cfg = {1: (park1, C.OPEN), 2: (park2, C.OPEN)}
        C.set_p2_base(m, (2.0, 2.0), 0.0)
        C.set_p2_base(mL, (2.0, 2.0), 0.0)
        res = []
        for z in zset():
            R = C.rot(sdir, z)
            q_e = P.ik(1, pad_e, R, [P.arm[1].home] + P.rand[1][:5] + P.arm[1].seeds[:4])
            if q_e is None or P.collide(1, q_e, C.CLOSED_PLAN):
                continue
            q_s = P.ik_cont(1, pad_s, R, q_e, jump=1.0)
            if q_s is None:
                continue
            qq, qs, h = P.move(1, q_s, pad_s, pad_e, R, R, C.CLOSED_PLAN, step_mm=5)
            if h:
                continue
            qr, _, h = P.move(1, qq, pad_e, pad_e - z * 0.06, R, R, C.OPEN)
            if h:
                continue
            res.append({"z": z, "R": R, "q_e": qq, "q_s": q_s, "q_r": qr})
        P1opt[depth] = res
        print("depth", depth, "Panda 1 push options", len(res), [np.round(F.local(F.O + r["z"])[0], 2).tolist() for r in res][:12],
              round(time.time() - t0), "s", flush=True)
    for bz, (x, y) in [(h, b) for h in HEIGHTS for b in BASES]:
        tipd = {dp: L(C.UA, -dp, -1.65) for dp in P1opt}
        yaw = math.atan2(tipd[DEPTHS[0]][1] - y, tipd[DEPTHS[0]][0] - x)
        for mm in (m, mL):
            C.set_p2_base(mm, (x, y), yaw, bz)
        mujoco.mj_forward(m, d)
        clr = 1.0
        for g in others:
            if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[ped]) - m.geom_rbound[g] - m.geom_rbound[ped] > 0.03:
                continue
            clr = min(clr, mujoco.mj_geomDistance(m, d, ped, g, 0.03, ft))
        r = {"base": [x, y], "base_z_m": bz, "yaw_deg": round(math.degrees(yaw), 1), "pedestal_clear_mm": round(clr * 1000, 1)}
        if clr < 0.03:
            r["fail"] = "pedestal"
            out.append(r)
            print(r, flush=True)
            continue
        best = None
        why = {}
        for depth, p1s in P1opt.items():
            if not p1s:
                continue
            for behind in (20,):
                pad3 = tipd[depth] - sdir * behind * 1e-3
                P2s = []
                for o1x in p1s:                                   # Panda 2 poses generated with Panda 1 at each push end
                    P.cfg = {1: (o1x["q_e"], C.CLOSED_PLAN), 2: (park2, C.OPEN)}
                    got, w2 = P.poses(2, pad3, sdir, C.OPEN, step=20, nmax=4)
                    P2s += got
                    for k_, v_ in w2.items():
                        why["P2 " + k_] = why.get("P2 " + k_, 0) + v_
                for z3, R3, q3 in P2s:
                    qa, _, h = P.move(2, q3, pad3, pad3 - z3 * 0.10, R3, R3, C.OPEN)
                    if h:
                        why["P2 approach " + h[:40]] = why.get("P2 approach " + h[:40], 0) + 1
                        continue
                    for o1 in p1s:
                        P.cfg = {1: (o1["q_e"], C.CLOSED_PLAN), 2: (q3, C.OPEN)}
                        h = P.collide(2, q3, C.OPEN) or P.collide(2, qa, C.OPEN)
                        if h:
                            why["pair " + h[:40]] = why.get("pair " + h[:40], 0) + 1
                            continue
                        P.cfg = {1: (o1["q_e"], C.OPEN), 2: (q3, C.CLOSED_PLAN)}
                        h = P.path(1, o1["q_e"], o1["q_r"], C.OPEN, n=8)
                        if h:
                            why["P1 retreat " + h[:40]] = why.get("P1 retreat " + h[:40], 0) + 1
                            continue
                        P.cfg = {1: (o1["q_r"], C.OPEN), 2: (q3, C.CLOSED_PLAN)}
                        for V, W in PULL_TO:
                            p4 = L(C.UA, V, W)
                            q4, _, h = P.move(2, q3, pad3, p4, R3, C.held_R(C.unit(p4 - P0), R3), C.CLOSED_PLAN, step_mm=5)
                            if h:
                                why["P2 pull " + h[:40]] = why.get("P2 pull " + h[:40], 0) + 1
                                continue
                            cl = P.clearance({1: (o1["q_e"], C.CLOSED_PLAN), 2: (q3, C.OPEN)})
                            cand = {"depth_mm": depth, "lead_mm": depth + 30, "behind_mm": behind,
                                    "P1_approach_local": np.round(F.local(F.O + o1["z"])[0], 2).tolist(),
                                    "P2_approach_local": np.round(F.local(F.O + z3)[0], 2).tolist(), "pull_to_VW": [V, W],
                                    "q1_start": np.round(o1["q_s"], 4).tolist(), "q1_push_end": np.round(o1["q_e"], 4).tolist(),
                                    "q1_retreat": np.round(o1["q_r"], 4).tolist(), "q3": np.round(q3, 4).tolist(),
                                    "q3_approach": np.round(qa, 4).tolist(), "q4": np.round(q4, 4).tolist(), "handoff_clearance_mm": cl}
                            if best is None or cl["panda1_panda2"][0] > best["handoff_clearance_mm"]["panda1_panda2"][0]:
                                best = cand
                            break
                        if best is not None and best["handoff_clearance_mm"]["panda1_panda2"][0] >= 40:
                            break
                    if best is not None and best["handoff_clearance_mm"]["panda1_panda2"][0] >= 40:
                        break
                if best is not None and best["handoff_clearance_mm"]["panda1_panda2"][0] >= 40:
                    break
            if best is not None and best["handoff_clearance_mm"]["panda1_panda2"][0] >= 40:
                break
        if best:
            r.update(ok=True, **best)
        else:
            r.update(ok=False, fail=sorted(why.items(), key=lambda kv: -kv[1])[:5])
        out.append(r)
        print(r["base"], r["yaw_deg"], r.get("ok"), (best or {}).get("handoff_clearance_mm", {}).get("panda1_panda2") if best else r.get("fail"),
              (best or {}).get("depth_mm"), (best or {}).get("P1_approach_local"), (best or {}).get("P2_approach_local"),
              round(time.time() - t0), "s", flush=True)
        (C.RES / os.environ.get("KDP_OUT", "placement3.json")).write_text(json.dumps(out, indent=1, default=str))
    print("DONE", sum(1 for r in out if r.get("ok")), "feasible of", len(out), round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
