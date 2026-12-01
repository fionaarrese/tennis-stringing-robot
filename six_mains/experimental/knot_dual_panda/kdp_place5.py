r"""kdp_place5.py - PLANNER ONLY, roles swapped. kdp_place / kdp_place2 (Panda 1 pushes from above, Panda 2 receives below)
found no Panda 2 base: Panda 1 stands 0.18 m outside the tie-off, so any second arm reaching under the frame hits Panda 1's
arm (link1/2/5/6) or the TF7000 side post / housing. Here Panda 2 PUSHES from above (tall pedestal, reaching over the head
from the +x side or from beside Panda 1) and Panda 1 RECEIVES below the frame (its validated single-Panda grasp region).
  R options (Panda 1, independent of Panda 2's base): open-finger grasp 10/20 mm above the tip (V -depth), straight 100 mm
            approach, pull-through to a knot_tip_recovery end point (Panda 2 away)
  S options (Panda 2, per base): push end pad V +30, start V +30+depth+15, string along -V, straight descent, approach z sampled
  pairs:    Panda 1 grasp + approach vs Panda 2 at push end; Panda 2 opens + 60 mm retreat with Panda 1 closed;
            Panda 1 pull with Panda 2 retreated
Output results/placement5.json
"""
import json
import math
import os
import time

import mujoco
import numpy as np

import kdp_core as C

if os.environ.get("KDP_SITE"):                      # Strategy C: another tie-off hole + its anchor span (tail,a0,a1)
    C.KS.HOLE_T, C.KS.HOLE_A0, C.KS.HOLE_A1 = os.environ["KDP_SITE"].split(",")

PULL_TO = [(-141, 141), (-120, 160), (-160, 120), (-100, 120), (-150, 60)]
BASES = [tuple(float(v) for v in b.split(":")) for b in os.environ.get(
    "KDP_BASES", "0.35:0.1,0.35:-0.1,0.35:0.3,0.45:0.2,0.30:0.45,0.25:-0.35,-0.25:0.65,-0.55:-0.35").split(",")]
HEIGHTS = [float(x) for x in os.environ.get("KDP_BZ", "0.70,0.85").split(",")]
DEPTH = int(os.environ.get("KDP_DEPTH", "60"))
ZU_MAX = float(os.environ.get("KDP_ZU_MAX", "2"))      # pusher approach: max component along +U (<= 0: hand on the +U side)
ZW_MIN = float(os.environ.get("KDP_ZW_MIN", "-2"))     # pusher approach: min component along +W (fingertips pointing out of the frame)


def main():
    t0 = time.time()
    F = C.KS.Frame()
    pts = C.tail_points(F)
    apts = C.KS.chords_var(C.KS.anchor_curve(F), lambda a: C.KS.ANCHOR_SEG)
    m, d = C.build_dual(F, pts, apts, (2.0, 2.0), 0.0)
    mL, _ = C.build_dual(F, None, None, (2.0, 2.0), 0.0, strings=False)
    P = C.Planner(m, d, mL)
    P.tail_check = "ignore"
    ped = m.geom("p2_pedestal").id
    others = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in P.rgeom[1]
              and g not in P.rgeom[2] and g != ped and m.geom(g).name != "floor" and g not in P.tail and g not in P.anchor]
    L = lambda u, v, w: F.world(np.array([[u, v, w]]) * 1e-3)[0]   # noqa: E731
    P0 = L(C.UA, 0, -1.65)
    sdir = -F.v
    tip = L(C.UA, -DEPTH, -1.65)
    park2 = np.array([0.0, -0.6, 0.0, -2.6, 0.0, 2.0, 0.78])
    park1 = np.array([1.6, 0, 0, -1.57079, 0, 1.57079, -0.7853])        # Panda 1 swung away (>= 50 mm clear)
    ft = np.zeros(6)
    # ---- receiver options: Panda 1 below the frame (Panda 2 far away)
    R1 = []
    for behind in (10, 20):
        pad3 = tip - sdir * behind * 1e-3
        P.cfg = {1: (P.arm[1].home, C.OPEN), 2: (park2, C.OPEN)}
        got, why = P.poses(1, pad3, sdir, C.OPEN, step=15, nmax=12)
        for z3, R3, q3 in got:
            qa, _, h = P.move(1, q3, pad3, pad3 - z3 * 0.10, R3, R3, C.OPEN)
            if h:
                continue
            for V, W in PULL_TO:
                p4 = L(C.UA, V, W)
                q4, _, h = P.move(1, q3, pad3, p4, R3, C.held_R(C.unit(p4 - P0), R3), C.CLOSED_PLAN, step_mm=5)
                if not h:
                    R1.append({"behind": behind, "z": z3, "R": R3, "q3": q3, "qa": qa, "q4": q4, "pull": (V, W), "pad3": pad3})
                    break
    print("Panda 1 receive options", len(R1), [(r["behind"], np.round(F.local(F.O + r["z"])[0], 2).tolist()) for r in R1],
          round(time.time() - t0), "s", flush=True)
    out = []
    pad_e = L(C.UA, 30, -1.65)
    pad_s = L(C.UA, 30 + DEPTH + 15, -1.65)
    zs = []
    for tl in (0, -20, -35, -50, 20):
        for a_ in np.arange(0, 360, 15):
            h_ = math.cos(math.radians(a_)) * F.u + math.sin(math.radians(a_)) * F.w
            z_ = C.unit(h_ * math.cos(math.radians(tl)) + F.v * math.sin(math.radians(tl)))
            if float(z_ @ F.w) >= ZW_MIN and float(z_ @ F.u) <= ZU_MAX:
                zs.append(z_)
    if os.environ.get("KDP_RING"):                  # bases on a ring outside the site (distance, angles about +W)
        BASES[:] = []
        for dist in (0.45, 0.6):
            for ang in (-60, -30, 0, 30, 60):
                v = np.cos(np.radians(ang)) * F.w + np.sin(np.radians(ang)) * F.u
                BASES.append((round(float(P0[0] + v[0] * dist), 3), round(float(P0[1] + v[1] * dist), 3)))
    for bz, (x, y) in [(h, b) for h in HEIGHTS for b in BASES]:
        yaw = math.atan2(P0[1] - y, P0[0] - x)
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
        best, why = None, {}
        for z in zs:
            R = C.rot(sdir, z)
            q_e = P.ik(2, pad_e, R, [P.arm[2].home] + P.rand[2][:5] + P.arm[2].seeds[:4])
            if q_e is None:
                continue
            hs = []
            for o in R1:                                   # Panda 1 at its receive pose (where it is during the handoff)
                P.cfg = {1: (o["q3"], C.OPEN), 2: (park2, C.OPEN)}
                hs.append(P.collide(2, q_e, C.CLOSED_PLAN))
            h = None if any(x is None for x in hs) else hs[0]
            P.cfg = {1: (R1[[i for i, x in enumerate(hs) if x is None][0]]["q3"] if h is None else park1, C.OPEN), 2: (park2, C.OPEN)}
            if h:
                why["S end " + h[:40]] = why.get("S end " + h[:40], 0) + 1
                continue
            q_s = P.ik_cont(2, pad_s, R, q_e, jump=1.0)
            if q_s is None:
                why["S start IK"] = why.get("S start IK", 0) + 1
                continue
            qq, _, h = P.move(2, q_s, pad_s, pad_e, R, R, C.CLOSED_PLAN, step_mm=5)
            if h:
                why["S descent " + h[:40]] = why.get("S descent " + h[:40], 0) + 1
                continue
            qr, _, h = P.move(2, qq, pad_e, pad_e - z * 0.06, R, R, C.OPEN)
            if h:
                why["S retreat " + h[:40]] = why.get("S retreat " + h[:40], 0) + 1
                continue
            for o in R1:
                P.cfg = {2: (qq, C.CLOSED_PLAN), 1: (o["q3"], C.OPEN)}
                h = P.collide(1, o["q3"], C.OPEN) or P.collide(1, o["qa"], C.OPEN)
                if h:
                    why["pair " + h[:40]] = why.get("pair " + h[:40], 0) + 1
                    continue
                P.cfg = {2: (qq, C.OPEN), 1: (o["q3"], C.CLOSED_PLAN)}
                h = P.path(2, qq, qr, C.OPEN, n=8)
                if h:
                    why["S retreat w/ P1 " + h[:40]] = why.get("S retreat w/ P1 " + h[:40], 0) + 1
                    continue
                P.cfg = {2: (qr, C.OPEN), 1: (o["q3"], C.CLOSED_PLAN)}
                p4 = L(C.UA, *o["pull"])
                _, _, h = P.move(1, o["q3"], o["pad3"], p4, o["R"], C.held_R(C.unit(p4 - P0), o["R"]), C.CLOSED_PLAN, step_mm=5)
                if h:
                    why["R pull w/ P2 " + h[:40]] = why.get("R pull w/ P2 " + h[:40], 0) + 1
                    continue
                cl = P.clearance({2: (qq, C.CLOSED_PLAN), 1: (o["q3"], C.OPEN)})
                cand = {"depth_mm": DEPTH, "lead_mm": DEPTH + 30, "behind_mm": o["behind"],
                        "pusher": 2, "receiver": 1,
                        "P2_push_approach_local": np.round(F.local(F.O + z)[0], 2).tolist(),
                        "P1_recv_approach_local": np.round(F.local(F.O + o["z"])[0], 2).tolist(), "pull_to_VW": list(o["pull"]),
                        "q2_start": np.round(q_s, 4).tolist(), "q2_push_end": np.round(qq, 4).tolist(), "q2_retreat": np.round(qr, 4).tolist(),
                        "q1_grasp": np.round(o["q3"], 4).tolist(), "q1_approach": np.round(o["qa"], 4).tolist(),
                        "handoff_clearance_mm": cl}
                if best is None or cl["panda1_panda2"][0] > best["handoff_clearance_mm"]["panda1_panda2"][0]:
                    best = cand
                break
            if best is not None and best["handoff_clearance_mm"]["panda1_panda2"][0] >= 40:
                break
        if best:
            r.update(ok=True, **best)
        else:
            r.update(ok=False, fail=sorted(why.items(), key=lambda kv: -kv[1])[:5])
        out.append(r)
        print(r["base"], bz, r["yaw_deg"], r.get("ok"), best["handoff_clearance_mm"] if best else r.get("fail"),
              best and best["P2_push_approach_local"], best and best["P1_recv_approach_local"], round(time.time() - t0), "s", flush=True)
        (C.RES / os.environ.get("KDP_OUT", "placement5.json")).write_text(json.dumps(out, indent=1, default=str))
    print("DONE", sum(1 for r in out if r.get("ok")), "feasible of", len(out), round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
