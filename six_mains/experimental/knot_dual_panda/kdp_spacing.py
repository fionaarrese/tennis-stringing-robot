r"""kdp_spacing.py - PLANNER ONLY (Strategy A + B): small changes of Panda 2's base / push pose and of Panda 1's pull
direction that widen the wrist gap over the WHOLE guide sequence, not only at the handoff:
  c1  handoff: Panda 2 at its push end (closed) + Panda 1 at its grasp below (open)
  c2  guided pull: Panda 2 at its push end (guide) + Panda 1 at its pull end (closed)
  c3  walk-down: Panda 2 carries its grip from the push end to the strand's final path near the wall (L(UA-6, 20, 5)),
      sampled along the IK-continuous path, Panda 1 at its pull end
score = min(c1, c2, c3) Panda 1 - Panda 2 distance; also robot-frame/machine and robot-anchor at the same poses.
Reference: the current placement (0.35, 0.10, 0.70) evaluated the same way. Output results/spacing.json
"""
import json
import math
import time

import numpy as np

import kdp_core as C

BASES = [(x, y, z) for z in (0.70, 0.85) for x in (0.30, 0.35, 0.40, 0.45) for y in (0.0, 0.1, 0.2)]
PULL_TO = [(-141, 141), (-150, 60), (-170, 40), (-100, 120), (-120, 160), (-160, 120)]
DEPTH = 60


def main():
    t0 = time.time()
    F = C.KS.Frame()
    pts = C.tail_points(F, lead=90.0, tip_v=8.0)
    apts = C.KS.chords_var(C.KS.anchor_curve(F), lambda a: C.KS.ANCHOR_SEG)
    m, d = C.build_dual(F, pts, apts, (2.0, 2.0), 0.0)
    mL, _ = C.build_dual(F, None, None, (2.0, 2.0), 0.0, strings=False)
    P = C.Planner(m, d, mL)
    P.tail_check = "ignore"
    L = lambda u, v, w: F.world(np.array([[u, v, w]]) * 1e-3)[0]   # noqa: E731
    P0 = L(C.UA, 0, -1.65)
    sdir = -F.v
    tip = L(C.UA, -DEPTH, -1.65)
    park2 = np.array([0.0, -0.6, 0.0, -2.6, 0.0, 2.0, 0.78])
    # Panda 1 receive + pull options (independent of Panda 2)
    R1 = []
    for behind in (10, 20):
        pad3 = tip - sdir * behind * 1e-3
        P.cfg = {1: (P.arm[1].home, C.OPEN), 2: (park2, C.OPEN)}
        got, _ = P.poses(1, pad3, sdir, C.OPEN, step=15, nmax=12)
        for z3, R3, q3 in got:
            for V, W in PULL_TO:
                p4 = L(C.UA, V, W)
                q4, _, h = P.move(1, q3, pad3, p4, R3, C.held_R(C.unit(p4 - P0), R3), C.CLOSED_PLAN, step_mm=5)
                if not h:
                    R1.append({"behind": behind, "z": z3, "q3": q3, "pull": (V, W), "q4": q4})
    print("Panda 1 receive+pull options", len(R1), round(time.time() - t0), "s", flush=True)
    pad_e = L(C.UA, 30, -1.65)
    target = L(C.UA - 6.0, 20.0, 5.0)
    zs = []
    for tl in (0, -20, -35, -50, 20):
        for a_ in np.arange(0, 360, 15):
            h_ = math.cos(math.radians(a_)) * F.u + math.sin(math.radians(a_)) * F.w
            z_ = C.unit(h_ * math.cos(math.radians(tl)) + F.v * math.sin(math.radians(tl)))
            if float(z_ @ F.u) <= -0.05:
                zs.append(z_)
    out = []

    def p1p2(cfg):
        return P.clearance(cfg)["panda1_panda2"][0]

    for (x, y, bz) in BASES:
        yaw = math.atan2(P0[1] - y, P0[0] - x)
        for mm in (m, mL):
            C.set_p2_base(mm, (x, y), yaw, bz)
        best = None
        for z in zs:
            R = C.rot(sdir, z)
            q_e = P.ik(2, pad_e, R, [P.arm[2].home] + P.rand[2][:5] + P.arm[2].seeds[:4])
            if q_e is None:
                continue
            # walk-down path (Panda 1 placed per option below)
            for o in R1:
                P.cfg = {1: (o["q3"], C.OPEN), 2: (q_e, C.CLOSED_PLAN)}
                if P.collide(2, q_e, C.CLOSED_PLAN):
                    continue
                c1 = p1p2({1: (o["q3"], C.OPEN), 2: (q_e, C.CLOSED_PLAN)})
                if best is not None and c1 <= best["score"]:
                    continue
                P.cfg = {1: (o["q4"], C.CLOSED_PLAN), 2: (q_e, C.CLOSED_PLAN)}
                if P.collide(1, o["q4"], C.CLOSED_PLAN):
                    continue
                c2 = p1p2({1: (o["q4"], C.CLOSED_PLAN), 2: (q_e, C.CLOSED_PLAN)})
                if best is not None and c2 <= best["score"]:
                    continue
                qw, qs, h = P.move(2, q_e, pad_e, target, R, R, C.CLOSED_PLAN, step_mm=4)
                if h:
                    continue
                c3 = min(p1p2({1: (o["q4"], C.CLOSED_PLAN), 2: (q, C.CLOSED_PLAN)}) for q in qs[::max(1, len(qs) // 3)] + [qs[-1]])
                sc = min(c1, c2, c3)
                if best is None or sc > best["score"]:
                    cl = P.clearance({1: (o["q3"], C.OPEN), 2: (q_e, C.CLOSED_PLAN)})
                    best = {"score": sc, "c1_handoff": c1, "c2_guided_pull": c2, "c3_walk_down": c3,
                            "P2_push_approach_local": np.round(F.local(F.O + z)[0], 2).tolist(),
                            "P1_recv_approach_local": np.round(F.local(F.O + o["z"])[0], 2).tolist(), "behind_mm": o["behind"],
                            "pull_to_VW": list(o["pull"]), "handoff_clearance_mm": cl,
                            "q2_push_end": np.round(q_e, 4).tolist(), "q1_grasp": np.round(o["q3"], 4).tolist(),
                            "q1_pull_end": np.round(o["q4"], 4).tolist()}
        r = {"base": [x, y], "base_z_m": bz, "yaw_deg": round(math.degrees(yaw), 1), "reference": (x, y, bz) == (0.35, 0.1, 0.70)}
        r.update(best or {"score": None})
        out.append(r)
        print(r["base"], bz, "score", r["score"], best and (best["c1_handoff"], best["c2_guided_pull"], best["c3_walk_down"], best["pull_to_VW"],
                                                         best["P2_push_approach_local"]), round(time.time() - t0), "s", flush=True)
        (C.RES / "spacing.json").write_text(json.dumps(out, indent=1, default=str))
    print("DONE", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
