r"""kdo_place.py - PLANNER ONLY. Both Pandas repositioned for an official tie-off hole (kdo_core.SITE).
Roles: Panda 2 PUSHES from above (taller pedestal), Panda 1 RECEIVES below (as validated at C15-y). Both bases free.

Per robot and base (other robot far away):
  P1: receive pose below (10/20 mm above the tip, V -DEPTH) + 100 mm straight approach + 200 mm pull-through
      (to one of PULL_TO), path kept; carry-up pose above the anchor (Parnell wrap 2: the end brought up outside);
      receive pose for the 2nd pass at UA2; tuck receive (+U side) and tightening pull: reachability only.
  P2: push grasp V +30+DEPTH+15 -> straight descent to V +30 -> open + 60 mm retreat; 2nd-pass push at UA2.
Pairs (live string ignored, anchor/frame/machine/table/Panda-Panda checked):
  handoff     P2 at push end (closed) + P1 approach and grasp
  pull        P1 along its 200 mm pull path, P2 at push end (guide)
  release     P2 opens and retreats with P1 at the pull end
  wrap2       P1 at carry-up + P2 at its 2nd push end; P1 at 2nd receive + P2 at 2nd push end
score = min Panda 1 - Panda 2 distance over all of them; feasible if every check passes and score >= CLR_MIN.
Output results/place_<site>.json
"""
import json
import math
import os
import time

import mujoco
import numpy as np

import kdo_core as O

C = O.C
DEPTH = 60
UA2 = C.UA - 3.4 if not O.UA_SHIFT else C.UA + 3.4      # shifted toward M13: the 2nd pass goes on the free (+U) side
CLR_MIN = 20.0
PULL_TO = [(-141, 141), (-100, 173), (-173, 100), (-200, 0), (-60, 190)]
P1_BASES = [(0.55, -0.20), (0.55, -0.40), (0.45, -0.62), (0.25, -0.62), (0.05, -0.62), (0.55, 0.05)]
P1_Z = [0.495, 0.70]
P2_BASES = [(-0.55, -0.20), (-0.55, -0.40), (-0.45, -0.62), (0.55, -0.20), (0.55, 0.05), (-0.55, 0.05)]
P2_Z = [0.70, 0.85]
if os.environ.get("KDO_MIRROR_Y"):        # throat-side sites: the same layout mirrored in y
    P1_BASES = [(x, -y) for x, y in P1_BASES]
    P2_BASES = [(x, -y) for x, y in P2_BASES]
if os.environ.get("KDO_P1B"):
    P1_BASES = [tuple(float(v) for v in b.split(",")) for b in os.environ["KDO_P1B"].split(";")]
if os.environ.get("KDO_P2B"):
    P2_BASES = [tuple(float(v) for v in b.split(",")) for b in os.environ["KDO_P2B"].split(";")]
    P2_Z = [0.70]
if os.environ.get("KDO_SELONLY"):
    P1_BASES, P1_Z, P2_BASES, P2_Z = [(0.55, -0.20)], [0.495], [(-0.55, 0.05)], [0.85]
FAR = (3.0, 3.0)
PARK = np.array([0.0, -0.6, 0.0, -2.6, 0.0, 2.0, 0.78])


def main():
    t0 = time.time()
    F = C.KS.Frame()
    pts = C.tail_points(F, lead=90.0, tip_v=8.0)
    apts = C.KS.chords_var(C.KS.anchor_curve(F), lambda a: C.KS.ANCHOR_SEG)
    m, d = C.build_dual(F, pts, apts, FAR, 0.0)
    mL, _ = C.build_dual(F, None, None, FAR, 0.0, strings=False)
    P = C.Planner(m, d, mL)
    P.tail_check = "ignore"
    L = lambda u, v, w: F.world(np.array([[u, v, w]]) * 1e-3)[0]   # noqa: E731
    P0 = L(C.UA, 0, -1.65)
    sdir = -F.v
    ped = {1: m.geom("robot_pedestal").id, 2: m.geom("p2_pedestal").id}
    others = [g for g in P.solids if g not in ped.values()]
    ft = np.zeros(6)
    print("site", O.SITE, "hole", C.KS.HOLE_T, "anchor", C.KS.HOLE_A0, C.KS.HOLE_A1, "P0", np.round(P0, 4),
          "u", np.round(F.u, 3), "w", np.round(F.w, 3), flush=True)

    def ped_clear(k):
        mujoco.mj_forward(m, d)
        best = 1.0
        for g in others:
            if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[ped[k]]) - m.geom_rbound[g] - m.geom_rbound[ped[k]] > 0.03:
                continue
            best = min(best, mujoco.mj_geomDistance(m, d, ped[k], g, 0.03, ft))
        return best * 1000

    def zring(tilts=(0, -20, -35, 20), step=30):
        out = []
        for tl in tilts:
            for a_ in np.arange(0, 360, step):
                h_ = math.cos(math.radians(a_)) * F.u + math.sin(math.radians(a_)) * F.w
                out.append(C.unit(h_ * math.cos(math.radians(tl)) + F.v * math.sin(math.radians(tl))))
        return out

    def yaw_to(b):
        return math.atan2(P0[1] - b[1], P0[0] - b[0])

    # ------------------------------------------------------------------ Panda 1 options per base (Panda 2 far)
    opt1 = {}
    for bz in P1_Z:
        for b in P1_BASES:
            key = (b, bz)
            O.set_bases((m, mL), b, yaw_to(b), bz, FAR, 0.0, 0.70)
            if ped_clear(1) < 30:
                opt1[key] = {"fail": "pedestal"}
                continue
            P.cfg = {1: (P.arm[1].home, C.OPEN), 2: (PARK, C.OPEN)}
            res, why = [], {}
            for behind in (10, 20):
                pad3 = L(C.UA, -DEPTH + behind, -1.65)
                got, w_ = P.poses(1, pad3, sdir, C.OPEN, step=30, nmax=8)
                for kk, v in w_.items():
                    why["recv " + kk[:40]] = why.get("recv " + kk[:40], 0) + v
                for z3, R3, q3 in got:
                    qa, _, h = P.move(1, q3, pad3, pad3 - z3 * 0.10, R3, R3, C.OPEN, step_mm=5)
                    if h:
                        why["approach " + h[:40]] = why.get("approach " + h[:40], 0) + 1
                        continue
                    for V, W in PULL_TO:
                        p4 = L(C.UA, V, W)
                        q4, qs, h = P.move(1, q3, pad3, p4, R3, C.held_R(C.unit(p4 - P0), R3), C.CLOSED_PLAN, step_mm=6)
                        if h:
                            why["pull " + h[:40]] = why.get("pull " + h[:40], 0) + 1
                            continue
                        res.append({"behind": behind, "z": z3, "R": R3, "q3": q3, "qa": qa, "q4": q4, "qs": qs[::3] + [q4],
                                    "pull": (V, W), "pad3": pad3})
                        break
                    if len(res) >= 6:
                        break
            # carry-up (wrap 2): the end held above the anchor, outside, string along +V
            carry = P.poses(1, L(UA2 - 25, 70, 35), F.v, C.CLOSED_PLAN, step=30, nmax=3)[0]
            recv2 = P.poses(1, L(UA2, -DEPTH + 15, -1.65), sdir, C.OPEN, step=30, nmax=4)[0]
            tuck = P.poses(1, L(C.UA + 18, -4.4, 4.0), F.u, C.OPEN, step=30, nmax=2)[0]
            tight = P.poses(1, L(C.UA + 10, -30, 120), C.unit(L(C.UA + 10, -30, 120) - P0), C.CLOSED_PLAN, step=30, nmax=2)[0]
            opt1[key] = {"res": res, "carry": carry, "recv2": recv2, "tuck": len(tuck), "tight": len(tight),
                         "why": sorted(why.items(), key=lambda kv: -kv[1])[:4]}
            print("P1", b, bz, "recv+pull", len(res), "carry", len(carry), "recv2", len(recv2), "tuck", len(tuck),
                  "tight", len(tight), opt1[key]["why"][:2] if not res else "", round(time.time() - t0), "s", flush=True)

    # ------------------------------------------------------------------ Panda 2 options per base (Panda 1 far)
    opt2 = {}
    zs = zring((0, -10, -20, -28, -35, -42, -50, 10, 20), 15) if os.environ.get("KDO_FINEZ") else zring()
    for bz in P2_Z:
        for b in P2_BASES:
            key = (b, bz)
            O.set_bases((m, mL), FAR, 0.0, 0.495, b, yaw_to(b), bz)
            if ped_clear(2) < 30:
                opt2[key] = {"fail": "pedestal"}
                continue
            P.cfg = {1: (PARK, C.OPEN), 2: (P.arm[2].home, C.OPEN)}
            res, why = [], {}
            for ua, tag in ((C.UA, "push1"), (UA2, "push2")):
                pad_e, pad_s = L(ua, 30, -1.65), L(ua, 30 + DEPTH + 15, -1.65)
                n_ok = 0
                for z in zs:
                    R = C.rot(sdir, z)
                    q_e = P.ik(2, pad_e, R, [P.arm[2].home] + P.rand[2][:5] + P.arm[2].seeds[:4])
                    if q_e is None:
                        why[tag + " IK"] = why.get(tag + " IK", 0) + 1
                        continue
                    h = P.collide(2, q_e, C.CLOSED_PLAN)
                    if h:
                        why[tag + " end " + h[:36]] = why.get(tag + " end " + h[:36], 0) + 1
                        continue
                    q_s = P.ik_cont(2, pad_s, R, q_e, jump=1.0)
                    if q_s is None:
                        why[tag + " start IK"] = why.get(tag + " start IK", 0) + 1
                        continue
                    qq, _, h = P.move(2, q_s, pad_s, pad_e, R, R, C.CLOSED_PLAN, step_mm=6)
                    if h:
                        why[tag + " descent " + h[:36]] = why.get(tag + " descent " + h[:36], 0) + 1
                        continue
                    qr, _, h = P.move(2, qq, pad_e, pad_e - z * 0.06, R, R, C.OPEN, step_mm=6)
                    if h:
                        why[tag + " retreat " + h[:36]] = why.get(tag + " retreat " + h[:36], 0) + 1
                        continue
                    res.append({"tag": tag, "z": z, "q_s": q_s, "qq": qq, "qr": qr})
                    n_ok += 1
                    if n_ok >= 6:
                        break
            opt2[key] = {"res": res, "why": sorted(why.items(), key=lambda kv: -kv[1])[:4]}
            print("P2", b, bz, "push1", sum(r["tag"] == "push1" for r in res), "push2", sum(r["tag"] == "push2" for r in res),
                  [w for w in opt2[key]["why"] if w[0].startswith("push1")][:3], round(time.time() - t0), "s", flush=True)

    # ------------------------------------------------------------------ pairs
    def p12(cfg):
        return P.clearance(cfg)["panda1_panda2"][0]

    out = []
    for k1, o1 in opt1.items():
        if not o1.get("res"):
            continue
        for k2, o2 in opt2.items():
            if not o2.get("res") or np.linalg.norm(np.subtract(k1[0], k2[0])) < 0.35:
                continue
            O.set_bases((m, mL), k1[0], yaw_to(k1[0]), k1[1], k2[0], yaw_to(k2[0]), k2[1])
            best, why = None, {}
            p1s = [r for r in o2["res"] if r["tag"] == "push1"]
            p2s = [r for r in o2["res"] if r["tag"] == "push2"]
            for a in o1["res"]:
                for s in p1s:
                    P.cfg = {2: (s["qq"], C.CLOSED_PLAN), 1: (a["q3"], C.OPEN)}
                    h = P.collide(1, a["qa"], C.OPEN) or P.collide(1, a["q3"], C.OPEN)
                    if h:
                        why["handoff " + h[:40]] = why.get("handoff " + h[:40], 0) + 1
                        continue
                    c = [p12({1: (a["q3"], C.CLOSED_PLAN), 2: (s["qq"], C.CLOSED_PLAN)})]
                    bad = None
                    for q in a["qs"]:
                        h = P.collide(1, q, C.CLOSED_PLAN, other={2: (s["qq"], C.CLOSED_PLAN)})
                        if h:
                            bad = "pull " + h[:40]
                            break
                    if bad:
                        why[bad] = why.get(bad, 0) + 1
                        continue
                    c += [p12({1: (q, C.CLOSED_PLAN), 2: (s["qq"], C.CLOSED_PLAN)}) for q in a["qs"][::2] + [a["q4"]]]
                    P.cfg = {1: (a["q4"], C.CLOSED_PLAN), 2: (s["qq"], C.OPEN)}
                    h = P.path(2, s["qq"], s["qr"], C.OPEN, n=8)
                    if h:
                        why["release " + h[:40]] = why.get("release " + h[:40], 0) + 1
                        continue
                    c.append(p12({1: (a["q4"], C.CLOSED_PLAN), 2: (s["qr"], C.OPEN)}))
                    sc = min(c)
                    if best is not None and sc <= best["score"]:
                        continue
                    # wrap 2
                    w2 = None
                    for s2 in p2s:
                        for (_, _, qc) in o1["carry"]:
                            if P.collide(2, s2["qq"], C.CLOSED_PLAN, other={1: (qc, C.CLOSED_PLAN)}):
                                continue
                            for (_, _, qb) in o1["recv2"]:
                                if P.collide(1, qb, C.OPEN, other={2: (s2["qq"], C.CLOSED_PLAN)}):
                                    continue
                                cw = min(p12({1: (qc, C.CLOSED_PLAN), 2: (s2["qq"], C.CLOSED_PLAN)}),
                                         p12({1: (qb, C.OPEN), 2: (s2["qq"], C.CLOSED_PLAN)}))
                                if w2 is None or cw > w2[0]:
                                    w2 = (cw, s2, qc, qb)
                    if w2 is None:
                        why["wrap2"] = why.get("wrap2", 0) + 1
                        continue
                    sc = min(sc, w2[0])
                    if best is None or sc > best["score"]:
                        best = {"score": sc, "handoff_mm": c[0], "pull_min_mm": min(c[1:-1]), "release_mm": c[-1], "wrap2_mm": w2[0],
                                "pull_to_VW": list(a["pull"]), "behind_mm": a["behind"],
                                "P1_recv_approach_local": np.round(F.local(F.O + a["z"])[0], 2).tolist(),
                                "P2_push_approach_local": np.round(F.local(F.O + s["z"])[0], 2).tolist(),
                                "q1_grasp": np.round(a["q3"], 4).tolist(), "q1_approach": np.round(a["qa"], 4).tolist(),
                                "q1_pull_end": np.round(a["q4"], 4).tolist(),
                                "q2_start": np.round(s["q_s"], 4).tolist(), "q2_push_end": np.round(s["qq"], 4).tolist(),
                                "q2_retreat": np.round(s["qr"], 4).tolist(),
                                "q2_push2_end": np.round(w2[1]["qq"], 4).tolist(), "q1_carry": np.round(w2[2], 4).tolist(),
                                "q1_recv2": np.round(w2[3], 4).tolist()}
            r = {"P1_base": list(k1[0]), "P1_z": k1[1], "P1_yaw_deg": round(math.degrees(yaw_to(k1[0])), 1),
                 "P2_base": list(k2[0]), "P2_z": k2[1], "P2_yaw_deg": round(math.degrees(yaw_to(k2[0])), 1),
                 "P1_tuck_poses": o1["tuck"], "P1_tighten_poses": o1["tight"]}
            if best:
                r.update(ok=best["score"] >= CLR_MIN, **best)
            else:
                r.update(ok=False, fail=sorted(why.items(), key=lambda kv: -kv[1])[:4])
            out.append(r)
            print("PAIR P1", k1, "P2", k2, "ok" if r["ok"] else "--", r.get("score"), r.get("fail", "")[:2] if not best else
                  (r["handoff_mm"], r["pull_min_mm"], r["release_mm"], r["wrap2_mm"], r["pull_to_VW"]), round(time.time() - t0), "s", flush=True)
            (C.RES / f"place_{O.SITE}{O.PLACE_TAG}.json").write_text(json.dumps(
                {"site": O.SITE, "holes": [C.KS.HOLE_T, C.KS.HOLE_A0, C.KS.HOLE_A1], "pairs": out,
                 "P1_options": {str(k): {kk: (vv if kk in ("tuck", "tight", "why", "fail") else len(vv)) for kk, vv in v.items()} for k, v in opt1.items()},
                 "P2_options": {str(k): {"n": len(v.get("res", [])), "why": v.get("why", v.get("fail"))} for k, v in opt2.items()}},
                indent=1, default=str))
    print("DONE", sum(1 for r in out if r["ok"]), "feasible of", len(out), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
