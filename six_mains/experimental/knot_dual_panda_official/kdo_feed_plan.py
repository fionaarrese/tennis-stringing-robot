r"""kdo_feed_plan.py - PLANNER ONLY: active hand-over-hand loop feed at 5H (2026-11-28).
From the validated guide-release state (stage_05 = _o10 after_H5r; Panda 1 holds the tip below the frame, Panda 2 clear):
  cycle k: Panda 2 grasps the PASSAGE-SIDE leg of the free loop at arc sX (live string), carries the grip OUTWARD (+W, off
  the frame top / M12 edge) and then toward the passage along an outside path; Panda 1 takes up only the slack created
  between Panda 2's grip and the passage (synchronized, force-limited in physics); Panda 2 releases near the passage and
  retreats; the next cycle grasps further back along the loop. The loop beyond Panda 2's grip is never put under tension.
Checks per cycle: IK (both arms), robot-racket/TF7000/table/anchor collisions, Panda 1 - Panda 2 clearance at every
synchronized sample, the predicted strand (grip -> passage straight, bight mouth -> grip bowed outward) against the
frame top / M12 edge box, release + retreat. Cycle 1 on the live string; cycles 2.. on the predicted bight.
    .venv\Scripts\python.exe six_mains\experimental\knot_dual_panda_official\kdo_feed_plan.py
"""
import itertools
import json
import os
import time

import numpy as np

os.environ.setdefault("KDO_LEAD", "130")
import kdo_core as O  # noqa: E402
import kdo_run as R   # noqa: E402

C = O.C
T0 = time.time()
CLR_MIN = 20.0                 # mm, Panda 1 - Panda 2 and robot - solids during the feed
TAKE_DIRS = [(-1, 0), (-1, 0.35), (-1, -0.35), (-1, 0.7), (-141, 141)]   # Panda 1 take-up directions (V, W), tried in order
take_used = []
S_FINAL = 90.0                 # mm strand mouth->passage when the last feed cycle ends (then a short force-limited snug pull)


def frame_box_hit(Lp):
    """predicted strand points (local mm) that would lie ON the frame top / outer top edge / M12 end (excluding the last
    6 mm before the passage): V 4..18 with W < -1, or anything with W < -3 and V < 18."""
    bad = [(round(u, 1), round(v, 1), round(w, 1)) for u, v, w in Lp if (4 < v < 18 and w < -1.0) or (w < -3.0 and v < 18)]
    return bad


def seg(a, b, n=25):
    return [a + (b - a) * t for t in np.linspace(0, 1, n)]


def bight(mouth, grip, L, n=40):
    """predicted free bight mouth -> grip of arc length L (local mm): circular arc in the plane of the chord and the
    outward direction +W (bows away from the frame); returns points or None if L < chord."""
    c = np.linalg.norm(grip - mouth)
    if L <= c * 1.001:
        return [mouth, grip], 0.0
    ch = (grip - mouth) / c
    out = np.array([0, 0.25, 1.0])
    out = out - ch * (out @ ch)
    out /= np.linalg.norm(out)
    # solve L = 2 r th, c = 2 r sin th
    lo, hi = 1e-6, np.pi - 1e-6
    for _ in range(80):
        th = (lo + hi) / 2
        if 2 * th / (2 * np.sin(th)) * c < L:
            lo = th
        else:
            hi = th
    r = c / (2 * np.sin(th))
    mid = (mouth + grip) / 2
    ctr = mid - out * r * np.cos(th)
    a0 = mouth - ctr
    pts = []
    for t in np.linspace(-th, th, n):
        # rotate from the chord's -side to +side through the bulge
        v = np.cos(t) * out + np.sin(t) * ch
        pts.append(ctr + v * r)
    _ = a0
    return pts, r * (1 - np.cos(th)) + 0  # sagitta-ish


def main():
    pl = R.placement()
    run = R.make_run("_fp", pl)
    CK, TAG, K0 = os.environ.get("KFP_CK", "after_H5r"), os.environ.get("KFP_TAG", "_o10"), int(os.environ.get("KFP_K0", "1"))
    OUTF = os.environ.get("KFP_OUT", "feed_plan_5H_right.json")
    run.load(CK, tag=TAG)
    F, P = run.F, run.P
    loc = lambda x: F.local(np.atleast_2d(x))[0] * 1000  # noqa: E731
    P0 = run.L(C.UA, 0, -1.65)
    s_m = run.arc_at_point(F.hole["entry"])
    s_p = run.arc_at_point(P0)
    S0 = (s_p - s_m) * 1000
    mouth = loc(F.hole["entry"])
    V4, W4 = pl["pull_to_VW"]
    pdir = C.unit(run.L(C.UA, V4, W4) - P0)
    q1_0 = run.A[1].q_cmd.copy()
    p1_0, R1_0 = P.arm[1].fk(q1_0)
    q2_0 = run.A[2].q_cmd.copy()
    out = {"from": f"{TAG} {CK}", "k0": K0, "S0_mm": round(S0, 1), "mouth_local": np.round(mouth, 1).tolist(), "cycles": [], "rejected": {}}
    print("S0", round(S0, 1), "mouth", np.round(mouth, 1), flush=True)

    def p1_path(q, p, dS_mm, n):
        """Panda 1 pad along the pull direction by dS (mm), n samples; returns joint list or (None, why)."""
        P.tail_check = "ignore"
        Rq = P.arm[1].fk(q)[1]
        hs = []
        for vw in TAKE_DIRS:
            dd = C.unit(run.L(C.UA, *vw) - run.L(C.UA, 0, 0))
            for R1 in (Rq, C.held_R(dd, Rq)):
                p1 = p + dd * dS_mm * 1e-3
                q_, qs, h = P.move(1, q, p, p1, Rq, R1, C.CLOSED_PLAN, step_mm=max(1.0, dS_mm / max(n, 1)))
                if h:
                    hs.append(h)
                    continue
                P.tail_check = "live"
                idx = np.linspace(0, len(qs) - 1, n + 1).round().astype(int)
                take_used.append(list(vw))
                return [qs[i] for i in idx], None
        P.tail_check = "live"
        return None, hs[0]

    def feed_cycle(k, g, sd, sX, S_now, q2_start, q1_start, live, waypoints):
        """one cycle; g,sd = grasp point/dir (world), sX = its arc from the mouth (mm), S_now = mouth->passage (mm)."""
        rej = {}
        run.sync_planner()
        P.holding = {1}
        P.tail_check = "live" if live else "ignore"
        P.cfg[1] = (q1_start, C.CLOSED_PLAN)
        P.cfg[2] = (q2_start, C.OPEN)
        cands, why = P.poses(2, g, sd, C.OPEN, step=30, nmax=8, tail_ok=True, extra_seeds=[q2_start])
        for h, n_ in why.items():
            rej["grasp " + h] = n_
        for (z, Rg, qg), wp in itertools.product(cands, waypoints):
            P.tail_check = "live" if live else "ignore"
            P.holding = {1}
            qa, _, h = P.move(2, qg, g, g - z * 0.04, Rg, Rg, C.OPEN, tail_ok=True)
            if h:
                rej["approach " + h[:50]] = rej.get("approach " + h[:50], 0) + 1
                continue
            h = P.path(2, q2_start, qa, C.OPEN, n=20)
            if h:
                rej["transfer " + h[:50]] = rej.get("transfer " + h[:50], 0) + 1
                continue
            # ---- feed: grip carried through the waypoints (local mm); string state changes -> robot-string ignored,
            #      the predicted strand is checked instead
            P.tail_check = "ignore"
            P.holding = {1, 2}
            q, p = qg, g
            q2s, L_gp0 = [qg], S_now - sX
            ok = True
            for wl in wp:
                p1w = run.L(*wl)
                q_, qs, h = P.move(2, q, p, p1w, Rg, Rg, C.CLOSED_PLAN, step_mm=3)
                if h:
                    rej[f"feed {wl} " + h[:45]] = rej.get(f"feed {wl} " + h[:45], 0) + 1
                    ok = False
                    break
                q2s += qs[1:]
                q, p = q_, p1w
            if not ok:
                continue
            # slack: the grip -> passage distance must never exceed the strand length available (minus 5 mm) and must not grow
            dists, prev = [], [loc(g)]
            for wl in wp:
                for t in np.linspace(0, 1, 15):
                    dists.append(float(np.linalg.norm(prev[-1] + (np.array(wl, float) - prev[-1]) * t - loc(P0))))
                prev.append(np.array(wl, float))
            if max(dists) > L_gp0 - 5 or any(b > a + 0.5 for a, b in zip(dists, dists[1:])):
                rej["carry would tension the strand"] = rej.get("carry would tension the strand", 0) + 1
                continue
            gl = loc(p)
            L_end = float(np.linalg.norm(gl - loc(P0))) + 12.0           # 12 mm slack kept between the grip and the passage
            dS = L_gp0 - L_end
            if dS < 25:
                rej["feeds < 25 mm"] = rej.get("feeds < 25 mm", 0) + 1
                continue
            # predicted strand at the end of the feed: grip -> passage straight; bight mouth -> grip
            bad = frame_box_hit(seg(gl, loc(P0))[:-3])
            bpts, sag = bight(mouth, gl, sX)
            # the free bight is only pulled under tension after the LAST cycle (snug pull): check it there; earlier
            # bights are untensioned and regrasped before any pull (their reachability is checked by the next cycle)
            last = S_now - dS <= S_FINAL + 5
            bad_b = frame_box_hit([x for x in bpts if np.linalg.norm(x - mouth) > 8.0]) if last else []
            # also the strand at every feed waypoint (grip -> passage straight)
            for wl in wp:
                bad += frame_box_hit(seg(np.array(wl, float), loc(P0))[:-3])
            if bad or bad_b:
                rej["predicted strand on the frame top / M12 edge"] = rej.get("predicted strand on the frame top / M12 edge", 0) + 1
                continue
            n = 12
            q1s, h = p1_path(q1_start, P.arm[1].fk(q1_start)[0], dS, n)
            if q1s is None:
                rej["P1 take-up " + h[:45]] = rej.get("P1 take-up " + h[:45], 0) + 1
                continue
            idx2 = np.linspace(0, len(q2s) - 1, n + 1).round().astype(int)
            clr, hit = [], None
            P.tail_check = "ignore"
            for i in range(n + 1):
                cfg = {1: (q1s[i], C.CLOSED_PLAN), 2: (q2s[idx2[i]], C.CLOSED_PLAN)}
                c = P.clearance(cfg)
                clr.append(c)
                for kk in (1, 2):
                    hh = P.collide(kk, cfg[kk][0], C.CLOSED_PLAN, other={o: cfg[o] for o in cfg if o != kk})
                    if hh:
                        hit = hh
                        break
                if hit:
                    break
            if hit:
                rej["sync " + hit[:45]] = rej.get("sync " + hit[:45], 0) + 1
                continue
            pp = min(c_["panda1_panda2"][0] for c_ in clr)
            rs = min(c_["robot_frame_machine"][0] for c_ in clr[1:])
            if pp < CLR_MIN:
                rej[f"P1-P2 {pp} mm"] = rej.get(f"P1-P2 {pp} mm", 0) + 1
                continue
            # release + retreat (open hand back off along -approach, then lift), string ignored (hand opens around it)
            P.cfg[1] = (q1s[-1], C.CLOSED_PLAN)
            zz = C.unit(Rg[:, 2] - C.unit(Rg[:, 0]) * float(Rg[:, 2] @ C.unit(Rg[:, 0])))
            qr, pr, hr = q, p, None
            for dv, mm in ((-zz, 40), (F.v, 50)):
                qr2, _, hr = P.move(2, qr, pr, pr + dv * mm * 1e-3, Rg, Rg, C.OPEN, step_mm=4)
                if hr:
                    break
                qr, pr = qr2, pr + dv * mm * 1e-3
            if hr:
                rej["retreat " + hr[:45]] = rej.get("retreat " + hr[:45], 0) + 1
                continue
            P.tail_check = "live"
            return {"cycle": k, "grasp_arc_from_mouth_mm": round(sX, 1), "grasp_local": np.round(loc(g), 1).tolist(),
                    "approach_local": np.round(F.local(F.O + z)[0], 2).tolist(), "waypoints": wp,
                    "fed_mm": round(dS, 1), "S_after_mm": round(S_now - dS, 1), "bight_len_mm": round(sX, 1),
                    "bight_sagitta_mm": round(float(sag), 1), "min_P1_P2_mm": pp, "min_robot_solids_mm": rs,
                    "q2_grasp": qg.tolist(), "q2_end": q.tolist(), "q2_retreat": qr.tolist(), "q1_end": q1s[-1].tolist(),
                    "grip_end_local": np.round(gl, 1).tolist(), "take_up_VW": take_used[-1]}, rej
        P.tail_check = "live"
        return None, rej

    # waypoint families (local mm): out = carry outward/up off the frame, then down along the outside toward the passage
    def wps(gl):
        """slack-preserving carry: the grip goes straight toward a point above/outside the passage (its distance to the
        passage only decreases), then down along the outside; families of pre-passage points."""
        fam = []
        for vpre, wpre in ((45, 25), (35, 30), (55, 20), (40, 40)):
            for vend, wend in ((22, 16), (26, 20)):
                fam.append([[-3.0, vpre, wpre], [-3.0, vend, wend]])
        return fam

    # ---------------- cycle 1: live string
    S_now = S0
    q1, q2 = q1_0, q2_0
    best = None
    SXS = [float(x) for x in os.environ.get("KFP_SX", "200,185,215,170,230,155").split(",")]
    for sX in SXS:
        g, sd = run.point_at_arc(s_m + sX * 1e-3)
        if sX > S0 - 40:
            continue
        r, rej = feed_cycle(K0, g, sd, sX, S_now, q2, q1, True, wps(loc(g)))
        out["rejected"][f"c1 sX {sX}"] = rej
        print(f"cycle 1 sX {sX} at {np.round(loc(g), 1)}:", "OK fed " + str(r["fed_mm"]) if r else "--", "" if r else
              sorted(rej.items(), key=lambda kv: -kv[1])[:4], f"{time.time() - T0:.0f} s", flush=True)
        if r:
            best = r
            break
    if not best:
        out["feasible"] = False
        (C.RES / OUTF).write_text(json.dumps(out, indent=1, default=str))
        print("INFEASIBLE at cycle 1", flush=True)
        return
    out["cycles"].append(best)
    S_now, q1, q2 = best["S_after_mm"], np.array(best["q1_end"]), np.array(best["q2_retreat"])
    # ---------------- cycles 2..: predicted bight mouth -> last grip end (length = previous sX), bowing outward
    k = 1
    gl = np.array(best["grip_end_local"])
    blen = best["bight_len_mm"]
    while S_now > S_FINAL + 5 and k < 6:
        k += 1
        bpts, _ = bight(mouth, gl, blen, n=80)
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.array(bpts), axis=0), axis=1))])
        okc = None
        for back in (60, 75, 90, 50, 105):
            sX = blen - back if blen - back > 25 else None
            if sX is None:
                continue
            i = int(np.searchsorted(cum, sX))
            i = min(max(i, 1), len(bpts) - 2)
            gpt, sdl = bpts[i], C.unit(bpts[i + 1] - bpts[i - 1])
            g = run.L(*gpt)
            sd = C.unit(F.world(np.array([sdl])) - F.world(np.zeros((1, 3))))[0] if False else C.unit(run.L(*(gpt + sdl)) - g)
            r, rej = feed_cycle(k, g, sd, sX, S_now, q2, q1, False, wps(gpt))
            out["rejected"][f"c{k} back {back}"] = rej
            print(f"cycle {k} grasp {back} mm back from the grip end (sX {sX:.0f}) at {np.round(gpt, 1)}:",
                  "OK fed " + str(r["fed_mm"]) if r else "--", "" if r else sorted(rej.items(), key=lambda kv: -kv[1])[:4],
                  f"{time.time() - T0:.0f} s", flush=True)
            if r:
                okc = r
                break
        if not okc:
            break
        out["cycles"].append(okc)
        S_now, q1, q2 = okc["S_after_mm"], np.array(okc["q1_end"]), np.array(okc["q2_retreat"])
        gl, blen = np.array(okc["grip_end_local"]), okc["bight_len_mm"]
    out["S_end_mm"] = S_now
    out["feasible"] = S_now <= S_FINAL + 5
    out["after"] = {"snug_pull_and_wrap2": "place_5H_right.json pair 0: pull path ok (min 42 mm), release 50 mm, wrap 2 37 mm"}
    out["runtime_s"] = round(time.time() - T0, 1)
    (C.RES / OUTF).write_text(json.dumps(out, indent=1, default=str))
    print("DONE feasible", out["feasible"], "S_end", S_now, "cycles", len(out["cycles"]), out["runtime_s"], "s", flush=True)


if __name__ == "__main__":
    main()
