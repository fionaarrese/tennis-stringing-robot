r"""kdo_feed_cont.py - continues the SAME physics branch of an active-feed run (2026-11-28).
  P1R  Panda 1 regrasp: Panda 2 holds the loop (verified grip) close to the passage; Panda 1 releases the tail end, plans
       on the live string a grasp RG mm below the passage along the pulled-through tail, approaches, closes (verified).
  FZ   Panda 2 finishes its planned carry (outside waypoint) with force-limited take-up by Panda 1, Panda 1 eases,
       Panda 2 releases (no springback check), planned retreat.
    .venv\Scripts\python.exe ...\kdo_feed_cont.py --tag _f2 --from_ck at_stop --to FZ --record
"""
import argparse
import json
import os

import numpy as np

os.environ.setdefault("KDO_LEAD", "130")
import kdo_core as O   # noqa: E402
import kdo_run as R    # noqa: E402
import kdp_run as KR   # noqa: E402
import kdp_short as KSH  # noqa: E402

C = O.C
T = C.T
TAKE_N = float(os.environ.get("KDO_TAKEN", "2.5"))
RG = float(os.environ.get("KDO_RG", "35"))
TAKE_VW = [float(x) for x in os.environ.get("KDO_TAKEVW", "-1,0.35").split(",")]
FINAL = [float(x) for x in os.environ.get("KDO_FINAL", "-3,22,16").split(",")]


def stages(run, pl, out):
    F, P = run.F, run.P
    S = out["stages"]
    P0 = run.L(C.UA, 0, -1.65)
    tdir = C.unit(run.L(C.UA, *TAKE_VW) - run.L(C.UA, 0, 0))

    def snug():
        return run.arc_at_point(P0) - run.arc_at_point(F.hole["entry"])

    def crossing_u():
        tl = F.local(run.tail()) * 1000
        idx = [k for k in range(len(tl) - 1) if tl[k, 1] >= 0 > tl[k + 1, 1]]
        if not idx:
            return None
        k = idx[-1]
        a_ = tl[k, 1] / (tl[k, 1] - tl[k + 1, 1])
        return round(float(tl[k, 0] + (tl[k + 1, 0] - tl[k, 0]) * a_), 2)
    out["crossing_u"] = []

    def P1R():
        A = run.A[1]
        if not run.A[2].holding:
            raise T.Stop("P1R: Panda 2 does not hold the loop")
        s_p = run.arc_at_point(P0)
        a2 = run.arc_at_pad(2)
        tip0 = run.tail()[-1].copy()
        z_pref = A.R[:, 2].copy()
        run.release(1, "P1R Panda 1 releases the tail end (Panda 2 holds the loop)")
        run.wait(0.4, "P1R watch the free tail end")
        rec_tip = round(float(np.linalg.norm(run.tail()[-1] - tip0)) * 1000, 2)
        slip2 = round(abs(run.arc_at_pad(2) - a2) * 1000, 3)
        R.planned_retreat  # noqa: B018 (Panda 1 backs off below)
        zz = C.unit(z_pref - C.unit(A.R[:, 0]) * float(z_pref @ C.unit(A.R[:, 0])))
        run.allow_tail = {1}
        run.carts(1, run.K_pad(1)[0] - zz * 0.030, A.R, "P1R Panda 1 backs off the tail", speed=0.012, step_mm=2.0)
        run.allow_tail = set()
        run.wait(1.5, "P1R the free tail end settles")
        s_p = run.arc_at_point(P0)
        run.sync_planner()
        zs = [C.unit(z_pref)] + [C.unit(z_pref + e * 0.35) for e in (F.u, -F.u, F.v, -F.v, F.w, -F.w)]
        cands, why, tries = [], {}, []
        for rg in (RG, 50, 70, 90):
            g_, sd_ = run.point_at_arc(s_p + rg * 1e-3)
            c1, w1 = P.poses(1, g_, sd_, C.OPEN, zs=zs, nmax=4, tail_ok=True, extra_seeds=[A.q_cmd])
            c2, w2 = P.poses(1, g_, sd_, C.OPEN, step=20, nmax=4, tail_ok=True, extra_seeds=[A.q_cmd])
            cands += [(z, Rg, q, rg, g_) for z, Rg, q in c1 + c2]
            why[f"rg {rg}"] = {**w1, **w2}
        for z, Rg, q, rg, g in cands:
            RGu = rg
            qa, _, h = P.move(1, q, g, g - z * 0.04, Rg, Rg, C.OPEN, tail_ok=True)
            if h:
                tries.append("approach: " + h[:60])
                continue
            h = P.path(1, A.q_cmd, qa, C.OPEN, n=20)
            if h:
                tries.append("transfer: " + h[:60])
                continue
            run.joint_move(1, qa, "P1R Panda 1 transfers")
            A.R = Rg
            run.allow_tail = {1}
            run.carts(1, g, Rg, "P1R Panda 1 approaches the tail below the passage", speed=0.012)
            for _ in range(5):
                g2, sd2 = run.point_at_arc(run.arc_at_point(P0) + RGu * 1e-3)
                off = g2 - run.pad(1)
                if np.linalg.norm(off) < 0.0008:
                    break
                if np.linalg.norm(off) > 0.035:
                    raise T.Stop(f"P1R: the tail moved {np.linalg.norm(off) * 1000:.1f} mm away")
                run.carts(1, g2, C.rot(sd2, Rg[:, 2]), "P1R Panda 1 follows the tail point", speed=0.008)
            f = run.grasp(1, "P1R Panda 1 regrasps the tail below the passage")
            run.allow_tail = set()
            S["P1R"] = {"grasp_below_passage_mm": RGu, "tip_moved_on_release_mm": rec_tip, "P2_slip_on_release_mm": slip2, "finger_N": f, "grip_local": run.loc(run.pad(1)),
                        "approach_local": np.round(F.local(F.O + z)[0], 2).tolist(), "tries": tries, "S_mm": round(snug() * 1000, 1),
                        "status": run.status("P1R Panda 1 regrasped")}
            return
        raise T.Stop(f"P1R: no live regrasp ({why}; {tries})")

    def FZ():
        s0 = snug()
        Rg = run.A[2].R
        p = run.K_pad(2)[0]
        # planner pre-check of the whole carry (string state changes: robot-string ignored; robots, racket, machine checked);
        # end point and end hand orientation chosen from a few candidates (the hand turns gradually during the carry)
        run.sync_planner()
        P.tail_check = "ignore"
        x = C.unit(Rg[:, 0])
        finals = [FINAL] + [[float(v) for v in f.split(",")] for f in os.environ.get("KDO_FINALS", "").split(";") if f]
        zl = [None, (0.54, -0.46, 0.71), (0.0, -0.6, 0.8), (-0.5, -0.5, 0.7), (0.3, -0.8, 0.5), (0.7, -0.3, 0.6)]
        pick, hs = None, []
        for fin in finals:
            for zz in zl:
                if zz is None:
                    Rf = Rg
                else:
                    z = F.world(np.array([zz])) [0] - F.O
                    z = C.unit(z - x * float(z @ x))
                    Rf = C.rot(x, z)
                q_, _, h = P.move(2, run.A[2].q_cmd, p, run.L(*fin), Rg, Rf, C.CLOSED_PLAN, step_mm=3)
                if h:
                    hs.append(f"{fin} {zz}: {h[:40]}")
                    continue
                pick = (fin, zz, Rf)
                break
            if pick:
                break
        P.tail_check = "live"
        if not pick:
            raise T.Stop(f"FZ planner: no feasible carry ({hs[:6]})")
        tgt, Rf = run.L(*pick[0]), pick[2]
        S["FZ_plan"] = {"final": pick[0], "final_approach_local": pick[1], "rejected": hs[:12]}
        print("FZ plan", S["FZ_plan"]["final"], pick[1], flush=True)
        n = max(1, int(np.ceil(np.linalg.norm(tgt - p) / 0.004)))
        steps, start = [], p
        for i in range(1, n + 1):
            run.carts(2, start + (tgt - start) * i / n, C.slerp(Rg, Rf, i / n), f"FZ Panda 2 carries the strand ({i}/{n})", speed=0.008, step_mm=1.0)
            sa = snug()
            run.max_pull = 0.0
            st = run.carts(1, run.K_pad(1)[0] + tdir * 0.008, run.A[1].R, f"FZ Panda 1 takes up ({i}/{n})", speed=0.008, step_mm=1.0, stop_force=TAKE_N)
            steps.append({"S_mm": round(snug() * 1000, 1), "took_mm": round((sa - snug()) * 1000, 1), "pull_N": round(run.max_pull, 2), "stop": bool(st),
                          "cross_U": crossing_u()})
            if os.environ.get("KDO_AUTO_P1R") and run.loc(run.pad(1))[1] < -100 and i < n:
                P1R()
                steps.append({"P1R": S.pop("P1R")})
                S.setdefault("P1R_list", []).append(steps[-1]["P1R"])
        run.max_pull = 0.0
        run.carts(1, run.K_pad(1)[0] + tdir * 0.020, run.A[1].R, "FZ Panda 1 final take-up", speed=0.006, step_mm=1.0, stop_force=TAKE_N)
        if os.environ.get("KDO_EASE", "0") == "1":
            run.carts(1, run.K_pad(1)[0] - tdir * 0.002, run.A[1].R, "FZ Panda 1 eases", speed=0.004, step_mm=0.5)
        run.wait(0.2, "FZ hold")
        S_rel, tip0, a1 = snug(), run.tail()[-1].copy(), run.arc_at_pad(1)
        g2 = run.loc(run.pad(2))
        guided = None
        if os.environ.get("KDO_GUIDE", "0") == "1":
            # aligned sliding guide: the strand already runs along hand x through the fingers
            A2 = run.A[2]
            A2.closing = True
            try:
                run.fingers(2, C.CLOSED_PLAN, "FZ Panda 2 eases its grip into a guide", ramp=0.3, wait=0.1)
                A2.holding = False
                run.fingers(2, KR.GUIDE, "FZ Panda 2 opens to an aligned sliding guide", ramp=0.3, wait=0.3)
            finally:
                A2.closing = False
            run.allow_tail = {2}
            V4, W4 = pl["pull_to_VW"]
            sg = float(os.environ.get("KDO_SG", "0.080"))
            s_g0 = snug()
            run.max_pull = 0.0
            st = run.carts(1, run.K_pad(1)[0] + tdir * 0.25, run.A[1].R, "FZ Panda 1 pulls the loop through the aligned guide",
                           speed=0.008, step_mm=1.0, stop_force=8.0, stop_fn=lambda: snug() < sg)
            run.wait(0.3, "FZ guided hold")
            guided = {"cross_U": crossing_u(), "S_before_mm": round(s_g0 * 1000, 1), "S_after_mm": round(snug() * 1000, 1), "stopped": st,
                      "max_pull_N": round(run.max_pull, 2), "guide_N": {k: round(v, 2) for k, v in run.finger_forces(2)[0].items()}}
            print("guided pull", guided, flush=True)
            run.fingers(2, C.OPEN, "FZ Panda 2 opens the guide fully", ramp=0.5, wait=0.0)
        else:
            run.release(2, "FZ Panda 2 releases the fed strand (Panda 1 holds)")
        r = {"guided_pull": guided, "steps": steps, "S_before_mm": round(s0 * 1000, 1), "S_at_release_mm": round(S_rel * 1000, 1),
             "S_after_release_mm": round(snug() * 1000, 1), "release_grip_local": g2,
             "P1_slip_at_release_mm": round(abs(run.arc_at_pad(1) - a1) * 1000, 3),
             "tip_moved_at_release_mm": round(float(np.linalg.norm(run.tail()[-1] - tip0)) * 1000, 2)}
        r["retreat"] = R.planned_retreat(run, 2, "FZ Panda 2")
        r["S_right_after_retreat_mm"] = round(snug() * 1000, 1)
        run.wait(0.4, "FZ watch (Panda 2 clear)")
        r["S_after_mm"] = round(snug() * 1000, 1)
        r["cross_U_after"] = crossing_u()
        r["status"] = run.status("FZ cycle done, Panda 2 clear")
        r["clearance"] = P.clearance({1: (run.A[1].q_cmd, C.CLOSED_PLAN), 2: (run.A[2].q_cmd, C.OPEN)})
        S["FZ"] = r

    def G1():
        A2 = run.A[2]
        c0, tip0 = crossing_u(), run.tail()[-1].copy()
        run.allow_tail = {2}
        A2.closing = True
        try:
            run.fingers(2, C.GRASP_CMD, "G1 Panda 2 closes its sliding guide into a grip (no release)", ramp=0.5, wait=0.2)
        finally:
            A2.closing = False
        f_, _ = run.finger_forces(2)
        run.mon["max_grip_N"] = max(run.mon["max_grip_N"], round(min(f_.values()), 2))
        if min(f_.values()) < C.MIN_GRIP_N:
            raise T.Stop(f"G1: Panda 2 did not grip the passage-side leg ({f_})")
        A2.holding = True
        A2.grip_arc = run.arc_at_pad(2)
        run.allow_tail = set()
        run.wait(0.2, "G1 both hold")
        S["G1"] = {"finger_N": {k: round(v, 2) for k, v in f_.items()}, "cross_U_before": c0, "cross_U": crossing_u(),
                   "tip_moved_mm": round(float(np.linalg.norm(run.tail()[-1] - tip0)) * 1000, 2), "S_mm": round(snug() * 1000, 1),
                   "grip_local": run.loc(run.pad(2)), "status": run.status("G1 Panda 2 grips the passage-side leg")}

    return {"at_stop": lambda: None, "P1R": P1R, "FZ": FZ, "G1": G1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_f2c")
    ap.add_argument("--from_ck", default="at_stop")
    ap.add_argument("--from_tag", default="_f2")
    ap.add_argument("--to", default="FZ")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    pl = R.placement()
    run = R.make_run(a.tag, pl)
    rec = KSH.Rec30(run) if a.record else None
    out = {"site": O.SITE, "resume": f"{a.from_tag} {a.from_ck} (same physics branch)", "stages": {}}
    run.load(a.from_ck, tag=a.from_tag)
    print("resumed", a.from_tag, a.from_ck, "holding", {k: v.holding for k, v in run.A.items()}, "S", round(
        (run.arc_at_point(run.L(C.UA, 0, -1.65)) - run.arc_at_point(run.F.hole["entry"])) * 1000, 1), flush=True)
    order = ["P1R", "FZ"] if a.from_ck == "at_stop" else (["G1", "FZ"] if a.from_ck == "after_H3" else ["FZ"])
    a.from_ck = None
    KR.execute(run, stages(run, pl, out), order, a, out, rec)


if __name__ == "__main__":
    main()
