r"""kdo_feed.py - guarded physics: ACTIVE hand-over-hand loop feed at the official 5H tie-off (2026-11-28).
Resumes the validated guide-release state (stage_05 = _o10 after_H5r). Per cycle (plan: results/feed_plan_5H_right.json):
  Fk-a  Panda 2 plans on the LIVE string a grasp of the passage-side leg at arc sX from the mouth, approaches, closes (verified).
  Fk-b  Panda 2 carries the grip through the planned outside waypoints in 4 mm increments; after each increment Panda 1
        takes up the slack between the grip and the passage, force-limited (stop at 2.5 N on its hand); feed ratio watched.
  Fk-c  Panda 1 eases 2 mm (unloads the strand), Panda 2 releases, verified no springback, planned retreat.
Then FS: Panda 1 pulls the tail snug (S <= 50 mm, 8 N stop). Every physics step is monitored (unchanged limits).
    .venv\Scripts\python.exe six_mains\experimental\knot_dual_panda_official\kdo_feed.py --tag _f1 --record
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
INC = 0.004


def stages(run, pl, plan, out):
    F, P = run.F, run.P
    S = out["stages"]
    P0 = run.L(C.UA, 0, -1.65)
    V4, W4 = pl["pull_to_VW"]
    pdir = C.unit(run.L(C.UA, V4, W4) - P0)

    def snug():
        return run.arc_at_point(P0) - run.arc_at_point(F.hole["entry"])

    def grasp_live(sX, z_pref, label):
        s_m = run.arc_at_point(F.hole["entry"])
        g, sd = run.point_at_arc(s_m + sX * 1e-3)
        run.sync_planner()
        zs = [C.unit(z_pref)] + [C.unit(z_pref + e * 0.35) for e in (F.u, -F.u, F.v, -F.v, F.w, -F.w)]
        cands, why = P.poses(2, g, sd, C.OPEN, zs=zs, nmax=6, tail_ok=True, extra_seeds=[run.A[2].q_cmd])
        if not cands:
            cands, why2 = P.poses(2, g, sd, C.OPEN, step=30, nmax=6, tail_ok=True, extra_seeds=[run.A[2].q_cmd])
            why.update(why2)
        tries = []
        for z, Rg, q in cands:
            qa, _, h = P.move(2, q, g, g - z * 0.04, Rg, Rg, C.OPEN, tail_ok=True)
            if h:
                tries.append("approach: " + h[:60])
                continue
            h = P.path(2, run.A[2].q_cmd, qa, C.OPEN, n=20)
            if h:
                tries.append("transfer: " + h[:60])
                continue
            run.joint_move(2, qa, f"{label}: Panda 2 transfers")
            run.A[2].R = Rg
            run.allow_tail = {2}
            run.carts(2, g, Rg, f"{label}: Panda 2 approaches the loop", speed=0.012)
            for _ in range(3):
                g2, sd2 = run.point_at_arc(run.arc_at_point(F.hole["entry"]) + sX * 1e-3)
                off = g2 - run.pad(2)
                if np.linalg.norm(off) < 0.0008:
                    break
                if np.linalg.norm(off) > 0.015:
                    raise T.Stop(f"{label}: the loop moved {np.linalg.norm(off) * 1000:.1f} mm away")
                run.carts(2, g2, C.rot(sd2, Rg[:, 2]), f"{label}: Panda 2 follows the string point", speed=0.008)
            f = run.grasp(2, f"{label}: Panda 2 closes on the passage-side leg")
            run.allow_tail = set()
            return {"finger_N": f, "approach_local": np.round(F.local(F.O + z)[0], 2).tolist(),
                    "grip_local": run.loc(run.pad(2)), "tries": tries}
        raise T.Stop(f"{label}: no live grasp ({why}; {tries})")

    def cycle(k, c):
        lab = f"F{k}"
        r = {"plan_sX_mm": c["grasp_arc_from_mouth_mm"], "take_up_VW": c.get("take_up_VW")}
        tdir = C.unit(run.L(C.UA, *c["take_up_VW"]) - run.L(C.UA, 0, 0)) if c.get("take_up_VW") else pdir
        s0, a1 = snug(), run.arc_at_pad(1)
        r["grasp"] = grasp_live(c["grasp_arc_from_mouth_mm"], F.world(np.array([c["approach_local"]]))[0] - F.O, lab)
        Rg = run.A[2].R
        steps = []
        p = run.K_pad(2)[0]
        for wl in c["waypoints"]:
            tgt = run.L(*wl)
            n = max(1, int(np.ceil(np.linalg.norm(tgt - p) / INC)))
            start = p
            for i in range(1, n + 1):
                p = start + (tgt - start) * i / n
                run.carts(2, p, Rg, f"{lab}: Panda 2 carries the loop ({len(steps) + 1})", speed=0.008, step_mm=1.0)
                sa = snug()
                p1 = run.K_pad(1)[0]
                run.max_pull = 0.0
                st = run.carts(1, p1 + tdir * 0.008, run.A[1].R, f"{lab}: Panda 1 takes up ({len(steps) + 1})",
                               speed=0.008, step_mm=1.0, stop_force=TAKE_N)
                f2 = float(np.linalg.norm(run.finger_forces(2)[1]))
                steps.append({"S_mm": round(snug() * 1000, 1), "took_mm": round((sa - snug()) * 1000, 1), "pull_N": round(run.max_pull, 2),
                              "P2_string_N": round(f2, 2), "rk_N": run.mon["max_racket_force_N"], "stop": bool(st)})
                if f2 > 12.0:
                    raise T.Stop(f"{lab}: string pulls {f2:.1f} N on Panda 2's grip (jam)")
        # final take-up to 2.5 N, then ease 2 mm to unload the strand before the release
        run.max_pull = 0.0
        p1 = run.K_pad(1)[0]
        run.carts(1, p1 + tdir * 0.020, run.A[1].R, f"{lab}: Panda 1 final take-up", speed=0.006, step_mm=1.0, stop_force=TAKE_N)
        run.carts(1, run.K_pad(1)[0] - tdir * 0.002, run.A[1].R, f"{lab}: Panda 1 eases", speed=0.004, step_mm=0.5)
        run.wait(0.2, f"{lab}: hold")
        S_rel, tip0, a1r = snug(), run.tail()[-1].copy(), run.arc_at_pad(1)
        g2loc = run.loc(run.pad(2))
        run.release(2, f"{lab}: Panda 2 releases the fed strand (Panda 1 holds)")
        run.wait(0.5, f"{lab}: watch the released loop")
        r.update(feed_steps=steps, S_before_mm=round(s0 * 1000, 1), S_at_release_mm=round(S_rel * 1000, 1),
                 S_after_release_mm=round(snug() * 1000, 1), release_grip_local=g2loc,
                 P1_slip_at_release_mm=round(abs(run.arc_at_pad(1) - a1r) * 1000, 3),
                 tip_moved_at_release_mm=round(float(np.linalg.norm(run.tail()[-1] - tip0)) * 1000, 2),
                 P1_take_up_total_mm=round((run.arc_at_pad(1) - a1) * 1000, 1))
        r["retreat"] = R.planned_retreat(run, 2, f"{lab} Panda 2")
        run.wait(0.4, f"{lab}: watch (Panda 2 clear)")
        r["S_after_mm"] = round(snug() * 1000, 1)
        r["status"] = run.status(f"{lab} fed, Panda 2 clear")
        r["clearance"] = P.clearance({1: (run.A[1].q_cmd, C.CLOSED_PLAN), 2: (run.A[2].q_cmd, C.OPEN)})
        S[lab] = r
        if r["S_after_mm"] > r["S_before_mm"] - 15:
            raise T.Stop(f"{lab}: fed only {r['S_before_mm'] - r['S_after_mm']:.1f} mm")

    fns = {}
    for k, c in enumerate(plan["cycles"], plan.get("k0", 1)):
        fns[f"F{k}"] = (lambda k=k, c=c: cycle(k, c))

    def FS():
        s0 = snug()
        run.max_pull = 0.0
        p4 = run.L(C.UA, V4, W4)
        st = run.carts(1, p4, C.held_R(C.unit(p4 - P0), run.A[1].R), "FS Panda 1 pulls the tail snug", speed=0.010,
                       stop_force=8.0, stop_fn=lambda: snug() < 0.050)
        run.wait(0.4, "FS hold")
        S["FS"] = {"stopped": st, "max_pull_N": round(run.max_pull, 2), "S_before_mm": round(s0 * 1000, 1),
                   "S_after_mm": round(snug() * 1000, 1), "status": run.status("FS pulled through")}
        if snug() > 0.060:
            raise T.Stop(f"FS: snug pull stopped at S {snug() * 1000:.1f} mm ({st})")
    fns["FS"] = FS
    for k in range(0, 9):
        fns.setdefault(f"F{k}", lambda: None)
    fns["H5r"] = lambda: None
    return fns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_f1")
    ap.add_argument("--to", default="FS")
    ap.add_argument("--from_ck", default="H5r")
    ap.add_argument("--from_tag", default="_o10")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--plan", default="feed_plan_5H_right.json")
    a = ap.parse_args()
    plan = json.loads((C.RES / a.plan).read_text())
    pl = R.placement()
    run = R.make_run(a.tag, pl)
    rec = KSH.Rec30(run) if a.record else None
    out = {"site": O.SITE, "plan": a.plan, "resume": f"{a.from_tag} after_{a.from_ck}", "stages": {}}
    k0 = plan.get("k0", 1)
    order = [a.from_ck] + [f"F{k}" for k in range(k0, k0 + len(plan["cycles"]))] + ["FS"]
    print("order", order, flush=True)
    KR.execute(run, stages(run, pl, plan, out), order, a, out, rec)


if __name__ == "__main__":
    main()
