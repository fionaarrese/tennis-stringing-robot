r"""kdo_run.py - guarded physics, two repositioned Pandas at the official 5H tie-off (M13-head, shared hole).
Reuses kdp_core / kdp_run stages unchanged (H0 assisted init + grasp, H1 push, H2 live receive, H3 sliding guide,
H4 guided pull, H5c guide->grip walk-down + release, H6 snug pull); kdo_core supplies the site, the shared tie-off bore
and Panda 1's new base. Placement row: results/place_<site>.json (best feasible pair, or KDO_PAIR=index).
Checkpoints: six_mains/checkpoints/knot_dual_panda_official/ (after_<stage>; failures *_at_stop).
    .venv\Scripts\python.exe six_mains\experimental\knot_dual_panda_official\kdo_run.py --tag _o1 --to H6 --record
"""
import argparse
import json
import math
import os

import numpy as np

import kdo_core as O
import kdp_run as KR
import kdp_short as KSH

C = O.C
C.CK = C.SIX / "checkpoints" / "knot_dual_panda_official"     # kdp_short set its own folder on import: reset
LEAD = float(os.environ.get("KDO_LEAD", "90"))
TIP_V = float(os.environ.get("KDO_TIPV", "8"))


def placement():
    js = json.loads((C.RES / f"place_{O.SITE}{O.PLACE_TAG}.json").read_text())
    rows = [r for r in js["pairs"] if r.get("ok")]
    if os.environ.get("KDO_PAIR"):
        r = js["pairs"][int(os.environ["KDO_PAIR"])]
    else:
        r = max(rows, key=lambda r: r["score"])
    pl = dict(r)
    pl.update(base=r["P2_base"], base_z_m=r["P2_z"], yaw_deg=r["P2_yaw_deg"], depth_mm=60, lead_mm=LEAD, pusher=2, receiver=1,
              handoff_clearance_mm=r["handoff_mm"])
    if os.environ.get("KDO_PULL"):
        pl["pull_to_VW"] = [float(v) for v in os.environ["KDO_PULL"].split(",")]
    O.P1_BASE.update(base=tuple(r["P1_base"]), yaw=math.radians(r["P1_yaw_deg"]), bz=r["P1_z"])
    return pl


def make_run(tag, pl):
    F = C.KS.Frame()
    pts = C.tail_points(F, lead=LEAD, tip_v=TIP_V, extra=float(os.environ.get("KDO_EXTRA", "0")))
    run = C.DualRun(pts, tag, tuple(pl["base"]), math.radians(pl["yaw_deg"]), bz2=pl["base_z_m"])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    run.tail_out_mm = round(float(seg.sum() - run.arc_at_point(F.hole["entry"])) * 1000, 1)
    return run


def planned_retreat(run, k, label):
    """open hand k leaves the string by the first multi-segment escape (planned on the live state; the fingers may touch
    the tail lightly - the per-step monitor still limits the open hand to 1 N): slide the strand off the fingertips
    (back along the approach), leave the loop's plane sideways (+-U), then lift."""
    F, P, A = run.F, run.P, run.A[k]
    R = A.R
    sd = C.unit(R[:, 0])
    z = C.unit(R[:, 2] - sd * (R[:, 2] @ sd))
    seqs = [[(f"-approach {b}", -z, b), ("lift 60", F.v, 60)] for b in (50, 45, 55)]
    if os.environ.get("KDO_ESC_W") == "1":      # horizontal back-off first (loop top right above the hand)
        seqs = [[("-W 45", -F.w, 45), ("-W+lift 30", C.unit(F.v - F.w), 30), ("lift 40", F.v, 40)],
                [("-W 60", -F.w, 60), ("lift 60", F.v, 60)]] + seqs
    for back in (18, 25, 12):
        for side in (F.u, -F.u):
            for up in (F.v, C.unit(F.v - z)):
                seqs.append([(f"-approach {back}", -z, back), (f"{'+' if side @ F.u > 0 else '-'}U 60", side, 60), ("lift 60", up, 60)])
    seqs += [[("-approach 25", -z, 25), ("lift 60", F.v, 60)], [("+W 25", F.w, 25), ("lift 60", F.v, 60)]]
    hold = {kk for kk, a_ in run.A.items() if a_.holding}
    run.allow_tail = {k}
    run.sync_planner()
    P.holding = hold | {k}
    tried = {}
    for seq in seqs:
        q, p = A.q_cmd.copy(), run.K_pad(k)[0]
        ok = True
        for nm, dv, mm in seq:
            p1 = p + dv * mm * 1e-3
            q1, _, h = P.move(k, q, p, p1, R, R, C.OPEN, step_mm=3)
            if h:
                tried[" > ".join(x[0] for x in seq)] = f"{nm}: {h[:50]}"
                ok = False
                break
            q, p = q1, p1
        if not ok:
            continue
        p = run.K_pad(k)[0]
        for nm, dv, mm in seq:
            p = p + dv * mm * 1e-3
            run.carts(k, p, R, f"{label}: {nm} mm", speed=0.012, step_mm=2.0)
        run.allow_tail = set()
        return {"escape": [x[0] for x in seq], "rejected": tried}
    raise C.T.Stop(f"{label}: no planned retreat ({tried})")


def extra_stages(run, pl, out, fns):
    S = out["stages"]

    def H5r():
        """the guide (barely loaded after H3) opens fully; Panda 2 leaves by a planned retreat; Panda 1 keeps holding."""
        a0 = run.arc_at_pad(1)
        tip0 = run.tail()[-1].copy()
        f0 = {kk: round(v, 3) for kk, v in run.finger_forces(2)[0].items()}
        unl = []
        if os.environ.get("KDO_UNLOAD") == "1":
            # validated kdp_run H5 primitive: follow the strand with the guide in the direction it presses until it unloads
            A2 = run.A[2]
            for _ in range(40):
                f_, net = run.finger_forces(2)
                tot = sum(f_.values())
                unl.append(round(tot, 2))
                if tot < 0.6:
                    break
                dirn = C.unit(net - C.unit(A2.R[:, 0]) * float(net @ C.unit(A2.R[:, 0])))
                run.carts(2, run.K_pad(2)[0] + dirn * 0.001, A2.R, "H5 Panda 2 follows the strand to unload the guide", speed=0.004, step_mm=0.5)
                run.wait(0.05, "H5 settle")
        run.fingers(2, C.OPEN, "H5 Panda 2 opens its guide fully (Panda 1 holds)", ramp=0.5, wait=0.2)
        r = planned_retreat(run, 2, "H5 Panda 2")
        run.wait(0.4, "H5 watch (Panda 1 holds, Panda 2 clear)")
        r.update(guide_N_before=f0, unload_N=unl, receiver_slip_mm=round(abs(run.arc_at_pad(1) - a0) * 1000, 3),
                 tip_moved_mm=round(float(np.linalg.norm(run.tail()[-1] - tip0)) * 1000, 2), status=run.status("H5 Panda 2 clear"))
        S["H5r"] = r

    def H6u():
        """Panda 1 pulls the tail snug toward L(UA+dU, V, W) (KDO_PULLU = dU,V,W mm), force stop 8 N, stop at S <= 50 mm."""
        F, P0 = run.F, run.L(C.UA, 0, -1.65)
        du, V4, W4 = [float(x) for x in os.environ.get("KDO_PULLU", "-80,-140,60").split(",")]
        p4 = run.L(C.UA + du, V4, W4)

        def snug():
            return run.arc_at_point(P0) - run.arc_at_point(F.hole["entry"])
        s0 = snug()
        run.max_pull = 0.0
        st = run.carts(1, p4, C.held_R(C.unit(p4 - P0), run.A[1].R), "H6 Panda 1 pulls the tail snug", speed=0.012,
                       stop_force=8.0, stop_fn=lambda: snug() < 0.050)
        run.wait(0.3, "H6 hold")
        S["H6u"] = {"pull_to_UVW": [du, V4, W4], "stopped": st, "max_pull_N": round(run.max_pull, 2), "S_before_mm": round(s0 * 1000, 1),
                    "S_after_mm": round(snug() * 1000, 1), "status": run.status("H6 pulled")}

    def H4g():
        """guided pull (Panda 2's sliding guide from H3 stays): Panda 1 pulls toward the planned direction until the strand
        mouth -> passage is KDO_SG m or the pull reaches 8 N (no stop raised: the guide is then released by H5r)."""
        F, P0 = run.F, run.L(C.UA, 0, -1.65)
        V4, W4 = pl["pull_to_VW"]
        p4 = run.L(C.UA, V4, W4)
        sg = float(os.environ.get("KDO_SG", "0.150"))

        def snug():
            return run.arc_at_point(P0) - run.arc_at_point(F.hole["entry"])
        s0 = snug()
        run.max_pull = 0.0
        st = run.carts(1, p4, C.held_R(C.unit(p4 - P0), run.A[1].R), "H4 Panda 1 pulls the tail through (Panda 2 guides the loop)",
                       speed=0.012, stop_force=8.0, stop_fn=lambda: snug() < sg)
        run.wait(0.3, "H4 hold")
        S["H4g"] = {"stopped": st, "max_pull_N": round(run.max_pull, 2), "S_before_mm": round(s0 * 1000, 1), "S_after_mm": round(snug() * 1000, 1),
                    "guide_finger_N": {k: round(v, 3) for k, v in run.finger_forces(2)[0].items()}, "status": run.status("H4 guided pull")}

    fns["H4g"] = H4g
    fns["H5r"] = H5r
    fns["H6u"] = H6u
    return fns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_o1")
    ap.add_argument("--to", default="H6")
    ap.add_argument("--from_ck", default=None)
    ap.add_argument("--from_tag", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--order", default="C")
    a = ap.parse_args()
    a.feed = False
    pl = placement()
    run = make_run(a.tag, pl)
    rec = KSH.Rec30(run) if a.record else None
    out = {"site": O.SITE, "holes": [C.KS.HOLE_T, C.KS.HOLE_A0, C.KS.HOLE_A1], "P1_base": O.P1_BASE,
           "placement": {k: pl[k] for k in ("base", "base_z_m", "yaw_deg", "depth_mm", "lead_mm", "behind_mm", "pusher", "receiver",
                                            "P2_push_approach_local", "P1_recv_approach_local", "pull_to_VW", "score")},
           "tail_pieces": run.n, "tail_out_of_mouth_mm": run.tail_out_mm, "grommet": C.KG.INFO, "stages": {}}
    out["init_status"] = run.status("init", quiet=True)
    print("tail out of the mouth", run.tail_out_mm, "mm,", run.n, "pieces; P1", O.P1_BASE, "P2", pl["base"], pl["base_z_m"], flush=True)
    order = {"C": KR.ORDER_C, "H": KR.ORDER, "R": ["H0", "H1", "H2", "H3", "H5r", "H6"], "U": ["H0", "H1", "H2", "H3", "H5r", "H6u"], "G": ["H0", "H1", "H2", "H3", "H4g", "H5r", "H6u"]}[a.order]
    KR.execute(run, extra_stages(run, pl, out, KR.handoff_stages(run, pl, out)), order, a, out, rec)


if __name__ == "__main__":
    main()
