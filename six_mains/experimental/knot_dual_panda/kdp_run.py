r"""kdp_run.py - guarded physics, two Pandas at the C15-y tie-off (2026-11-27).
Milestone 1 (coordinated handoff). Roles from the placement (placement5: PUSHER = Panda 2 from above, RECEIVER = Panda 1
below the frame):
  H0  ASSISTED INITIALIZATION: tail hanging above the passage between the pusher's open fingers (as knot_tip_recovery);
      receiver at a ready pose. The pusher closes (verified grip).
  H1  the pusher pushes the tip ~60 mm under the anchor (held).
  H2  the receiver plans on the LIVE string a grasp 10-20 mm above the tip, transfers, approaches, follows, closes; grip verified.
  H3  only then the pusher eases and opens (the tail stays held by the receiver) and retreats.
  H4  the receiver pulls the tail through (down and out) until the strand mouth -> passage is snug (or 8 N).
    .venv\Scripts\python.exe six_mains\experimental\knot_dual_panda\kdp_run.py --tag _h1 --to H4 [--from_ck H1] [--record]
"""
import argparse
import json
import math
import pickle
import time

import mujoco
import numpy as np

import kdp_core as C

T = C.T
ORDER = ["H0", "H1", "H2", "H3", "H4", "H5", "H6"]
ORDER_C = ["H0", "H1", "H2", "H3", "H4", "H5c", "H6"]
ORDER_FEED = ["H0", "H1", "H2", "F3", "F4", "F5", "F6"]
SWING_DEG = float(__import__("os").environ.get("KDP_SWING", "15"))                   # F3: outward swing of the held lead about the anchor top before the release
S_GRIP = 0.070                     # F3: the loop-control grasp, this far from the grommet mouth along the strand
GUIDE = 0.00085                    # finger position: sliding guide, ~0.4 mm clear of the string each side
H5_SLACK = 0.008                   # H5: slack given by the receiver before the guide opens (m)
S_GUIDE = float(__import__("os").environ.get("KDP_SGUIDE", "0.110"))                    # pull with the guide until the strand mouth -> passage is this short
S_SNUG = 0.050
SEL = ((0.35, 0.1), 0.70)          # selected Panda 2 base (placement5: +x side, opposite Panda 1)
EXTRA = float(__import__("os").environ.get("KDP_EXTRA", "0"))   # loop height added to the knot_tip_recovery shape (mm)
LEAN = float(__import__("os").environ.get("KDP_LEAN", "30"))   # assisted loop leans out of the frame (mm)
LEAD_EXTRA = 5.0                    # push end 5 mm higher than planned (hand-frame clearance 2.0 mm in the plan)


def placement():
    rows = json.loads((C.RES / "placement5.json").read_text())
    ok = [r for r in rows if r.get("ok")]
    pl = [r for r in ok if tuple(r["base"]) == SEL[0] and abs(r["base_z_m"] - SEL[1]) < 1e-6][0]
    pl["lead_mm"] = pl["depth_mm"] + 30 + LEAD_EXTRA
    return pl


def render(run, states, path, fps=20, title=None):
    import imageio.v2 as iio
    from PIL import Image, ImageDraw
    d2 = mujoco.MjData(run.m)
    frames = []
    d_live = run.d
    for t_, qpos, label in states:
        d2.qpos[:] = qpos
        mujoco.mj_forward(run.m, d2)
        run.d = d2
        img = Image.fromarray(run.shot2("", out=True))
        dr = ImageDraw.Draw(img)
        txt = [title or "TWO PANDAS, EXISTING SLIM FINGERS - refined string model + experimental grommet (research simulation, recorded states)",
               "ASSISTED INITIALIZATION: tail pre-formed above the passage between the pusher's open fingers; all later motion is the robots",
               f"t = {t_:6.2f} s   {label}"]
        for i, s in enumerate(txt):
            dr.rectangle([0, 18 * i, 1280, 18 * i + 17], fill=(0, 0, 0))
            dr.text((6, 18 * i + 2), s, fill=(255, 255, 255))
        frames.append(np.asarray(img))
    run.d = d_live
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists(), f"refusing to overwrite {path}"
    iio.mimwrite(path, frames, fps=fps, quality=8, macro_block_size=16)


class Rec:
    """records (t, qpos, label) every 50 ms from the run's step (rendered afterwards, separately from physics)."""

    def __init__(self, run):
        self.run, self.states = run, []
        self._step = run.step

        def step(label):
            self._step(label)
            if run._k % 100 == 0:
                self.states.append((float(run.d.time), run.d.qpos.copy(), label))
        run.step = step


def make_run(tag, pl):
    F = C.KS.Frame()
    pts = C.tail_points(F, lead=float(pl["lead_mm"]), extra=EXTRA, lean=LEAN)
    return C.DualRun(pts, tag, tuple(pl["base"]), math.radians(pl["yaw_deg"]), bz2=pl["base_z_m"])


def handoff_stages(run, pl, out):
    m, d, F, P = run.m, run.d, run.F, run.P
    S = out["stages"]
    sdir = -F.v
    P0 = run.L(C.UA, 0, -1.65)
    depth = float(pl["depth_mm"])
    Sx, Rv = pl["pusher"], pl["receiver"]
    NS, NR = run.A[Sx].name, run.A[Rv].name

    def snug():
        return run.arc_at_point(P0) - run.arc_at_point(F.hole["entry"])

    def H0():
        As, Ar = run.A[Sx], run.A[Rv]
        q_plan = np.array(pl[f"q{Sx}_start"])
        p_plan, R_plan = P.arm[Sx].fk(q_plan)
        p_s = run.L(C.UA, run.tip_local()[1] + pl["lead_mm"], -1.65)
        qs = P.ik(Sx, p_s, R_plan, [q_plan])
        if qs is None:
            raise T.Stop("H0: no IK for the pusher start pose")
        d.qpos[As.qadr] = qs
        d.qpos[As.fadr] = C.OPEN
        As.q_cmd, As.f_cmd = qs.copy(), C.OPEN
        qa = np.array(pl[f"q{Rv}_approach"])
        pa, Ra = P.arm[Rv].fk(qa)
        qr = P.ik(Rv, pa - Ra[:, 2] * 0.15, Ra, [qa])
        qr = qr if qr is not None else qa
        d.qpos[Ar.qadr] = qr
        d.qpos[Ar.fadr] = C.OPEN
        Ar.q_cmd, Ar.f_cmd = qr.copy(), C.OPEN
        mujoco.mj_forward(m, d)
        As.R = P.arm[Sx].fk(qs)[1]
        Ar.R = P.arm[Rv].fk(qr)[1]
        run.sync_planner()
        out["init_collisions"] = {NS: P.collide(Sx, qs, C.OPEN, tail_ok=True), NR: P.collide(Rv, qr, C.OPEN)}
        out["init_pad_to_tail_mm"] = round(float(np.min(np.linalg.norm(run.tail() - run.pad(Sx), axis=1))) * 1000, 2)
        run.wait(0.15, f"H0 settle ({NS} open around the tail)")
        S["H0"] = {"grip_pusher": run.grasp(Sx, f"H0 {NS} grasps the tail lead"), "status": run.status(f"H0 {NS} grasped")}

    def H1():
        As = run.A[Sx]
        p1 = run.K_pad(Sx)[0] + sdir * (depth + run.tip_local()[1]) * 1e-3
        run.carts(Sx, p1, As.R, f"H1 {NS} pushes the tip under the anchor", speed=0.010)
        run.wait(0.2, "H1 hold")
        S["H1"] = {"status": run.status("H1 pushed"), "tip_local_mm": run.tip_local()}
        if run.tip_local()[1] > -depth + 8:
            raise T.Stop(f"H1: the tip did not advance (V {run.tip_local()[1]} mm)")

    def H2():
        behind = pl["behind_mm"] * 1e-3
        g, td = run.point_from_tip(behind)
        run.sync_planner()
        z_pref = F.world(np.array([pl[f"P{Rv}_recv_approach_local"]]))[0] - F.O
        zs = [C.unit(z_pref)] + [C.unit(z_pref + e * 0.35) for e in (F.u, -F.u, F.v, -F.v)]
        cands, why = P.poses(Rv, g, td, C.OPEN, zs=zs, nmax=3, extra_seeds=[np.array(pl[f"q{Rv}_grasp"]), run.A[Rv].q_cmd])
        if not cands:
            cands, why2 = P.poses(Rv, g, td, C.OPEN, step=15, nmax=4, extra_seeds=[np.array(pl[f"q{Rv}_grasp"])])
            why.update(why2)
        r = {"grasp_point_local": run.loc(g), "tries": []}
        for z, R, q in cands:
            qa, _, h = P.move(Rv, q, g, g - z * 0.10, R, R, C.OPEN)
            if h:
                r["tries"].append("approach: " + h)
                continue
            h = P.path(Rv, run.A[Rv].q_cmd, qa, C.OPEN)
            if h:
                r["tries"].append("transfer: " + h)
                continue
            run.joint_move(Rv, qa, f"H2 {NR} transfers to its approach pose")
            run.A[Rv].R = R
            run.carts(Rv, g, R, f"H2 {NR} approaches the emerging tail", speed=0.015)
            for k in range(3):
                g2, sd2 = run.point_from_tip(behind)
                off = g2 - run.pad(Rv)
                if np.linalg.norm(off) < 0.0008:
                    break
                if np.linalg.norm(off) > 0.015:
                    raise T.Stop(f"H2: the string point moved {np.linalg.norm(off) * 1000:.1f} mm away")
                run.carts(Rv, g2, C.rot(sd2, R[:, 2]), f"H2 {NR} follows the string point", speed=0.01)
            f = run.grasp(Rv, f"H2 {NR} closes")
            r.update(finger_N=f, approach_local=np.round(F.local(F.O + z)[0], 2).tolist(), pad_local=run.loc(run.pad(Rv)),
                     clearance=P.clearance({Sx: (run.A[Sx].q_cmd, C.CLOSED_PLAN), Rv: (run.A[Rv].q_cmd, C.CLOSED_PLAN)}))
            r["status"] = run.status("H2 both hold")
            S["H2"] = r
            return
        r["why"] = why
        S["H2"] = r
        raise T.Stop(f"H2: no collision-free live grasp for {NR}")

    def H3():
        """the pusher converts its grip into a sliding guide (no squeeze) - the receiver holds the tail."""
        tip0 = run.tail()[-1].copy()
        a0 = run.arc_at_pad(Rv)
        As = run.A[Sx]
        As.closing = True
        try:
            run.fingers(Sx, C.CLOSED_PLAN, f"H3 {NS} eases its grip ({NR} holds)", ramp=0.3, wait=0.1)
            As.holding = False
            run.fingers(Sx, GUIDE, f"H3 {NS} opens to a sliding guide", ramp=0.3, wait=0.3)
        finally:
            As.closing = False
        run.allow_tail = {Sx}
        f, _ = run.finger_forces(Sx)
        S["H3"] = {"tip_moved_mm": round(float(np.linalg.norm(run.tail()[-1] - tip0)) * 1000, 2),
                   "receiver_slip_mm": round(abs(run.arc_at_pad(Rv) - a0) * 1000, 3),
                   "guide_finger_N": {k: round(v, 3) for k, v in f.items()}, "status": run.status(f"H3 {NS} guides, {NR} holds")}

    def pull(label, s_stop, fstop=8.0):
        V4, W4 = pl["pull_to_VW"]
        p4 = run.L(C.UA, V4, W4)
        s0 = snug()
        run.max_pull = 0.0
        stopped = run.carts(Rv, p4, C.held_R(C.unit(p4 - P0), run.A[Rv].R), label, speed=0.012,
                            stop_force=fstop, stop_fn=lambda: snug() < s_stop)
        run.wait(0.3, label + " hold")
        return {"stopped": stopped, "max_pull_N": round(getattr(run, "max_pull", 0), 2), "S_before_mm": round(s0 * 1000, 1),
                "S_after_mm": round(snug() * 1000, 1), "guide_finger_N": {k: round(v, 3) for k, v in run.finger_forces(Sx)[0].items()}}

    def H4():
        r = pull(f"H4 {NR} pulls the tail through ({NS} guides the loop)", S_GUIDE)
        r["status"] = run.status("H4 loop pulled down")
        S["H4"] = r
        if r["S_after_mm"] > S_GUIDE * 1000 + 15:
            raise T.Stop(f"H4: pull stopped early, strand mouth->passage {r['S_after_mm']} mm ({r['stopped']})")

    def H5():
        As = run.A[Sx]
        run.allow_tail = {Sx}                                  # the guide is still around the strand (not stored in checkpoints)
        # follow the strand with the (still partly closed) guide in the direction it presses until it unloads
        unl = []
        for k_ in range(40):
            f_, net = run.finger_forces(Sx)
            tot = sum(f_.values())
            unl.append(round(tot, 2))
            if tot < 0.6:
                break
            dirn = C.unit(net - C.unit(As.R[:, 0]) * float(net @ C.unit(As.R[:, 0])))   # net = force of the string on the fingers: move with it, not along the string
            run.carts(Sx, run.K_pad(Sx)[0] + dirn * 0.001, As.R, f"H5 {NS} follows the strand to unload the guide", speed=0.004, step_mm=0.5)
            run.wait(0.05, "H5 settle")
        S["H5_guide_unload_N"] = unl
        run.fingers(Sx, C.OPEN, f"H5 {NS} opens fully", ramp=0.5, wait=0.2)
        z1 = As.R[:, 2]
        zp = C.unit(z1 - sdir * (z1 @ sdir))
        run.carts(Sx, run.K_pad(Sx)[0] - zp * 0.025, As.R, f"H5 {NS} backs off the string (fast)", speed=0.025, step_mm=3.0)
        run.allow_tail = set()
        run.carts(Sx, run.K_pad(Sx)[0] - sdir * 0.05 - zp * 0.01, As.R, f"H5 {NS} retreats upward", speed=0.015)
        run.wait(0.3, "H5 watch")
        S["H5"] = {"status": run.status(f"H5 {NS} clear")}

    def H5c():
        """the guide closes to a grip; the loop hand walks the strand down/out toward its final path along the frame wall
        in 4 mm steps while the receiver takes up the slack force-limited (3 N); then a near-undeflected release."""
        As = run.A[Sx]
        run.allow_tail = {Sx}
        As.closing = True
        try:
            run.fingers(Sx, C.GRASP_CMD, f"H5 {NS} closes the guide into a grip", ramp=0.5, wait=0.2)
        finally:
            As.closing = False
        f_, _ = run.finger_forces(Sx)
        if min(f_.values()) < C.MIN_GRIP_N:
            raise T.Stop(f"H5: {NS} did not grip the loop ({f_})")
        As.holding = True
        As.grip_arc = run.arc_at_pad(Sx)
        run.allow_tail = set()
        target = run.L(C.UA - 6.0, 20.0, 5.0)
        start = run.K_pad(Sx)[0]
        n = max(1, int(np.ceil(np.linalg.norm(target - start) / 0.004)))
        V4, W4 = pl["pull_to_VW"]
        p4 = run.L(C.UA, V4, W4)
        steps = []
        for i in range(1, n + 1):
            run.carts(Sx, start + (target - start) * i / n, As.R, f"H5 {NS} walks the strand down ({i}/{n})", speed=0.008)
            p1 = run.K_pad(Rv)[0]
            dd = C.unit(p4 - p1) * 0.010
            run.max_pull = 0.0
            st = run.carts(Rv, p1 + dd, C.held_R(C.unit(p1 + dd - P0), run.A[Rv].R), f"H5 {NR} takes up ({i}/{n})", speed=0.008,
                           stop_force=3.0)
            steps.append({"i": i, "S_mm": round(snug() * 1000, 1), "pull_N": round(run.max_pull, 2)})
        run.wait(0.3, "H5 hold")
        a0 = run.arc_at_pad(Rv)
        run.release(Sx, f"H5 {NS} releases the loop ({NR} holds)")
        run.wait(0.4, "H5 watch")
        z1 = As.R[:, 2]
        zp = C.unit(z1 - C.unit(As.R[:, 0]) * float(z1 @ C.unit(As.R[:, 0])))
        run.allow_tail = {Sx}
        run.carts(Sx, run.K_pad(Sx)[0] - zp * 0.025, As.R, f"H5 {NS} backs off (fast)", speed=0.025, step_mm=3.0)
        run.allow_tail = set()
        run.carts(Sx, run.K_pad(Sx)[0] - sdir * 0.05, As.R, f"H5 {NS} retreats upward", speed=0.015)
        run.wait(0.3, "H5 watch")
        S["H5"] = {"walk_steps": steps, "S_mm": round(snug() * 1000, 1), "receiver_slip_at_release_mm": round(abs(run.arc_at_pad(Rv) - a0) * 1000, 3),
                   "status": run.status(f"H5 {NS} clear")}

    def H6():
        r = pull(f"H6 {NR} pulls the tail snug", S_SNUG)
        r["status"] = run.status("H6 pulled through")
        r["clearance"] = P.clearance({Sx: (run.A[Sx].q_cmd, C.OPEN), Rv: (run.A[Rv].q_cmd, C.CLOSED_PLAN)})
        S["H6"] = r

    def backoff_retreat(k, label):
        A = run.A[k]
        z1 = A.R[:, 2]
        sd_ = C.unit(A.R[:, 0])                               # the string runs along hand x
        zp = C.unit(z1 - sd_ * (z1 @ sd_))
        run.allow_tail = {k}
        run.carts(k, run.K_pad(k)[0] - zp * 0.012, A.R, f"{label}: back off the string", speed=0.008)
        run.allow_tail = set()
        run.carts(k, run.K_pad(k)[0] - sdir * 0.04 - zp * 0.01, A.R, f"{label}: retreat upward", speed=0.015)

    def live_grasp(k, g, sd, label, z_pref=None):
        run.sync_planner()
        zs = None
        if z_pref is not None:
            zs = [C.unit(z_pref)] + [C.unit(z_pref + e * 0.35) for e in (F.u, -F.u, F.v, -F.v, F.w, -F.w)]
        cands, why = P.poses(k, g, sd, C.OPEN, zs=zs, step=15, nmax=8, extra_seeds=[run.A[k].q_cmd])
        if not cands and zs is not None:
            cands, why2 = P.poses(k, g, sd, C.OPEN, step=15, nmax=8, extra_seeds=[run.A[k].q_cmd])
            why.update(why2)
        tries = []
        for z, R, q in cands:
            qa, _, h = P.move(k, q, g, g - z * 0.05, R, R, C.OPEN)
            if h:
                tries.append("approach: " + h)
                continue
            h = P.path(k, run.A[k].q_cmd, qa, C.OPEN)
            if h:
                tries.append("transfer: " + h)
                continue
            run.joint_move(k, qa, f"{label}: transfer")
            run.A[k].R = R
            run.carts(k, g, R, f"{label}: approach", speed=0.015)
            return z, R, tries
        raise T.Stop(f"{label}: no live grasp ({why}; {tries})")

    def F3():
        tip0 = run.tail()[-1].copy()
        a0 = run.arc_at_pad(Rv)
        # swing the held lead OUTWARD about the anchor top first (both hold): the released loop then springs away from
        # the frame instead of over its top edge
        top = run.L(C.UA, 1.25, 0.0)
        As = run.A[Sx]
        r0 = run.K_pad(Sx)[0] - top
        rv, rw = float(r0 @ F.v), float(r0 @ F.w)
        rad, th0 = float(np.hypot(rv, rw)), float(np.arctan2(rw, rv))
        sw = 0
        for k_ in range(1, int(SWING_DEG // 5) + 1):
            th = th0 + np.radians(5 * k_)
            p = top + F.v * rad * np.cos(th) + F.w * rad * np.sin(th) + F.u * float(r0 @ F.u)
            run.carts(Sx, p, C.held_R(C.unit(top - p), As.R), f"F3 {NS} swings the held lead outward ({5 * k_} deg)", speed=0.006,
                      step_mm=1.0)
            sw = 5 * k_
        run.wait(0.2, "F3 hold the swing")
        run.release(Sx, f"F3 {NS} releases the pushed lead ({NR} holds)")
        run.wait(0.6, f"F3 the released loop settles ({NR} holds)")
        backoff_retreat(Sx, f"F3 {NS}")
        s_m = run.arc_at_point(F.hole["entry"])
        g, sd = run.point_at_arc(s_m + S_GRIP)
        z, R, tries = live_grasp(Sx, g, sd, f"F3 {NS} regrasps the grommet-side leg {S_GRIP * 1000:.0f} mm from the mouth",
                                 z_pref=run.A[Sx].R[:, 2])
        for k_ in range(3):
            g2, sd2 = run.point_at_arc(s_m + S_GRIP)
            off = g2 - run.pad(Sx)
            if np.linalg.norm(off) < 0.0008:
                break
            run.carts(Sx, g2, C.rot(sd2, R[:, 2]), f"F3 {NS} follows the string point", speed=0.01)
        f = run.grasp(Sx, f"F3 {NS} closes on the grommet-side leg")
        S["F3"] = {"tip_moved_during_release_mm": round(float(np.linalg.norm(run.tail()[-1] - tip0)) * 1000, 2),
                   "receiver_slip_mm": round(abs(run.arc_at_pad(Rv) - a0) * 1000, 3), "finger_N": f, "tries": tries,
                   "grip_point_local": run.loc(run.pad(Sx)), "status": run.status(f"F3 {NS} controls the loop, {NR} holds the end")}

    def F4():
        """the loop-control hand lifts its grip outward (loop off the frame's top edge), then feeds it down along an
        outside path in 8 mm steps; after each step the receiver pulls until the string pulls 2.5 N on its hand
        (force-limited take-up: the strand between the two grips stays controlled)."""
        As = run.A[Sx]
        s0 = snug()
        lift = run.L(C.UA - 8.0, 75.0, 30.0)
        run.carts(Sx, lift, As.R, f"F4 {NS} lifts the loop off the frame edge", speed=0.010)
        target = run.L(C.UA - 2.0, 28.0, 8.0)
        V4, W4 = pl["pull_to_VW"]
        p4 = run.L(C.UA, V4, W4)
        steps = []
        start = run.K_pad(Sx)[0]
        n = max(1, int(np.ceil(np.linalg.norm(target - start) / 0.008)))
        for i in range(1, n + 1):
            run.carts(Sx, start + (target - start) * i / n, As.R, f"F4 {NS} feeds the loop down ({i}/{n})", speed=0.010)
            p1 = run.K_pad(Rv)[0]
            dd = C.unit(p4 - p1) * 0.015
            run.max_pull = 0.0
            st = run.carts(Rv, p1 + dd, C.held_R(C.unit(p1 + dd - P0), run.A[Rv].R), f"F4 {NR} takes up ({i}/{n})", speed=0.010,
                           stop_force=2.5)
            steps.append({"i": i, "S_mm": round(snug() * 1000, 1), "take_up_stop": st, "pull_N": round(run.max_pull, 2)})
        run.wait(0.3, "F4 hold")
        S["F4"] = {"S_before_mm": round(s0 * 1000, 1), "S_after_mm": round(snug() * 1000, 1), "steps": steps,
                   "status": run.status("F4 loop fed down"),
                   "clearance": P.clearance({Sx: (run.A[Sx].q_cmd, C.CLOSED_PLAN), Rv: (run.A[Rv].q_cmd, C.CLOSED_PLAN)})}

    def F5():
        run.release(Sx, f"F5 {NS} releases the short loop ({NR} holds)")
        backoff_retreat(Sx, f"F5 {NS}")
        run.wait(0.3, "F5 watch")
        S["F5"] = {"S_mm": round(snug() * 1000, 1), "status": run.status(f"F5 {NS} clear")}

    def F6():
        r = pull(f"F6 {NR} pulls the tail snug", S_SNUG)
        r["status"] = run.status("F6 pulled through")
        r["clearance"] = P.clearance({Sx: (run.A[Sx].q_cmd, C.OPEN), Rv: (run.A[Rv].q_cmd, C.CLOSED_PLAN)})
        S["F6"] = r

    return {"H0": H0, "H1": H1, "H2": H2, "H3": H3, "H4": H4, "H5": H5, "H6": H6, "F3": F3, "F4": F4, "F5": F5, "F6": F6, "H5c": H5c}


def execute(run, fns, order, a, out, rec):
    t0 = time.time()
    i0 = order.index(a.from_ck) + 1 if a.from_ck else 0
    if a.from_ck:
        run.load(f"after_{a.from_ck}", tag=a.from_tag or a.tag)
    try:
        for nm in order[i0:order.index(a.to) + 1]:
            fns[nm]()
            run.save(f"after_{nm}")
        out["completed_to"] = a.to
    except T.Stop as e:
        out["stop"] = str(e)
        print("STOP", e, flush=True)
        try:
            out["at_stop"] = run.status("at stop")
            run.save("at_stop")
        except Exception as e2:
            print("status at stop failed", e2)
    out.update(runtime_s=round(time.time() - t0, 1), sim_time_s=round(float(run.d.time), 3), monitor=run.mon,
               plastic_dissipated_J=round(run.plast.dissipated, 5))
    C.RES.mkdir(parents=True, exist_ok=True)
    (C.RES / f"run{a.tag}.json").write_text(json.dumps(out, indent=1, default=str))
    if rec is not None and rec.states:
        C.CK.mkdir(parents=True, exist_ok=True)
        with open(C.CK / f"states{a.tag}.pkl", "wb") as f:
            pickle.dump(rec.states, f)
    print("DONE", out.get("completed_to"), out.get("stop", ""), out["runtime_s"], "s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_h1")
    ap.add_argument("--to", default="H4")
    ap.add_argument("--from_ck", default=None)
    ap.add_argument("--from_tag", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--feed", action="store_true", help="loop-feed handoff (F3-F6) instead of H3-H6")
    a = ap.parse_args()
    pl = placement()
    run = make_run(a.tag, pl)
    rec = Rec(run) if a.record else None
    out = {"placement": {k: pl[k] for k in ("base", "base_z_m", "yaw_deg", "depth_mm", "lead_mm", "behind_mm", "pusher", "receiver",
                                            "P2_push_approach_local", "P1_recv_approach_local", "pull_to_VW", "handoff_clearance_mm")},
           "tail_pieces": run.n, "stages": {}}
    execute(run, handoff_stages(run, pl, out), ORDER_FEED if a.feed else ORDER, a, out, rec)


if __name__ == "__main__":
    main()
