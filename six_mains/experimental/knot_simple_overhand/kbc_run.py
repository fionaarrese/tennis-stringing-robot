r"""kbc_run.py - COMPLETE the bimanual overhand on ONE main string (2026-12-02). Isolated experiment (new files only),
built on kbo_run (b1-b4). Diagnosis (kbc_probe on bimanual_b4_after_K3_tip_through):
  * with Panda 1 still on the loop after the push, a grasp on the protruding tail 48-86 mm along the frame is
    planner-feasible for both Pandas; after Panda 1 lets go the loop springs ~36 mm along the tail and covers that zone;
  * if Panda 2 lets go while Panda 1 holds the loop, the tail springs straight back out (det 3 -> 1 within 0.4 s).
Strategy A + live receiving grasp: longer free tail (hook further back) and Panda 2 grips further behind the tip, so the
push leaves a long protrusion; Panda 2 KEEPS the tail through the whole exchange; Panda 1 lets go of the loop, the loop
springs along the tail, Panda 1 takes the tail beyond the sprung loop at a point chosen from the LIVE string (clear of
loop and Panda 2), depth-verified grasp; only then Panda 2 opens.
  I0  ASSISTED open UNTHREADED loop (80 mm) + both open grippers placed
  K1-K3 as kbo_run (Panda 1 holds the loop, Panda 2 pushes the tip through; det 1->3 + geometric crossing)
  K4  handoff (above)                       K5  Panda 1 pulls the free end through (strokes, force-limited)
  K6  Panda 2 takes the standing part near the hole; Panda 1 brings the free end down along the frame and removes slack
  K7  cooperative tightening: both pull apart, force-limited steps     K8  ease, release both, watch 2 s
"""
import argparse
import json
import time

import numpy as np

import kbo_core as B
import kbo_run as KB
import ksho_core as S
import ksho_run as KRN
import kbc_probe as KP

K, C = S.K, S.C
T = C.T
KR, R = KRN.KR, KRN.R


def pad_mm(run, k):
    return run.G.local(run.K_pad(k)[0])[0] * 1000


def clear_stretch(run, min_loop=25.0, min_p2=60.0, min_tip=14):
    """free-tail pieces (after the hook bend) >= min_loop mm from every other outside piece (loop, crossing, lower strand,
    hook), >= min_p2 mm from Panda 2's pad, >= min_tip pieces from the end. returns (indices, accessible length mm)."""
    P = run.pts("tail")
    other = P[run.out_idx:run.free_idx - 4]
    p2 = run.K_pad(2)[0]
    ok = [i for i in range(run.free_idx, len(P) - min_tip)
          if np.linalg.norm(P[i] - p2) * 1000 >= min_p2 and np.min(np.linalg.norm(other - P[i], axis=1)) * 1000 >= min_loop]
    acc = float(np.sum(np.linalg.norm(np.diff(P[ok[0]:ok[-1] + 1], axis=0), axis=1)) * 1000) if len(ok) > 1 else 0.0
    return ok, acc


def choose_tip_target(run, **kw):
    """candidates in the clear stretch, nearest the loop side first (stiffer, closer to Panda 2) but >= 6 pieces inside it."""
    ok, acc = clear_stretch(run, **kw)
    if len(ok) < 10:
        return []
    return [ok[j] for j in (6, 12, 18) if j < len(ok)]


def align_x(R_, td):
    """smallest rotation taking the pad x axis (grasp direction) onto the live string direction td."""
    v = R_[:, 0]
    t = td if v @ td >= 0 else -td
    ax = np.cross(v, t)
    sn, cs = np.linalg.norm(ax), float(v @ t)
    if sn < 1e-9:
        return R_
    ax = ax / sn
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    ang = np.arctan2(sn, cs)
    return (np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx) @ R_


def grasp_live(run, k, i, name, S_, log):
    """planner-checked grasp at string piece i that follows the LIVE string: the pad position tracks the piece and the
    pad x axis is re-aligned with the live string direction before the depth-verified centring and closing."""
    P_ = run.pts("tail")
    td = C.unit(P_[i + 3] - P_[i - 3])
    plan, rej = KR.plan_grasp(run, k, P_[i], td)
    if plan is None:
        run.allow_tail = set()
        return False, rej
    qpre, R_, z = plan
    run.joint_move(k, qpre, f"{name}: Panda {k} moves to the pre-grasp pose", vmax=0.6)
    run.A[k].R = R_
    for back in (0.020, 0.008, 0.0):
        P_ = run.pts("tail")
        Rl = align_x(R_, C.unit(P_[i + 3] - P_[i - 3]))
        run.carts(k, P_[i] - z * back, Rl, f"{name}: Panda {k} approaches the string (fingers open, following the live string)", speed=0.020, step_mm=2.0)
    run.wait(0.1, f"{name}: settle around the string")
    P_ = run.pts("tail")
    Rl = align_x(run.A[k].R, C.unit(P_[i + 3] - P_[i - 3]))
    run.carts(k, run.K_pad(k)[0], Rl, f"{name}: Panda {k} aligns the fingers with the live string", speed=0.010, step_mm=1.0)
    WG = KRN.WG
    orig = WG.centred
    rng = getattr(run, "centre_range", None) or ((run.free_idx, None) if (k == 1 and getattr(run, "free_only", False)) else None)
    if rng:
        def cen(run_, kk):                                   # measure ONLY the target strand's material range (other strands lie nearby)
            Rh = run_.d.site_xmat[run_.A[kk].pad_site].reshape(3, 3)
            rel = (run_.tail()[rng[0]:rng[1]] - run_.pad(kk)) @ Rh * 1000
            near = rel[np.abs(rel[:, 0]) < 8]
            if len(near) == 0:
                return None, Rh
            return near[int(np.argmin(near[:, 1] ** 2 + near[:, 2] ** 2))], Rh
        WG.centred = cen
    try:
        grip = KRN.centred_grasp(run, k, f"{name}: Panda {k} grasps", log)
    finally:
        WG.centred = orig
    S_[name] = {"grip_N": grip, "point_local_mm": (run.G.local(run.pts("tail")[i])[0] * 1000).round(1).tolist(), "planner_rejections": rej,
                "knot": S.knot_state(run), "monitor": dict(run.mon)}
    print(name, S_[name]["grip_N"], S_[name]["point_local_mm"], flush=True)
    return True, rej


def beyond_loop_mm(run, i):
    """signed distance (mm) of piece i from the plane of the loop, + = the far (tip) side."""
    L = run.G.local(run.pts("tail")) * 1000
    lp = L[run.loop_idx[0]:run.loop_idx[1]]
    c = lp.mean(0)
    n = np.linalg.svd(lp - c)[2][2]
    n = n if n[0] >= 0 else -n
    return float((L[i] - c) @ n)


def near_exit_targets(run, min_loop=20.0):
    """Strategy A: free-tail pieces just past the loop exit (stiffest part beyond the loop), on the far side of the
    loop plane, clear of the loop / crossing / lower strand and of Panda 2."""
    P = run.pts("tail")
    other = P[run.out_idx:run.free_idx - 4]
    p2 = run.K_pad(2)[0]
    ok = [i for i in range(run.free_idx, len(P) - 14)
          if beyond_loop_mm(run, i) > 8 and np.linalg.norm(P[i] - p2) * 1000 >= 45
          and np.min(np.linalg.norm(other - P[i], axis=1)) * 1000 >= min_loop]
    return ok[0:12:4]


def grasp_settled(run, k, i, name, S_, log, tmax=3.0, vmax=6.0):
    """Strategy B: fingers already open around piece i. Watch the live string (velocity of piece i over 50 ms windows);
    re-centre only when it is slow; close only when it is centred AND slow. No damping change, no freezing."""
    WG = KRN.WG
    run.allow_tail = {k}
    hist, t_end = [], run.d.time + tmax
    while run.d.time < t_end:
        p0 = run.pts("tail")[i].copy()
        run.wait(0.05, f"{name}: Panda {k} waits for the string to slow down (fingers open)")
        v = float(np.linalg.norm(run.pts("tail")[i] - p0) / 0.05 * 1000)
        r, Rh = WG.centred(run, k)
        if r is None:
            hist.append({"t": round(float(run.d.time), 2), "v_mm_s": round(v, 1), "r": None})
            continue
        ey, ez = float(r[1]), float(r[2] - WG.ZT)
        hist.append({"t": round(float(run.d.time), 2), "v_mm_s": round(v, 1), "ey": round(ey, 2), "ez": round(ez, 2)})
        if v < vmax and abs(ey) < 0.8 and abs(ez) < 1.2:
            try:
                f = run.grasp(k, f"{name}: Panda {k} closes (string centred and slow)")
                log.append({"settled_grasp": hist[-40:], "finger_N": f})
                run.allow_tail = set()
                return f
            except T.Stop as e:
                hist.append({"miss": str(e)[:80]})
                run.release(k, f"{name}: reopen after a miss")
                continue
        if v < 2 * vmax and max(abs(ey), abs(ez)) < 10:
            run.carts(k, run.K_pad(k)[0] + Rh @ np.array([0.0, ey, ez]) * 1e-3, run.A[k].R, f"{name}: Panda {k} re-centres on the slow string",
                      speed=0.004, step_mm=0.5)
    log.append({"settled_grasp_failed": hist[-60:]})
    run.allow_tail = set()
    return None


def receiving_plan(run):
    g = run.G
    pre = []
    for i in choose_tip_target(run):
        P_ = run.pts("tail")
        plan, rej = KR.plan_grasp(run, 1, P_[i], C.unit(P_[i + 3] - P_[i - 3]))
        pre.append({"idx": i, "local_mm": (g.local(P_[i])[0] * 1000).round(1).tolist(), "feasible": plan is not None})
    run.allow_tail = set()
    return pre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_c1")
    ap.add_argument("--geo", default='{"HOOK_U": -0.265}')
    ap.add_argument("--z1", default="0,0,-1")
    ap.add_argument("--z2", default="0,-1,0")
    ap.add_argument("--gap", type=float, default=210.0)
    ap.add_argument("--stop-u", type=float, default=-10.0)
    ap.add_argument("--targets", default="2,4,6,8,10")
    ap.add_argument("--resume", default="")
    ap.add_argument("--from-stage", default="K4")
    ap.add_argument("--until", default="K8")
    a = ap.parse_args()
    C.CK = K.CK = S.M.CK = S.CK
    t0 = time.time()
    geo = B.install(**json.loads(a.geo))
    run, _ = S.make_run(a.tag)
    K.park_arms(run)
    g = run.G
    KP.setup(run, geo)
    L0 = g.local(run.pts0) * 1000
    run.free_idx = run.tail_idx + int(np.argmin(L0[run.tail_idx:, 0])) + 12     # past the hook bend
    Rr, WC, TU, DU = geo["R"], geo["WC"], geo["TIP_U"], geo["DU"]
    out = {"tag": a.tag, "geometry_m": geo, "args": vars(a), "loop_idx": run.loop_idx, "tail_idx": run.tail_idx,
           "start": "ASSISTED: open UNTHREADED loop + both grippers placed open around the string", "stages": {}, "grasp_log": []}
    S_, log = out["stages"], out["grasp_log"]
    rec, last = None, "init"
    run.metrics = lambda label: {"label": label, "t": round(float(run.d.time), 4), "knot_det": S.knot_state(run)["determinant"],
                                 "speed_mm_s": None, "arc_inner_to_mouth_mm": None}

    def snap(nm, **kw):
        S_[nm] = {"knot": S.knot_state(run), "through": KB.tip_through(run)[1], "metrics": KB.knot_metrics(run),
                  "tip_local_mm": (g.local(run.pts("tail")[-1])[0] * 1000).round(1).tolist(),
                  "pad1_local_mm": pad_mm(run, 1).round(1).tolist(), "pad2_local_mm": pad_mm(run, 2).round(1).tolist(),
                  "monitor": dict(run.mon), **kw}
        print(nm, {k: v for k, v in S_[nm].items() if k != "monitor"}, flush=True)

    def need_det3(nm):
        if S_[nm]["knot"]["determinant"] != 3:
            raise T.Stop(f"{nm}: overhand topology lost (det {S_[nm]['knot']['determinant']})")

    stages = ["K4", "K5", "K6", "K7", "K8"]
    start = a.from_stage if a.resume else "I0"
    try:
        print("loop_idx", run.loop_idx, "tail_idx", run.tail_idx, "unthreaded check", KB.tip_through(run), flush=True)
        if a.resume:
            K.load(run, S.CK / f"{a.resume}.pkl")
            out["resumed_from"] = a.resume
            rec = K.Rec(run)
            snap("R0_resumed")
            last = "resumed"
        else:
            L0 = g.local(run.pts("tail")) * 1000
            S_["I_tail"] = {"tip_local_mm": L0[-1].round(1).tolist(), "tail_mid_local_mm": L0[(run.tail_idx + len(L0)) // 2].round(1).tolist(),
                            "free_tail_straight_mm": round(float(L0[-1, 0] - (geo["HOOK_U"] * 1000 + 22)), 1)}
            S_["I_p2"] = KB.place_pref(run, 2, (TU * 1000 - a.gap, Rr * 1000, WC * 1000), [float(x) for x in a.z2.split(",")])
            S_["I_p1"] = KB.place_pref(run, 1, (DU * 250, Rr * 1000, (WC + Rr) * 1000), [float(x) for x in a.z1.split(",")])
            coll = {k: run.P.collide(k, run.A[k].q_cmd, C.OPEN, tail_ok=True) for k in (1, 2)}
            S_["I_check"] = {"planner_collision": coll, "pen": K.penetrations(run), "knot": S.knot_state(run), "through": KB.tip_through(run)}
            print("INIT", S_["I_tail"], S_["I_p1"]["point_local_mm"], S_["I_p2"]["point_local_mm"], S_["I_check"], flush=True)
            if any(coll.values()):
                raise T.Stop(f"init: placed arms collide {coll}")
            if S_["I_check"]["knot"]["determinant"] != 1 or S_["I_check"]["through"][0]:
                raise T.Stop("init: string not in the unthreaded state")
            rec = K.Rec(run)
            K.save(run, f"kbc{a.tag}_I0_assisted_open_loop_unthreaded")
            for k, nm in ((2, "K1: Panda 2 closes on the free end"), (1, "K1: Panda 1 closes on the loop")):
                S_[f"K1_p{k}"] = {"grip_N": KRN.centred_grasp(run, k, nm, log)}
            run.wait(0.3, "K2: Panda 1 holds the loop open, Panda 2 aligns the tip with the opening")
            snap("K2")
            last = "K2"
            p0 = run.K_pad(2)[0]
            push = a.stop_u - g.local(p0)[0][0] * 1000
            st = run.carts(2, p0 + g.u * push * 1e-3, run.A[2].R, "K3: Panda 2 passes the tip through the loop", speed=0.010, step_mm=2.0, stop_force=4.0)
            run.wait(0.3, "K3: hold (both robots holding)")
            thr, info = KB.tip_through(run)
            snap("K3", push_mm=round(push, 1), stopped=st, tip_through=thr)
            if S_["K3"]["knot"]["determinant"] != 3 or not thr:
                raise T.Stop(f"K3: tip NOT through the loop (det {S_['K3']['knot']['determinant']}, {info})")
            K.save(run, f"kbc{a.tag}_K3_tip_through_both_holding")
            rec.dump(f"kbc{a.tag}")
            last = "K3"
        if start in ("I0", "K4"):
            # receiving grasp planned BEFORE any release (live string, Panda 1 still on the loop)
            pre = receiving_plan(run)
            S_["K3_receiving_plan"] = pre
            print("receiving-grasp plan (before release)", pre, flush=True)
            if not any(p["feasible"] for p in pre):
                raise T.Stop("K3: no planner-feasible receiving grasp for Panda 1 on the protruding free tail")
            # K4 handoff: Panda 2 keeps the tail; Panda 1 opens on the loop, lets it settle, takes the tail beyond it
            run.release(1, "K4: Panda 1 opens on the loop (Panda 2 keeps the tail through it)")
            run.wait(0.6, "K4: the released loop settles on the tail")
            thr, _ = KB.tip_through(run)
            snap("K4a", tip_through=thr)
            need_det3("K4a")
            ok_, acc = clear_stretch(run)
            cands = choose_tip_target(run)
            S_["K4_accessible"] = {"accessible_free_tail_mm": round(acc, 1), "clear_U_range_mm": [round(float(g.local(run.pts("tail")[ok_[0]])[0][0] * 1000), 1),
                                   round(float(g.local(run.pts("tail")[ok_[-1]])[0][0] * 1000), 1)] if ok_ else None,
                                   "candidates_local_mm": [(g.local(run.pts("tail")[i])[0] * 1000).round(1).tolist() for i in cands]}
            print("K4 accessible", S_["K4_accessible"], flush=True)
            if acc < 40.0:
                raise T.Stop(f"K4: only {acc:.0f} mm of free tail accessible beyond the released loop")
            run.free_only = True
            done = None
            for i in cands:
                try:
                    ok, rej = grasp_live(run, 1, i, "K4b", S_, log)
                except T.Stop as e:
                    if "missed" not in str(e) and not str(e).startswith("planner"):
                        raise
                    log.append({"K4_failed": i, "why": str(e)[:100]})
                    print("K4 grasp failed at", i, str(e)[:100], flush=True)
                    continue
                if not ok:
                    log.append({"K4_plan_rejected": i, "why": rej})
                    continue
                done = i
                break
            run.free_only = False
            if done is not None:
                ga = run.A[1].grip_arc
                Pq = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(run.pts("tail"), axis=0), axis=1))])
                gi = int(np.argmin(np.abs(Pq - ga)))
                S_["K4b"]["grip_piece"] = {"idx": gi, "free_tail_from_idx": run.free_idx, "on_free_tail": bool(gi >= run.free_idx),
                                           "beyond_loop_plane_mm": round(beyond_loop_mm(run, gi), 1)}
                print("K4b grip check", S_["K4b"]["grip_piece"], flush=True)
                if gi < run.free_idx:
                    raise T.Stop("K4: Panda 1 is not holding the free tail")
            if done is None:
                raise T.Stop(f"K4: no feasible Panda 1 grasp on the threaded tail ({log[-3:]})")
            snap("K4b", tip_through=KB.tip_through(run)[0])
            need_det3("K4b")
            run.release(2, "K4: Panda 2 opens (Panda 1 now holds the threaded tail)")
            S_["K4_p2ret"] = R.planned_retreat(run, 2, "K4: Panda 2 retreat")
            run.wait(0.3, "K4: handoff done")
            snap("K4c", tip_through=KB.tip_through(run)[0])
            need_det3("K4c")
            K.save(run, f"kbc{a.tag}_K4_handoff_done")
            rec.dump(f"kbc{a.tag}")
            last = "K4"
        if a.until == "K4":
            raise T.Stop("stop requested after K4")
        if stages.index(start) <= 1 if start in stages else True:
            # K5 pull-through: Panda 1 strokes along the free end, slightly away from the frame
            rows = []
            for i in range(16):
                d_ = C.unit(KB.dir_k(run, 1) + 0.25 * g.w)
                try:
                    st = run.carts(1, run.K_pad(1)[0] + d_ * 0.025, run.A[1].R, f"K5: Panda 1 pulls the free end through the loop ({i + 1})",
                                   speed=0.015, step_mm=2.0, stop_force=3.0)
                except T.Stop as e:
                    if not str(e).startswith("planner"):
                        raise
                    st = {"why": str(e)[:90]}
                ks = S.knot_state(run)
                rows.append({"step": i + 1, "stopped": st, "pull_N": round(float(np.linalg.norm(run.finger_forces(1)[1])), 2), "det": ks["determinant"],
                             "pad1_local_mm": pad_mm(run, 1).round(1).tolist(), **KB.knot_metrics(run)})
                print("K5", rows[-1], flush=True)
                if ks["determinant"] != 3:
                    raise T.Stop("K5: topology lost during the pull-through")
                if st:
                    break
            S_["K5_pull"] = rows
            snap("K5")
            K.save(run, f"kbc{a.tag}_K5_pulled_through")
            rec.dump(f"kbc{a.tag}")
            last = "K5"
        if a.until == "K5":
            raise T.Stop("stop requested after K5")
        if start in ("I0", "K4", "K5", "K6"):
            # K6 Panda 2 takes the standing part near the hole; Panda 1 brings the free end down along the frame
            km = KB.knot_metrics(run)
            wk = km.get("knot_W_min_mm", 30.0)
            Pn = run.pts("tail")
            Lp = g.local(Pn) * 1000
            cand = [i for i in range(run.out_idx, run.loop_idx[0]) if 7 <= Lp[i, 2] <= max(9.0, min(16.0, wk - 8))]
            S_["K6_standing_candidates_W"] = [round(float(Lp[i, 2]), 1) for i in cand]
            got = False
            for i1 in (cand[::-1] if cand else [run.out_idx + 8])[:4]:
                ok, rej = grasp_live(run, 2, i1, "K6a", S_, log)
                if not ok:
                    log.append({"K6_plan_rejected_W": round(float(Lp[i1, 2]), 1), "why": rej})
                    continue
                got = True
                break
            if not got:
                raise T.Stop(f"K6: no feasible Panda 2 grasp on the standing part ({log[-2:]})")
            rows = []
            for i in range(10):
                k_ = KB.knot_metrics(run)
                kc = np.asarray(k_.get("knot_centre_local_mm", [0, 20, 30]))
                p1 = pad_mm(run, 1)
                tgt = p1.copy()
                tgt[2] = max(kc[2], 18.0)                   # free end brought down toward the knot's height above the frame
                d_ = C.unit((tgt - p1) * 0.5 + (p1 - kc) / max(np.linalg.norm(p1 - kc), 1) * 15.0)
                dirw = C.unit(g.world(np.atleast_2d(d_))[0] - g.O)
                try:
                    st = run.carts(1, run.K_pad(1)[0] + dirw * 0.015, run.A[1].R, f"K6: Panda 1 removes slack along the frame, Panda 2 holds the standing part ({i + 1})",
                                   speed=0.008, step_mm=1.0, stop_force=2.0)
                except T.Stop as e:
                    if not str(e).startswith("planner"):
                        raise
                    st = {"why": str(e)[:90]}
                rows.append({"step": i + 1, "stopped": st, "det": S.knot_state(run)["determinant"], **KB.knot_metrics(run)})
                print("K6", rows[-1], flush=True)
                if st:
                    break
            S_["K6_guide"] = rows
            snap("K6")
            need_det3("K6")
            K.save(run, f"kbc{a.tag}_K6_knot_guided_to_frame")
            rec.dump(f"kbc{a.tag}")
            last = "K6"
        # K7 cooperative tightening (both pull apart, force-limited)
        rows = []
        for F_ in [float(x) for x in a.targets.split(",")]:
            k_ = KB.knot_metrics(run)
            kc = g.world(np.atleast_2d(np.asarray(k_.get("knot_centre_local_mm", [0, 20, 30])) * 1e-3))[0]
            d1 = C.unit(run.K_pad(1)[0] - kc)
            d2 = C.unit(run.K_pad(2)[0] - kc)
            try:
                run.carts2({1: (run.K_pad(1)[0] + d1 * 0.0015, run.A[1].R), 2: (run.K_pad(2)[0] + d2 * 0.0010, run.A[2].R)},
                           f"K7: both Pandas pull apart ({F_:.0f} N step)", speed=0.002, step_mm=0.5)
                st = run.carts(1, run.K_pad(1)[0] + d1 * 0.015, run.A[1].R, f"K7: Panda 1 pulls the free end against Panda 2 (limit {F_:.0f} N)",
                               speed=0.004, step_mm=1.0, stop_force=F_)
            except T.Stop as e:
                if not str(e).startswith("planner"):
                    raise
                st = {"why": str(e)[:90]}
            run.wait(0.3, f"K7: both hold ({F_:.0f} N step)")
            ks = S.knot_state(run)
            rows.append({"target_N": F_, "stopped": st, "free_end_N_P1": round(float(np.linalg.norm(run.finger_forces(1)[1])), 2),
                         "standing_N_P2": round(float(np.linalg.norm(run.finger_forces(2)[1])), 2), "det": ks["determinant"],
                         "slip_mm": run.mon["max_slip_mm"], **KB.knot_metrics(run)})
            print("K7", rows[-1], flush=True)
            S_["K7"] = rows
            if ks["determinant"] != 3:
                raise T.Stop("K7: topology lost during tightening")
            K.save(run, f"kbc{a.tag}_K7_{int(F_)}N")
            rec.dump(f"kbc{a.tag}")
            last = f"K7_{int(F_)}N"
        snap("K7_end")
        # K8 ease, release both, watch
        KR.ease_release(run, 1, "K8_p1", S_)
        run.release(2, "K8: Panda 2 opens")
        S_["K8_p2ret"] = R.planned_retreat(run, 2, "K8: Panda 2 retreat")
        run.wait(1.0, "K8 watch: knot alone (no robot contact)")
        snap("K8_1s")
        run.wait(1.0, "K8 watch: knot alone (no robot contact)")
        snap("K8_2s")
        K.save(run, f"kbc{a.tag}_K8_released")
        last = "K8"
        out["result"] = "released, overhand " + ("kept" if S_["K8_2s"]["knot"]["determinant"] == 3 else "LOST")
    except T.Stop as e:
        out["stop"] = str(e)
        print("STOP", e, flush=True)
        try:
            K.save(run, f"kbc{a.tag}_STOPPED_after_{last}")
        except Exception as e2:
            print("save failed", e2)
    finally:
        out.update(last=last, monitor=run.mon, sim_t=float(run.d.time), wall_s=round(time.time() - t0, 1))
        (S.RES / f"run_kbc{a.tag}.json").write_text(json.dumps(out, indent=1, default=str))
        if rec is not None and rec.rows:
            rec.dump(f"kbc{a.tag}")
        print("DONE", last, out.get("result"), out.get("stop", ""), out["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
