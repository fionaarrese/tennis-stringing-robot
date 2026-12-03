r"""kbo_run.py - BIMANUAL overhand on ONE main string (2026-12-02). Isolated experiment (new files only).
  I0  ASSISTED: open, UNTHREADED loop (80 mm) + both grippers placed open around the string (planner-checked, centred)
  K1  both Pandas close (depth-verified grasp): Panda 1 on the loop, Panda 2 on the tail ~40 mm behind the tip
  K2  hold: Panda 1 keeps the loop, Panda 2 aligns the tip with the opening (aligned at I0)
  K3  ROBOT tip passage: Panda 2 pushes the tip +U through the loop centre; its fingers stop BEFORE the loop plane
      (reference video: the tip hand never enters the loop). Verified: determinant 3 AND the tail segment crosses the
      loop plane inside the loop polygon.
  K4  HANDOFF (stiff tail springs back if Panda 2 lets go first, run _b2): Panda 1 leaves the loop and takes the tip on
      the far side while Panda 2 still holds; Panda 2 opens; Panda 1 pulls the tip through.
  K5  Panda 2 grasps the STANDING part between the mouth and the knot; Panda 1 removes slack on the free end.
  K6  both robots: Panda 2 holds the standing part against the pull, Panda 1 pulls the free end in force-limited steps.
  K7  both ease and release, 1 s watch.
"""
import argparse
import json
import time

import numpy as np

import kbo_core as B
import ksho_core as S
import ksho_grip as KG
import ksho_run as KRN

K, C, M = S.K, S.C, S.M
T = C.T
KR, R = KRN.KR, KRN.R


def place_pref(run, k, tgt_mm, z_local):
    """ASSISTED initial placement with a chosen approach (planner pose search restricted to that approach)."""
    g, td = KRN.near_local(run, tgt_mm)
    run.allow_tail = {k}
    run.sync_planner()
    z = C.unit(run.G.world(np.atleast_2d(z_local))[0] - run.G.O)
    cands, why = run.P.poses(k, g, td, C.OPEN, nmax=1, extra_seeds=[run.A[k].q_cmd], tail_ok=True, zs=[z])
    if not cands:
        raise T.Stop(f"init: no pose for Panda {k} at {tgt_mm} approach {z_local} ({dict(why)})")
    orig = run.P.poses
    run.P.poses = lambda *a, **kw: (cands, why)
    try:
        return KG.place_on(run, k, tgt_mm)
    finally:
        run.P.poses = orig


def tip_through(run):
    """geometric check: plane of the loop (pieces of the initial loop) and its polygon; does the tail segment
    (hook -> tip) cross that plane inside the polygon, with the tip beyond it? returns (bool, info)."""
    L = run.G.local(run.pts("tail")) * 1000
    i0, i1 = run.loop_idx
    loop = L[i0:i1]
    c = loop.mean(0)
    _, _, vt = np.linalg.svd(loop - c)
    n = vt[2] if vt[2][0] >= 0 else -vt[2]
    e1, e2 = vt[0], vt[1]
    poly = np.column_stack([(loop - c) @ e1, (loop - c) @ e2])
    tail = L[run.tail_idx:]
    sd = (tail - c) @ n
    hit = None
    for j in range(len(tail) - 1):
        if sd[j] < 0 <= sd[j + 1]:
            t = sd[j] / (sd[j] - sd[j + 1])
            x = tail[j] + (tail[j + 1] - tail[j]) * t
            hit = np.array([(x - c) @ e1, (x - c) @ e2])
    if hit is None:
        return False, {"plane_cross_mm": None, "tip_beyond_plane_mm": round(float(sd[-1]), 1)}
    inside = False
    for a in range(len(poly)):
        p, q = poly[a], poly[(a + 1) % len(poly)]
        if (p[1] > hit[1]) != (q[1] > hit[1]) and hit[0] < (q[0] - p[0]) * (hit[1] - p[1]) / (q[1] - p[1] + 1e-12) + p[0]:
            inside = not inside
    return bool(inside and sd[-1] > 3), {"plane_cross_mm": hit.round(1).tolist(), "inside_loop": inside,
                                         "tip_beyond_plane_mm": round(float(sd[-1]), 1), "loop_centre_local_mm": c.round(1).tolist()}


def knot_metrics(run):
    """knot core = outside pieces within 2.2 mm of a non-neighbour piece; size along the knot span, distance to the 5H mouth."""
    P = run.pts("tail")[run.out_idx:]
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    ii, jj = np.nonzero((D < 0.0022) & (np.abs(np.arange(len(P))[:, None] - np.arange(len(P))[None]) > 8))
    if not len(ii):
        return {"knot_core_pieces": 0}
    sel = np.unique(np.concatenate([ii, jj]))
    i_s, i_e = int(sel.min()), int(sel.max())
    span = run.G.local(P[i_s:i_e + 1]) * 1000
    ext = span.max(0) - span.min(0)
    core = run.G.local(P[sel]) * 1000
    return {"knot_core_pieces": int(len(sel)), "knot_centre_local_mm": core.mean(0).round(1).tolist(),
            "knot_diameter_mm": round(float(max(ext)), 1), "knot_extent_mm": ext.round(1).tolist(),
            "knot_to_mouth_mm": round(float(np.min(np.linalg.norm(span, axis=1))), 1),
            "knot_W_min_mm": round(float(span[:, 2].min()), 1), "string_in_knot_mm": round(float((i_e - i_s) * 1.5), 1)}


def dir_k(run, k, toward_tip=True):
    s = run.A[k].grip_arc
    a, b = (s - 0.020, s) if toward_tip else (s + 0.020, s)
    return C.unit(np.asarray(run.point_at_arc(b)[0]) - np.asarray(run.point_at_arc(a)[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_b1")
    ap.add_argument("--geo", default="{}")
    ap.add_argument("--p1", default="far")
    ap.add_argument("--z1", default="0,0,-1")
    ap.add_argument("--z2", default="0,-1,0")
    ap.add_argument("--gap", type=float, default=40.0)
    ap.add_argument("--stop-u", type=float, default=-14.0)
    ap.add_argument("--targets", default="2,4,6,8")
    ap.add_argument("--until", default="K7")
    ap.add_argument("--tipgrip", type=int, default=8)
    ap.add_argument("--resume", default="")
    ap.add_argument("--extra-push", type=float, default=50.0)
    a = ap.parse_args()
    C.CK = K.CK = M.CK = S.CK
    t0 = time.time()
    geo = B.install(**json.loads(a.geo))
    run, pl = S.make_run(a.tag)
    K.park_arms(run)
    g = run.G
    Rr, WC, TU, DU = geo["R"], geo["WC"], geo["TIP_U"], geo["DU"]
    q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(run.pts0, axis=0), axis=1))])
    run.out_idx = int(np.argmax(q >= run.sho["marks_m"]["outside"]))
    L0 = g.local(run.pts0) * 1000
    lo = run.out_idx + int(np.argmax(L0[run.out_idx:, 2] >= WC * 1000 - 1))
    hi = lo + 20 + int(np.argmax((L0[lo + 20:, 2] < (WC - Rr * 0.6) * 1000) & (L0[lo + 20:, 1] < Rr * 1000 * 0.5)))
    run.loop_idx = (lo, hi)
    run.tail_idx = hi + int(np.argmax(L0[hi:, 0] < -60))
    P1PTS = {"far": (DU * 250, Rr * 1000, (WC + Rr) * 1000), "top": (DU * 500, 2 * Rr * 1000, WC * 1000),
             "farhigh": (DU * 375, Rr * 1000 * 1.7, (WC + Rr * 0.7) * 1000)}
    out = {"tag": a.tag, "geometry_m": geo, "args": vars(a), "sho": run.sho, "loop_idx": run.loop_idx, "tail_idx": run.tail_idx,
           "start": "ASSISTED: open UNTHREADED loop + both grippers placed open around the string", "stages": {}, "grasp_log": []}
    S_, log = out["stages"], out["grasp_log"]
    rec, last = None, "init"
    run.metrics = lambda label: {"label": label, "t": round(float(run.d.time), 4), "knot_det": S.knot_state(run)["determinant"],
                                 "speed_mm_s": None, "arc_inner_to_mouth_mm": None}

    def snap(nm, **kw):
        S_[nm] = {"knot": S.knot_state(run), "through": tip_through(run)[1], "metrics": knot_metrics(run), "monitor": dict(run.mon), **kw}
        print(nm, {k: v for k, v in S_[nm].items() if k != "monitor"}, flush=True)

    try:
        print("loop_idx", run.loop_idx, "tail_idx", run.tail_idx, "unthreaded check", tip_through(run), flush=True)
        if a.resume:
            src = S.CK / f"{a.resume}.pkl"
            K.load(run, src)
            out["resumed_from"] = str(src)
            rec = K.Rec(run)
            last = "K4a"
            snap("R0_resumed", tip_through=tip_through(run)[0])
            # the released loop sprang +U; Panda 2 (still holding the tail) pushes the tip further through, its fingers
            # staying >= 25 mm before the loop plane
            thr, info = tip_through(run)
            lc = info.get("loop_centre_local_mm", [40.0])[0]
            p0 = run.K_pad(2)[0]
            push = min(a.extra_push, lc - 25.0 - g.local(p0)[0][0] * 1000)
            st = run.carts(2, p0 + g.u * push * 1e-3, run.A[2].R, "K4: Panda 2 pushes the tip further through the loop", speed=0.008,
                           step_mm=2.0, stop_force=4.0)
            run.wait(0.2, "K4: hold")
            snap("K4x", push_mm=round(float(push), 1), stopped=st, tip_through=tip_through(run)[0])
            if S_["K4x"]["knot"]["determinant"] != 3:
                raise T.Stop("K4x: topology lost during the extra push")
        else:
            S_["I_p2"] = place_pref(run, 2, (TU * 1000 - a.gap, Rr * 1000, WC * 1000), [float(x) for x in a.z2.split(",")])
            S_["I_p1"] = place_pref(run, 1, P1PTS[a.p1], [float(x) for x in a.z1.split(",")])
            coll = {k: run.P.collide(k, run.A[k].q_cmd, C.OPEN, tail_ok=True) for k in (1, 2)}
            S_["I_check"] = {"planner_collision": coll, "robot_string_contacts_mm": KG.contacts_robot_string(run), "pen": K.penetrations(run),
                             "knot": S.knot_state(run), "through": tip_through(run)}
            print("INIT", S_["I_p1"]["point_local_mm"], S_["I_p2"]["point_local_mm"], S_["I_check"], flush=True)
            if any(coll.values()):
                raise T.Stop(f"init: placed arms collide {coll}")
            if S_["I_check"]["knot"]["determinant"] != 1 or S_["I_check"]["through"][0]:
                raise T.Stop("init: string not in the unthreaded state")
            rec = K.Rec(run)
            K.save(run, f"bimanual{a.tag}_I0_assisted_open_loop_and_grippers")
            for k, nm in ((2, "K1: Panda 2 closes on the free end"), (1, "K1: Panda 1 closes on the loop")):
                S_[f"K1_p{k}"] = {"grip_N": KRN.centred_grasp(run, k, nm, log)}
            run.wait(0.3, "K2: Panda 1 holds the loop open, Panda 2 aligns the tip with the opening")
            snap("K2")
            K.save(run, f"bimanual{a.tag}_after_K2_both_holding"); last = "K2"
            # K3 tip passage
            p0 = run.K_pad(2)[0]
            push = a.stop_u - g.local(p0)[0][0] * 1000
            st = run.carts(2, p0 + g.u * push * 1e-3, run.A[2].R, "K3: Panda 2 passes the tip through the loop", speed=0.008, step_mm=2.0, stop_force=4.0)
            run.wait(0.3, "K3: hold (both robots holding)")
            thr, info = tip_through(run)
            snap("K3", push_mm=round(push, 1), stopped=st, tip_through=thr)
            if S_["K3"]["knot"]["determinant"] != 3 or not thr:
                K.save(run, f"bimanual{a.tag}_after_K3_NOT_through")
                raise T.Stop(f"K3: tip NOT through the loop (det {S_['K3']['knot']['determinant']}, {info})")
            K.save(run, f"bimanual{a.tag}_after_K3_tip_through"); last = "K3"
            if a.until == "K3":
                raise T.Stop("stop requested after K3")
            # K4 handoff (the stiff tail springs back ~60 mm if Panda 2 lets go first - run _b2): Panda 2 KEEPS the tail,
            # Panda 1 leaves the loop and takes the protruding tip on its own (+U) side, then Panda 2 opens.
            run.release(1, "K4: Panda 1 opens (leaves the loop; Panda 2 keeps the tip through it)")
            S_["K4_p1ret"] = R.planned_retreat(run, 1, "K4: Panda 1 retreat")
            snap("K4a", tip_through=tip_through(run)[0])
        P_ = run.pts("tail")
        KRN.grasp_point(run, 1, P_[-a.tipgrip], C.unit(P_[-a.tipgrip + 3] - P_[-a.tipgrip - 3]), "K4b", S_, log)
        run.release(2, "K4: Panda 2 opens (handoff of the tip to Panda 1 done)")
        S_["K4_p2ret"] = R.planned_retreat(run, 2, "K4: Panda 2 retreat")
        snap("K4c", tip_through=tip_through(run)[0])
        K.save(run, f"bimanual{a.tag}_after_K4_handoff"); last = "K4h"
        rows = []
        for i in range(10):
            d_ = C.unit(dir_k(run, 1) + 0.25 * g.w)
            st = run.carts(1, run.K_pad(1)[0] + d_ * 0.025, run.A[1].R, f"K4: Panda 1 pulls the tip through the loop ({i + 1})",
                           speed=0.012, step_mm=2.0, stop_force=2.0)
            ks = S.knot_state(run)
            rows.append({"step": i + 1, "stopped": st, "pull_N": round(float(np.linalg.norm(run.finger_forces(1)[1])), 2), "det": ks["determinant"]})
            print("K4", rows[-1], flush=True)
            if st:
                break
        S_["K4_pull"] = rows
        snap("K4d")
        K.save(run, f"bimanual{a.tag}_after_K4_pulled_through"); last = "K4"
        if a.until == "K4":
            raise T.Stop("stop requested after K4")
        # K5 Panda 1 takes the standing part between the mouth and the knot
        km = knot_metrics(run)
        wk = km.get("knot_W_min_mm", 30.0)
        Pn = run.pts("tail")
        Lp = g.local(Pn) * 1000
        cand = [i for i in range(run.out_idx, run.loop_idx[0]) if 6 <= Lp[i, 2] <= max(8.0, wk - 8)]
        i1 = cand[len(cand) // 2] if cand else run.out_idx + 8
        S_["K5_target"] = {"standing_W_mm": round(float(Lp[i1, 2]), 1), "knot_W_min_mm": wk}
        KRN.grasp_point(run, 2, Pn[i1], C.unit(Pn[i1 + 2] - Pn[i1 - 2]), "K5a", S_, log)
        rows = []
        for i in range(6):
            d_ = dir_k(run, 1)
            st = run.carts(1, run.K_pad(1)[0] + d_ * 0.015, run.A[1].R, f"K5: Panda 1 removes slack, Panda 2 holds the standing part ({i + 1})",
                           speed=0.008, step_mm=1.0, stop_force=1.5)
            rows.append({"step": i + 1, "stopped": st, **knot_metrics(run)})
            print("K5", rows[-1], flush=True)
            if st:
                break
        S_["K5_slack"] = rows
        snap("K5")
        K.save(run, f"bimanual{a.tag}_after_K5_knot_at_frame"); last = "K5"
        # K6 cooperative tightening
        rows = []
        for F_ in [float(x) for x in a.targets.split(",")]:
            d2 = dir_k(run, 2, toward_tip=False)
            d1 = dir_k(run, 1)
            run.carts2({1: (run.K_pad(1)[0] + d1 * 0.0015, run.A[1].R), 2: (run.K_pad(2)[0] + d2 * 0.0015, run.A[2].R)},
                       f"K6: both Pandas pull apart ({F_:.0f} N step)", speed=0.002, step_mm=0.5)
            st = run.carts(1, run.K_pad(1)[0] + d1 * 0.015, run.A[1].R, f"K6: Panda 1 pulls the free end against Panda 2 (limit {F_:.0f} N)", speed=0.004,
                           step_mm=1.0, stop_force=F_)
            run.wait(0.3, f"K6: both hold {F_:.0f} N")
            f2 = float(np.linalg.norm(run.finger_forces(2)[1]))
            f1 = float(np.linalg.norm(run.finger_forces(1)[1]))
            ks = S.knot_state(run)
            rows.append({"target_N": F_, "stopped": st, "tail_pull_N_P1": round(f1, 2), "standing_hold_N_P2": round(f2, 2), "det": ks["determinant"],
                         "slip_mm": run.mon["max_slip_mm"], **knot_metrics(run)})
            print("K6", rows[-1], flush=True)
            K.save(run, f"bimanual{a.tag}_K6_{int(F_)}N")
            last = f"K6_{int(F_)}N"
            S_["K6"] = rows
        snap("K6")
        K.save(run, f"bimanual{a.tag}_after_K6_tight"); last = "K6"
        KR.ease_release(run, 1, "K7_p1", S_)
        run.release(2, "K7: Panda 2 opens")
        S_["K7_p2ret"] = R.planned_retreat(run, 2, "K7: Panda 2 retreat")
        run.wait(1.0, "K7 watch: knot alone (no robot contact)")
        snap("K7")
        K.save(run, f"bimanual{a.tag}_final_released"); last = "K7"
        out["result"] = "released, overhand " + ("kept" if S_["K7"]["knot"]["determinant"] == 3 else "LOST")
    except T.Stop as e:
        out["stop"] = str(e)
        print("STOP", e, flush=True)
        try:
            K.save(run, f"bimanual{a.tag}_at_stop_after_{last}")
        except Exception as e2:
            print("save failed", e2)
    finally:
        out.update(last=last, monitor=run.mon, sim_t=float(run.d.time), wall_s=round(time.time() - t0, 1))
        (S.RES / f"run_bimanual{a.tag}.json").write_text(json.dumps(out, indent=1, default=str))
        if rec is not None and rec.rows:
            rec.dump(f"bimanual{a.tag}")
        print("DONE", last, out.get("result"), out.get("stop", ""), out["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
