r"""kbd_run.py - FINISH the bimanual overhand with two-handed pulling (2026-12-02). Isolated, new file. Resumes from the
validated handoff checkpoint kbc_d1r_K4_handoff_done (Panda 1 holds the threaded free tail, Panda 2 free).
  V0  start-state audit: det + closed-loop crossing check (documented d1 uncertainty)
  K5a Panda 2 grasps the STANDING part between the hole and the loose knot (live-aligned, depth-verified); both grips verified
  K5  cooperative pull-through: Panda 1 short strokes along the free end, Panda 2 holds the standing part; per stroke: knot size,
      string in knot, knot-to-hole distance, P1-P2 pad distance, forces, slip, det. Stop if the knot only translates.
      Slip management: real regrasp (open, re-centre on the live string, close) when a grip's slip passes 0.6 mm while the other
      robot holds; Panda 1 also regrasps nearer the knot when out of reach.
  K7  cooperative tightening: both pull apart (force-limited steps)       K8  ease, release both, watch 2 s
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
import kbc_run as KC
import kbd_side as SD

K, C = S.K, S.C
T = C.T
KR, R = KRN.KR, KRN.R
SLIP_REGRASP_MM = 0.6


def closed_check(run):
    L = run.G.local(run.pts("tail")) * 1000
    st = np.arange(run.out_idx, run.loop_idx[0])
    sd_ = np.arange(run.loop_idx[1], run.tail_idx)
    D = np.linalg.norm(L[st][:, None] - L[sd_][None], axis=2)
    a, b = np.unravel_index(np.argmin(D), D.shape)
    loop = L[st[a]:sd_[b] + 1]
    c = loop.mean(0)
    _, _, vt = np.linalg.svd(loop - c)
    n = vt[2] if vt[2][0] >= 0 else -vt[2]
    poly = np.column_stack([(loop - c) @ vt[0], (loop - c) @ vt[1]])
    tail = L[run.free_idx:]
    sdv = (tail - c) @ n
    res = []
    for j in range(len(tail) - 1):
        if (sdv[j] < 0) != (sdv[j + 1] < 0):
            t = sdv[j] / (sdv[j] - sdv[j + 1])
            x = tail[j] + (tail[j + 1] - tail[j]) * t
            h = np.array([(x - c) @ vt[0], (x - c) @ vt[1]])
            ins = False
            for q in range(len(poly)):
                p1, p2 = poly[q], poly[(q + 1) % len(poly)]
                if (p1[1] > h[1]) != (p2[1] > h[1]) and h[0] < (p2[0] - p1[0]) * (h[1] - p1[1]) / (p2[1] - p1[1] + 1e-12) + p1[0]:
                    ins = not ins
            res.append({"cross_local_mm": x.round(1).tolist(), "inside_closed_loop": ins})
    return {"closing_gap_mm": round(float(D[a, b]), 1), "free_tail_plane_crossings": res}


def slip_mm(run, k):
    A = run.A[k]
    return abs(run.arc_at_pad(k) - A.grip_arc) * 1000 if A.holding else 0.0


def piece_at_pad(run, k):
    q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(run.pts("tail"), axis=0), axis=1))])
    return int(np.argmin(np.abs(q - run.arc_at_pad(k))))


def regrasp(run, k, i, name, S_, log):
    """real regrasp at piece i (the other robot holds): unload 1 mm toward the knot, open, re-centre on the live string, close."""
    run.release(k, f"{name}: Panda {k} opens to regrasp (the other Panda holds)")
    ok, rej = KC.grasp_live(run, k, i, name, S_, log)
    if not ok:
        raise T.Stop(f"{name}: no feasible regrasp ({rej})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_e1")
    ap.add_argument("--resume", default="kbc_d1r_K4_handoff_done")
    ap.add_argument("--geo", default='{"HOOK_U": -0.265}')
    ap.add_argument("--strokes", type=int, default=24)
    ap.add_argument("--stroke-mm", type=float, default=20.0)
    ap.add_argument("--targets", default="2,4,6,8,10")
    ap.add_argument("--kfb", action="store_true", help="resume ck = Panda 2 on the near-side tail, Panda 1 open: re-push, then KFb")
    ap.add_argument("--repush-mm", type=float, default=60.0)
    a = ap.parse_args()
    C.CK = K.CK = S.M.CK = S.CK
    t0 = time.time()
    geo = B.install(**json.loads(a.geo))
    run, _ = S.make_run(a.tag)
    K.park_arms(run)
    g = run.G
    KP.setup(run, geo)
    L0 = g.local(run.pts0) * 1000
    run.free_idx = run.tail_idx + int(np.argmin(L0[run.tail_idx:, 0])) + 12
    out = {"tag": a.tag, "resumed_from": a.resume, "geometry_m": geo, "args": vars(a), "loop_idx": run.loop_idx, "stages": {}, "grasp_log": []}
    S_, log = out["stages"], out["grasp_log"]
    last = "K4"
    run.metrics = lambda label: {"label": label, "t": round(float(run.d.time), 4), "knot_det": S.knot_state(run)["determinant"],
                                 "speed_mm_s": None, "arc_inner_to_mouth_mm": None}
    K.load(run, S.CK / f"{a.resume}.pkl")
    rec = K.Rec(run)

    def meas(**kw):
        km = KB.knot_metrics(run)
        d12 = float(np.linalg.norm(run.K_pad(1)[0] - run.K_pad(2)[0]) * 1000) if run.A[2].holding else None
        return {"det": S.knot_state(run)["determinant"], "free_end_N_P1": round(float(np.linalg.norm(run.finger_forces(1)[1])), 2),
                "standing_N_P2": round(float(np.linalg.norm(run.finger_forces(2)[1])), 2),
                "slip_P1_mm": round(slip_mm(run, 1), 3), "slip_P2_mm": round(slip_mm(run, 2), 3), "pad_dist_mm": None if d12 is None else round(d12, 1),
                "pad1_local_mm": (g.local(run.K_pad(1)[0])[0] * 1000).round(1).tolist(), **km, **kw}

    def save(nm):
        K.save(run, f"kbd{a.tag}_{nm}")
        rec.dump(f"kbd{a.tag}")

    try:
        S_["V0"] = {"knot": S.knot_state(run), "closed_check": closed_check(run), "open_check": KB.tip_through(run)[1], **meas(),
                    "p1_holding": bool(run.A[1].holding), "p1_piece": piece_at_pad(run, 1), "free_idx": run.free_idx}
        print("V0", S_["V0"], flush=True)
        if not a.kfb and (S_["V0"]["knot"]["determinant"] != 3 or not run.A[1].holding or S_["V0"]["p1_piece"] < run.free_idx):
            raise T.Stop("V0: start state is not 'overhand + Panda 1 on the free tail'")
        # KF correct-side handoff: Panda 1 must hold the tail BEYOND the threading point (d1r grasp was on the near side)
        thr = SD.threading(run)
        S_["KF0"] = {"threading_pieces": thr, "p1_piece": piece_at_pad(run, 1)}
        print("KF0", S_["KF0"], flush=True)
        if not thr:
            raise T.Stop("KF0: no threading point found")
        if a.kfb or piece_at_pad(run, 1) < thr[-1]:
            if a.kfb:
              if a.repush_mm >= 1:
                S_["KFr_p1ret"] = R.planned_retreat(run, 1, "KFr: Panda 1 moves clear (fingers open)")
                p0 = run.K_pad(2)[0]
                d2 = C.unit(KB.dir_k(run, 2, toward_tip=True))
                st = run.carts(2, p0 + d2 * a.repush_mm * 1e-3, run.A[2].R, "KFr: Panda 2 pushes more tail through the loop (Panda 1 clear)",
                               speed=0.010, step_mm=2.0, stop_force=4.0)
                run.wait(0.3, "KFr: hold")
                S_["KFr"] = meas(stopped=st, threading=SD.threading(run), p2_piece=piece_at_pad(run, 2))
                print("KFr", S_["KFr"], flush=True)
                if S_["KFr"]["det"] != 3 or not S_["KFr"]["threading"]:
                    raise T.Stop("KFr: threading lost during the re-push")
            else:
                ip1 = piece_at_pad(run, 1)
                done2 = None
                for i2 in (ip1 - 30, ip1 - 42, ip1 - 54, ip1 - 62):        # a: Panda 2 takes the near-side tail behind Panda 1
                    try:
                        ok, rej = KC.grasp_live(run, 2, i2, "KFa", S_, log)
                    except T.Stop as e:
                        if "missed" not in str(e) and "too far" not in str(e) and "no string within" not in str(e) and not str(e).startswith("planner"):
                            raise
                        log.append({"KFa_failed": i2, "why": str(e)[:100]})
                        continue
                    if ok:
                        done2 = i2
                        break
                    log.append({"KFa_rejected": i2, "why": rej})
                    print("KFa rejected", i2, rej, flush=True)
                if done2 is None:
                    raise T.Stop(f"KFa: Panda 2 cannot take the near-side tail ({log[-3:]})")
                S_["KFa_check"] = meas(p2_piece=piece_at_pad(run, 2))
                print("KFa", S_["KFa_check"], flush=True)
                run.release(1, "KFb: Panda 1 opens (Panda 2 holds the tail)")
                run.wait(0.3, "KFb: settle")
            thr = SD.threading(run)
            P_ = run.pts("tail")
            other = P_[run.out_idx:run.free_idx - 4]
            tg = [i for i in range(thr[-1] + 12, len(P_) - 14) if np.min(np.linalg.norm(other - P_[i], axis=1)) * 1000 >= 20]
            S_["KFb_targets"] = {"threading": thr, "n": len(tg)}
            print("KFb targets", thr, tg[:3], tg[-3:], flush=True)
            run.free_only = True
            done1 = None
            for i in [tg[j] for j in (len(tg) // 3, len(tg) // 2, len(tg) // 5) if tg]:
                try:
                    ok, rej = KC.grasp_live(run, 1, i, "KFb", S_, log)
                except T.Stop as e:
                    if "missed" not in str(e) and "too far" not in str(e) and "no string within" not in str(e) and not str(e).startswith("planner"):
                        raise
                    log.append({"KFb_failed": i, "why": str(e)[:100]})
                    continue
                if ok:
                    done1 = i
                    break
            run.free_only = False
            if done1 is None:
                raise T.Stop(f"KFb: Panda 1 cannot take the tail beyond the loop ({log[-3:]})")
            thr = SD.threading(run)
            S_["KFb_check"] = meas(p1_piece=piece_at_pad(run, 1), threading=thr)
            print("KFb", S_["KFb_check"], flush=True)
            if not thr or piece_at_pad(run, 1) <= thr[-1] or S_["KFb_check"]["det"] != 3:
                raise T.Stop("KFb: Panda 1 is not beyond the threading point")
            run.release(2, "KFc: Panda 2 opens (Panda 1 holds the threaded end beyond the loop)")
            S_["KFc_ret"] = R.planned_retreat(run, 2, "KFc: Panda 2 retreat")
            run.wait(0.3, "KFc: settle")
            thr = SD.threading(run)
            S_["KFc_check"] = meas(p1_piece=piece_at_pad(run, 1), threading=thr)
            print("KFc", S_["KFc_check"], flush=True)
            if not thr or piece_at_pad(run, 1) <= thr[-1] or S_["KFc_check"]["det"] != 3:
                raise T.Stop("KFc: threaded end lost")
            save("KF_P1_beyond_loop")
            last = "KF"
        # K5a Panda 2 on the standing part between the hole and the loose knot
        Pn = run.pts("tail")
        Lp = g.local(Pn) * 1000
        cand = [i for i in range(run.out_idx + 3, run.loop_idx[0]) if 8 <= Lp[i, 2] <= 22 and abs(Lp[i, 0]) < 15]
        S_["K5a_candidates"] = [(int(i), Lp[i].round(1).tolist()) for i in cand[::3]]
        print("K5a candidates", S_["K5a_candidates"][:8], flush=True)
        got = None
        for i1 in sorted(cand, key=lambda i: abs(Lp[i, 2] - 14))[:12:3]:
            try:
                ok, rej = KC.grasp_live(run, 2, i1, "K5a", S_, log)
            except T.Stop as e:
                if "missed" not in str(e) and "too far" not in str(e) and "no string within" not in str(e) and not str(e).startswith("planner"):
                    raise
                log.append({"K5a_failed": int(i1), "why": str(e)[:100]})
                continue
            if ok:
                got = i1
                break
            log.append({"K5a_rejected": int(i1), "why": rej})
        if got is None:
            raise T.Stop(f"K5a: no Panda 2 grasp on the standing part ({log[-3:]})")
        S_["K5a_check"] = {**meas(), "p2_piece": piece_at_pad(run, 2), "standing_range": [run.out_idx, run.loop_idx[0]],
                           "p2_local_mm": (g.local(run.K_pad(2)[0])[0] * 1000).round(1).tolist()}
        print("K5a_check", S_["K5a_check"], flush=True)
        if not (run.out_idx <= S_["K5a_check"]["p2_piece"] < run.loop_idx[0] + 5):
            raise T.Stop("K5a: Panda 2 is not on the standing part")
        save("K5a_both_holding")
        last = "K5a"
        # K5 cooperative pull-through
        rows, trans = [], 0
        thr0 = SD.threading(run)[-1]
        for s_ in range(a.strokes):
            d_ = C.unit(KB.dir_k(run, 1))
            try:
                st = run.carts(1, run.K_pad(1)[0] + d_ * a.stroke_mm * 1e-3, run.A[1].R, f"K5: Panda 1 pulls the free end, Panda 2 holds the standing part ({s_ + 1})",
                               speed=0.015, step_mm=2.0, stop_force=6.0)
            except T.Stop as e:
                if not str(e).startswith("planner"):
                    raise
                st = {"why": str(e)[:90]}
            th_ = SD.threading(run)
            m = meas(stroke=s_ + 1, stopped=st, threading=th_, pulled_through_mm=round((thr0 - th_[-1]) * 1.5, 1) if th_ else None)
            rows.append(m)
            print("K5", m, flush=True)
            if m["det"] != 3:
                raise T.Stop("K5: overhand topology lost")
            pr = [r.get("pulled_through_mm") for r in rows if "stroke" in r]
            if len(pr) >= 3 and pr[-1] is not None and pr[-3] is not None and pr[-1] - pr[-3] < 5:
                trans += 1
                if trans >= 2:
                    raise T.Stop("K5: no pull-through progress (knot translating) - Panda 2's hold is not controlling it")
            if not m.get("threading"):
                break                                    # tail fully through: nothing threads the original loop surface any more
            for k in (1, 2):
                if slip_mm(run, k) > SLIP_REGRASP_MM:
                    regrasp(run, k, piece_at_pad(run, k), f"K5 regrasp P{k}", S_, log)
                    rows.append({"regrasp": k, **meas()})
                    print("K5 regrasp", rows[-1], flush=True)
            if st and "why" in st:                       # out of reach: Panda 1 regrasps 60 mm beyond the knot core
                th_ = SD.threading(run)
                ip1 = piece_at_pad(run, 1)
                tgt = [th_[-1] + 30] if th_ and th_[-1] + 30 < ip1 - 5 else []
                if not tgt:
                    break
                regrasp(run, 1, tgt[-1], "K5 reach regrasp P1", S_, log)
                rows.append({"reach_regrasp": int(tgt[-1]), **meas()})
                print("K5 reach regrasp", rows[-1], flush=True)
                continue
            if st and st.get("why") == "force":
                break
            S_["K5"] = rows
        S_["K5"] = rows
        save("K5_pulled_through")
        last = "K5"
        # K7 cooperative tightening (both pull apart, force-limited)
        rows7 = []
        for F_ in [float(x) for x in a.targets.split(",")]:
            km = KB.knot_metrics(run)
            kc = g.world(np.atleast_2d(np.asarray(km.get("knot_centre_local_mm", [0, 20, 30])) * 1e-3))[0]
            d1 = C.unit(run.K_pad(1)[0] - kc)
            d2 = C.unit(run.K_pad(2)[0] - kc)
            try:
                run.carts2({1: (run.K_pad(1)[0] + d1 * 0.0015, run.A[1].R), 2: (run.K_pad(2)[0] + d2 * 0.0008, run.A[2].R)},
                           f"K7: both Pandas pull apart ({F_:.0f} N step)", speed=0.002, step_mm=0.5)
                st = run.carts(1, run.K_pad(1)[0] + d1 * 0.015, run.A[1].R, f"K7: Panda 1 pulls the free end against Panda 2 (limit {F_:.0f} N)",
                               speed=0.004, step_mm=1.0, stop_force=F_)
            except T.Stop as e:
                if not str(e).startswith("planner"):
                    raise
                st = {"why": str(e)[:90]}
            run.wait(0.3, f"K7: both hold ({F_:.0f} N step)")
            m = meas(target_N=F_, stopped=st)
            rows7.append(m)
            S_["K7"] = rows7
            print("K7", m, flush=True)
            if m["det"] != 3:
                raise T.Stop("K7: topology lost during tightening")
            save(f"K7_{int(F_)}N")
            last = f"K7_{int(F_)}N"
            for k in (1, 2):
                if slip_mm(run, k) > SLIP_REGRASP_MM:
                    regrasp(run, k, piece_at_pad(run, k), f"K7 regrasp P{k}", S_, log)
        # K8 ease, release, watch
        KR.ease_release(run, 1, "K8_p1", S_)
        run.release(2, "K8: Panda 2 opens")
        S_["K8_p2ret"] = R.planned_retreat(run, 2, "K8: Panda 2 retreat")
        run.wait(1.0, "K8 watch: knot alone (no robot contact)")
        S_["K8_1s"] = meas()
        run.wait(1.0, "K8 watch: knot alone (no robot contact)")
        S_["K8_2s"] = {**meas(), "knot": S.knot_state(run)}
        print("K8", S_["K8_1s"], S_["K8_2s"], flush=True)
        save("K8_released")
        last = "K8"
        out["result"] = "released, overhand " + ("kept" if S_["K8_2s"]["det"] == 3 else "LOST")
    except T.Stop as e:
        out["stop"] = str(e)
        print("STOP", e, flush=True)
        try:
            K.save(run, f"kbd{a.tag}_STOPPED_during_{'K5' if last in ('K4', 'K5a') else last}")
        except Exception as e2:
            print("save failed", e2)
    finally:
        out.update(last=last, monitor=run.mon, sim_t=float(run.d.time), wall_s=round(time.time() - t0, 1))
        (S.RES / f"run_kbd{a.tag}.json").write_text(json.dumps(out, indent=1, default=str))
        if rec.rows:
            rec.dump(f"kbd{a.tag}")
        print("DONE", last, out.get("result"), out.get("stop", ""), out["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
