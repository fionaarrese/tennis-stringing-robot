r"""ksho_run.py - simple overhand knot on ONE main string with two Pandas (validated primitives: kfa_robot plan_grasp /
tighten / ease_release, kdo_run planned_retreat, kwg_feed depth-verified centring before every close).
  K0 assisted loose loop (tip NOT through)  K1 Panda 1 grasps the loop top  K2 Panda 2 grasps the tail leg
  K5 Panda 2 pushes the tip through the loop  K6 handoff: Panda 1 leaves the loop, grasps the tip, Panda 2 releases
  K7 Panda 1 pulls the tip through  K8 force-limited tightening  K9 release + watch
    .venv\Scripts\python.exe six_mains\experimental\knot_simple_overhand\ksho_run.py --tag _o1
"""
import argparse
import json
import sys
import time

import numpy as np

import ksho_core as S

K, C, M = S.K, S.C, S.M
T = C.T
sys.path.insert(0, str(M.EXP / "knot_wall_grasp"))
import kfa_robot as KR  # noqa: E402
import kwg_feed as WG  # noqa: E402
R = KR.R


def knot_sig(run):
    ks = S.knot_state(run)
    return [ks["determinant"]], {"tip_local_mm": ks["tip_local_mm"], "dets": ks["dets"]}


KR.KR.core_sig = knot_sig           # kfa_robot.tighten checks the topology with this


def centred_grasp(run, k, label, log):
    """kwg_feed depth-verified grasp, for either Panda: centre the string 2 mm inside the open pads, then close."""
    run.allow_tail = {k}
    for attempt, zt in enumerate((WG.ZT, WG.ZT - 1.5)):
        moves = []
        for it in range(8):
            r, Rh = WG.centred(run, k)
            if r is None:
                raise T.Stop(f"{label}: no string within 8 mm of Panda {k}'s finger axis")
            ey, ez = r[1], r[2] - zt
            moves.append([round(float(x), 2) for x in r])
            if abs(ey) < 0.4 and abs(ez) < 0.6:
                break
            if abs(ey) > 15 or abs(ez) > 15:
                raise T.Stop(f"{label}: string {r.round(1).tolist()} too far from the open fingers")
            run.carts(k, run.K_pad(k)[0] + Rh @ np.array([0.0, ey, ez]) * 1e-3, run.A[k].R, f"{label}: centre the string between the open fingers",
                      speed=0.004, step_mm=0.5)
            run.wait(0.15, f"{label}: settle before close")
        ent = {"panda": k, "attempt": attempt, "centring": moves}
        log.append(ent)
        try:
            f = run.grasp(k, label)
            ent["finger_N"] = f
            run.allow_tail = set()
            return f
        except T.Stop as e:
            ent["miss"] = str(e)[:120]
            run.release(k, f"{label}: reopen after a miss")
    raise T.Stop(f"{label}: Panda {k} grasp missed twice")


def grasp_point(run, k, g, td, name, S_, log):
    plan, rej = KR.plan_grasp(run, k, g, td)
    if plan is None:
        run.allow_tail = set()
        raise T.Stop(f"{name}: no planner-feasible grasp ({rej})")
    qpre, R_, z = plan
    P0 = run.pts("tail")
    ig = int(np.argmin(np.linalg.norm(P0 - g, axis=1)))       # follow this string piece (the loop sags slowly)
    run.joint_move(k, qpre, f"{name}: Panda {k} moves to the pre-grasp pose", vmax=0.6)
    run.A[k].R = R_
    for back in (0.020, 0.008, 0.0):
        live = run.pts("tail")[ig]
        run.carts(k, live - z * back, R_, f"{name}: Panda {k} approaches the string (fingers open, tracking the live string)", speed=0.020, step_mm=2.0)
    g = run.pts("tail")[ig]
    run.wait(0.1, f"{name}: settle around the string")
    grip = centred_grasp(run, k, f"{name}: Panda {k} grasps", log)
    S_[name] = {"grip_N": grip, "point_local_mm": (run.G.local(g)[0] * 1000).round(1).tolist(), "planner_rejections": rej,
                "knot": S.knot_state(run), "monitor": dict(run.mon)}
    print(name, S_[name]["grip_N"], S_[name]["point_local_mm"], flush=True)


def near_local(run, tgt_mm):
    P = run.pts("tail")
    L = run.G.local(P) * 1000
    i = int(np.argmin(np.linalg.norm(L - np.asarray(tgt_mm), axis=1)))
    return P[i], C.unit(P[min(i + 2, len(P) - 1)] - P[max(i - 2, 0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_o1")
    ap.add_argument("--push", type=float, default=62.0)
    ap.add_argument("--no-k1", action="store_true", help="skip Panda 1 holding the loop (loop anchored by the racket only)")
    a = ap.parse_args()
    C.CK = S.CK
    K.CK = S.CK
    M.CK = S.CK
    t0 = time.time()
    run, pl = S.make_run(a.tag)
    K.park_arms(run)
    run.metrics = lambda label: {"label": label, "t": round(float(run.d.time), 4), "knot_det": S.knot_state(run)["determinant"],
                                 "speed_mm_s": None, "arc_inner_to_mouth_mm": None}
    out = {"tag": a.tag, "start": "ASSISTED loose loop with its crossing, tip NOT through the loop", "sho": run.sho, "stages": {}, "grasp_log": []}
    S_ = out["stages"]
    log = out["grasp_log"]
    rec = K.Rec(run)
    last = "K0"
    try:
        S_["K0_design"] = S.knot_state(run)
        run.wait(0.2, "K0 settle: ASSISTED loose loop (no robot action)")
        S_["K0"] = {"knot": S.knot_state(run), "monitor": dict(run.mon)}
        print("K0", S_["K0"]["knot"], flush=True)
        K.save(run, f"overhand{a.tag}_K0_loose_loop")
        # K1 Panda 1 holds the loop (top of the loop)
        if not a.no_k1:
            g, td = near_local(run, (3.5, 60, 72))
            grasp_point(run, 1, g, td, "K1", S_, log)
            K.save(run, f"overhand{a.tag}_after_K1"); last = "K1"
        else:
            S_["K1"] = {"skipped": "Panda 1 could not hold the sagging loop in _o1-_o3 (string drifted 9-24 mm off the open fingers)"}
        # K2 Panda 2 grasps the tail leg (tip ~50 mm ahead of the fingers)
        g, td = near_local(run, (-75, 30, 72))
        grasp_point(run, 2, g, td, "K2", S_, log)
        K.save(run, f"overhand{a.tag}_after_K2"); last = "K2"
        # K5 push the tip through the loop (+U), force-limited
        p0 = run.K_pad(2)[0]
        st = run.carts(2, p0 + run.G.u * a.push * 1e-3, run.A[2].R, "K5: Panda 2 passes the tip through the loop", speed=0.010, step_mm=2.0, stop_force=4.0)
        run.wait(0.2, "K5: hold")
        S_["K5"] = {"stopped": st, "knot": S.knot_state(run), "monitor": dict(run.mon)}
        print("K5", S_["K5"], flush=True)
        K.save(run, f"overhand{a.tag}_after_K5_tip_through"); last = "K5"
        if S_["K5"]["knot"]["determinant"] != 3:
            raise T.Stop(f"K5: tip not through the loop (determinant {S_['K5']['knot']['determinant']})")
        # K6 handoff: Panda 1 leaves the loop, grasps the protruding tip; Panda 2 releases
        if not a.no_k1:
            run.release(1, "K6: Panda 1 opens (leaves the loop)")
            S_["K6a"] = {"retreat": R.planned_retreat(run, 1, "K6: Panda 1 retreat"), "knot": S.knot_state(run)}
        P = run.pts("tail")
        tipU = run.G.local(P[-1])[0, 0] * 1000
        g, td = near_local(run, (min(tipU - 14, 26), 30, 72))
        grasp_point(run, 1, g, td, "K6", S_, log)
        run.release(2, "K6: Panda 2 opens (handoff done)")
        S_["K6b"] = {"retreat": R.planned_retreat(run, 2, "K6: Panda 2 retreat"), "knot": S.knot_state(run)}
        K.save(run, f"overhand{a.tag}_after_K6_handoff"); last = "K6"
        # K7 pull the tip through: steps along the live tail direction, force-limited
        rows = []
        for i in range(8):
            d_ = KR.pull_dir(run)
            d_ = C.unit(d_ + run.G.w * 0.3)
            st = run.carts(1, run.K_pad(1)[0] + d_ * 0.035, run.A[1].R, f"K7: Panda 1 pulls the tip through the loop ({i + 1})", speed=0.015,
                           step_mm=2.0, stop_force=2.5)
            ks = S.knot_state(run)
            f = float(np.linalg.norm(run.finger_forces(1)[1]))
            rows.append({"step": i + 1, "stopped": st, "pull_N": round(f, 2), "det": ks["determinant"], "extent_mm": ks["knot_extent_mm"]})
            print("K7", rows[-1], flush=True)
            if st and st.get("why") == "force":
                break
        S_["K7"] = {"pulls": rows, "monitor": dict(run.mon)}
        K.save(run, f"overhand{a.tag}_after_K7_pulled"); last = "K7"
        # K8 tighten (validated force-limited tightening)
        KR.tighten(run, 1, [2.0, 4.0, 6.0], "K8", S_, [3])
        K.save(run, f"overhand{a.tag}_after_K8_tight"); last = "K8"
        # K9 release + watch
        KR.ease_release(run, 1, "K9", S_)
        run.wait(1.0, "K9 watch: knot after both robots released (no robot contact)")
        S_["K9_watch"] = {"knot": S.knot_state(run), "monitor": dict(run.mon)}
        K.save(run, f"overhand{a.tag}_final_released"); last = "K9"
        out["result"] = "released, overhand " + ("kept" if S_["K9_watch"]["knot"]["determinant"] == 3 else "LOST")
    except T.Stop as e:
        out["stop"] = str(e)
        print("STOP", e, flush=True)
        try:
            K.save(run, f"overhand{a.tag}_at_stop_after_{last}")
        except Exception as e2:
            print("save failed", e2)
    finally:
        out.update(last=last, monitor=run.mon, sim_t=float(run.d.time), wall_s=round(time.time() - t0, 1))
        (S.RES / f"run{a.tag}.json").write_text(json.dumps(out, indent=1, default=str))
        if rec.rows:
            rec.dump(f"overhand{a.tag}")
        print("DONE", last, out.get("result"), out.get("stop", ""), out["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
