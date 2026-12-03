r"""ksho_grip.py - Option 1 (user-approved 2026-12-01): ASSISTED initialization of the loose loop AND of the initial robot
grips (both arms placed on planner-checked, collision-free grasp poses with the fingers OPEN around the string at t = 0),
then the robots close (validated depth-verified grasp) and perform: K4 hold the loop, K5 Panda 2 passes the tip through
its own loop, K6 handoff (Panda 1 leaves the loop, takes the tip; Panda 2 lets go), K7 pull through, K8 force-limited
tightening, K9 release + watch. Fallback (Option 2) is a separate script.
    .venv\Scripts\python.exe six_mains\experimental\knot_simple_overhand\ksho_grip.py --tag _g1
"""
import argparse
import json
import time

import mujoco
import numpy as np

import ksho_core as S
import ksho_run as KRN

K, C, M = S.K, S.C, S.M
T = C.T
KR, R = KRN.KR, KRN.R


def place_on(run, k, tgt_mm, other_ok=True):
    """planner-checked grasp pose around the string piece nearest tgt (fingers open); returns the plan record."""
    g, td = KRN.near_local(run, tgt_mm)
    run.allow_tail = {k}
    run.sync_planner()
    cands, why = run.P.poses(k, g, td, C.OPEN, step=20, nmax=8, extra_seeds=[run.A[k].q_cmd], tail_ok=True)
    if not cands:
        raise T.Stop(f"init: no collision-free grasp pose for Panda {k} at {tgt_mm} ({dict(why)})")
    z, R_, q = cands[0]
    A = run.A[k]
    run.d.qpos[A.qadr] = q
    run.d.qpos[A.fadr] = C.OPEN
    A.q_cmd, A.f_cmd, A.holding = np.asarray(q).copy(), C.OPEN, False
    mujoco.mj_forward(run.m, run.d)
    A.R = run.P.arm[k].fk(A.q_cmd)[1]
    run.sync_planner()
    # static (pre-physics) correction of the ASSISTED placement: centre the string 2 mm inside the open pads
    corr = []
    for it in range(4):
        r, Rh = KRN.WG.centred(run, k)
        if r is None:
            pad = run.K_pad(k)[0]
            r = None
            corr.append("no string on the finger axis - IK onto the grasp point")
            tgt = g + (Rh if Rh is not None else A.R) @ np.array([0, 0, 0.002])
        else:
            ey, ez = r[1], r[2] - KRN.WG.ZT
            corr.append([round(float(x), 2) for x in r])
            if abs(ey) < 0.3 and abs(ez) < 0.4:
                break
            tgt = run.K_pad(k)[0] + Rh @ np.array([0.0, ey, ez]) * 1e-3
        q2 = run.P.ik(k, tgt, A.R, [A.q_cmd])
        if q2 is None:
            raise T.Stop(f"init: IK failed while centring Panda {k} on the string")
        run.d.qpos[A.qadr] = q2
        A.q_cmd = np.asarray(q2).copy()
        mujoco.mj_forward(run.m, run.d)
        A.R = run.P.arm[k].fk(A.q_cmd)[1]
        run.sync_planner()
    if run.P.collide(k, A.q_cmd, C.OPEN, tail_ok=True):
        raise T.Stop(f"init: centred Panda {k} pose collides {run.P.collide(k, A.q_cmd, C.OPEN, tail_ok=True)}")
    return {"centring": corr, "panda": k, "target_local_mm": list(tgt_mm), "point_local_mm": (run.G.local(g)[0] * 1000).round(1).tolist(),
            "n_candidates": len(cands), "rejections": dict(why)}


def contacts_robot_string(run):
    m, d = run.m, run.d
    rows = []
    for i in range(d.ncon):
        c = d.contact[i]
        a, b = c.geom1, c.geom2
        na, nb = m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name
        if ("tail_" in na) != ("tail_" in nb) and (not na.startswith(("racket", "world")) and not nb.startswith(("racket", "world"))):
            if any(s in na + nb for s in ("finger", "hand", "link", "pad")):
                rows.append((round(-c.dist * 1000, 3), na, nb))
    rows.sort(reverse=True)
    return rows[:6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_g1")
    ap.add_argument("--push", type=float, default=62.0)
    ap.add_argument("--p1", default="3.5,60,72")
    ap.add_argument("--p2", default="-75,30,72")
    ap.add_argument("--p1-off", action="store_true", help="Panda 1 leaves the loop just before the push (hands collide otherwise)")
    ap.add_argument("--targets", default="2,4,6")
    ap.add_argument("--fallback", action="store_true", help="OPTION 2: complete loose overhand placed by hand (tip already through)")
    a = ap.parse_args()
    if a.fallback:
        _oc = S.outside_curve

        def threaded():
            return np.vstack([_oc(), [(0.010, S.LOOP_V, S.LOOP_W), (0.035, S.LOOP_V, S.LOOP_W), (0.060, S.LOOP_V - 0.004, S.LOOP_W + 0.006)]])
        S.outside_curve = threaded
    C.CK = S.CK
    K.CK = S.CK
    M.CK = S.CK
    t0 = time.time()
    run, pl = S.make_run(a.tag)
    K.park_arms(run)
    run.metrics = lambda label: {"label": label, "t": round(float(run.d.time), 4), "knot_det": S.knot_state(run)["determinant"],
                                 "speed_mm_s": None, "arc_inner_to_mouth_mm": None}
    out = {"tag": a.tag, "start": "ASSISTED: loose loop (tip NOT through) + both arms placed open around the string", "sho": run.sho,
           "stages": {}, "grasp_log": []}
    S_ = out["stages"]
    log = out["grasp_log"]
    rec = None
    last = "init"
    try:
        p2 = tuple(float(x) for x in a.p2.split(","))
        p1 = tuple(float(x) for x in a.p1.split(","))
        if a.fallback:
            out["start"] = "ASSISTED (OPTION 2 fallback): complete LOOSE overhand placed by hand + Panda 1 placed open at the tip"
            S_["I_p1"] = place_on(run, 1, (42.0, 29.0, 74.0))
            S_["I_p2"] = {"point_local_mm": None, "note": "Panda 2 not used"}
        else:
            S_["I_p2"] = place_on(run, 2, p2)
            S_["I_p1"] = place_on(run, 1, p1)
        coll = {k: run.P.collide(k, run.A[k].q_cmd, C.OPEN, tail_ok=True) for k in (1, 2)}
        S_["I_check"] = {"planner_collision": coll, "robot_string_contacts_mm": contacts_robot_string(run),
                         "pen": K.penetrations(run), "knot": S.knot_state(run)}
        print("INIT", S_["I_p1"]["point_local_mm"], S_["I_p2"]["point_local_mm"], S_["I_check"], flush=True)
        if any(coll.values()):
            raise T.Stop(f"init: placed arms collide {coll}")
        rec = K.Rec(run)
        K.save(run, f"overhand{a.tag}_I0_assisted_loop_and_arms")
        # K1/K2 robots close on the string (validated depth-verified grasp), immediately (no time to sag)
        for k, nm in (((1, "K6"),) if a.fallback else ((2, "K2"), (1, "K1"))):
            f = KRN.centred_grasp(run, k, f"{nm}: Panda {k} closes on the string", log)
            S_[nm] = {"grip_N": f, "knot": S.knot_state(run), "monitor": dict(run.mon)}
            print(nm, f, flush=True)
        if a.fallback:
            run.wait(0.3, "F1: Panda 1 holds the tip of the hand-placed loose overhand")
            S_["F1"] = {"knot": S.knot_state(run), "monitor": dict(run.mon)}
            K.save(run, f"overhand{a.tag}_after_F1_tip_gripped"); last = "F1"
        else:
            run.wait(0.3, "K4: Panda 1 holds the loop, Panda 2 holds the free end")
            S_["K4"] = {"knot": S.knot_state(run), "monitor": dict(run.mon), "status": run.status("K4 both holding")}
            K.save(run, f"overhand{a.tag}_after_K4_both_gripping"); last = "K4"
            if a.p1_off:
                run.release(1, "K4: Panda 1 opens (loop stabilized; clears the way for Panda 2)")
                S_["K4b"] = {"retreat": R.planned_retreat(run, 1, "K4: Panda 1 retreat"), "knot": S.knot_state(run)}
            # K5 tip through the loop
            p0 = run.K_pad(2)[0]
            st = run.carts(2, p0 + run.G.u * a.push * 1e-3, run.A[2].R, "K5: Panda 2 passes the tip through its own loop", speed=0.010, step_mm=2.0,
                           stop_force=4.0)
            run.wait(0.2, "K5: hold")
            S_["K5"] = {"stopped": st, "knot": S.knot_state(run), "monitor": dict(run.mon)}
            print("K5", S_["K5"]["stopped"], S_["K5"]["knot"], flush=True)
            K.save(run, f"overhand{a.tag}_after_K5_tip_through"); last = "K5"
            if S_["K5"]["knot"]["determinant"] != 3:
                raise T.Stop(f"K5: tip not through the loop (determinant {S_['K5']['knot']['determinant']})")
            # K6 handoff
            if not a.p1_off:
              run.release(1, "K6: Panda 1 opens (leaves the loop)")
              S_["K6a"] = {"retreat": R.planned_retreat(run, 1, "K6: Panda 1 retreat"), "knot": S.knot_state(run)}
            tipU = run.G.local(run.pts("tail")[-1])[0, 0] * 1000
            g, td = KRN.near_local(run, (tipU - 14, run.G.local(run.pts("tail")[-1])[0, 1] * 1000, run.G.local(run.pts("tail")[-1])[0, 2] * 1000))
            KRN.grasp_point(run, 1, g, td, "K6", S_, log)
            run.release(2, "K6: Panda 2 opens (handoff done)")
            S_["K6b"] = {"retreat": R.planned_retreat(run, 2, "K6: Panda 2 retreat"), "knot": S.knot_state(run)}
            K.save(run, f"overhand{a.tag}_after_K6_handoff"); last = "K6"
        # K7 pull through
        rows = []
        for i in range(8):
            d_ = C.unit(KR.pull_dir(run) + run.G.w * 0.3)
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
        KR.tighten(run, 1, [float(x) for x in a.targets.split(",")], "K8", S_, [3])
        K.save(run, f"overhand{a.tag}_after_K8_tight"); last = "K8"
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
        if rec is not None and rec.rows:
            rec.dump(f"overhand{a.tag}")
        print("DONE", last, out.get("result"), out.get("stop", ""), out["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
