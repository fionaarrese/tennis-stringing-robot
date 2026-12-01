r"""kfa_robot.py - robot stages from the settled HUMAN-ASSISTED loose Parnell (checkpoint loose_parnell_settled<tag>).
  R1  Panda 1: planned approach from its folded pose, grasps the free tail (~W 100 mm out of the frame)
  R2  Panda 1 tightens: force-limited pulls along the tail (targets KFA_TARGETS N), hold + core topology after each
  R3  Panda 2 (if planner-feasible): grasps the tail between the knot and Panda 1 (~W 55 mm); Panda 1 opens and
      retreats; Panda 2 makes the final cinch pull to the last target
  R4  holding Panda eases until the pull is ~0, opens, planned retreat; 1 s watch with no robot contact
  V   DIAGNOSTIC ACTUATOR LOADS (not robot): inner-end clamp weld OFF, standing part pulled into the bed 5/10/20 N
      (kpr protocol: 0.3 s ramp + 1 s hold), unload, 2 s watch
Unchanged limits (kdp_core DualRun.step). Every stage saves a checkpoint; *_at_stop on a stop.
    .venv\Scripts\python.exe ...\kfa_robot.py _1 [--no-p2]
"""
import json
import os
import sys
import time

import numpy as np

import kfa_core as K
import kfa_run as KR
import kdo_run as R

C, T = K.C, K.T
TARGETS = [float(x) for x in os.environ.get("KFA_TARGETS", "2,4,6,8").split(",")]
A1, W1 = int(os.environ.get("KFA_FIRST", "2")), float(os.environ.get("KFA_W1", "45"))
A2, W2 = 3 - A1, float(os.environ.get("KFA_W2", "25"))


def pull_dir(run):
    """tail direction (knot -> free end) at the grip, from the live string."""
    k = run.A[1] if run.A[1].holding else run.A[2]
    s = k.grip_arc
    p0, p1 = run.point_at_arc(s - 0.020)[0], run.point_at_arc(s)[0]
    return C.unit(np.asarray(p1) - np.asarray(p0))


def point_on_tail_at_W(run, w_mm):
    L = run.F.local(run.pts("tail")) * 1000
    i = int(np.argmin(np.abs(L[:, 2] - w_mm) + 1e3 * (L[:, 2] < 5)))
    P = run.pts("tail")
    return P[i], C.unit(P[min(i + 2, len(P) - 1)] - P[max(i - 2, 0)])


def plan_grasp(run, k, g, td, back=0.05):
    run.allow_tail = {k}
    run.sync_planner()
    P = run.P
    cands, why = P.poses(k, g, td, C.OPEN, step=20, nmax=8, extra_seeds=[run.A[k].q_cmd], tail_ok=True)
    rej = dict(why)
    for z, R_, q in cands:
        qpre = P.ik(k, g - z * back, R_, [q])
        if qpre is None:
            rej["pre IK"] = rej.get("pre IK", 0) + 1
            continue
        h = P.path(k, run.A[k].q_cmd, qpre, C.OPEN, n=30)
        if h:
            rej["path " + h[:40]] = rej.get("path " + h[:40], 0) + 1
            continue
        _, _, h = P.move(k, qpre, g - z * back, g, R_, R_, C.OPEN, step_mm=3, tail_ok=True)
        if h:
            rej["approach " + h[:40]] = rej.get("approach " + h[:40], 0) + 1
            continue
        return (qpre, R_, z), rej
    return None, rej


def grasp_at(run, k, w_mm, name, S):
    g, td = point_on_tail_at_W(run, w_mm)
    plan, rej = plan_grasp(run, k, g, td)
    if plan is None:
        run.allow_tail = set()
        raise T.Stop(f"{name}: no planner-feasible grasp at W {w_mm} mm ({rej})")
    qpre, R_, z = plan
    A = run.A[k]
    run.joint_move(k, qpre, f"{name}: Panda {k} moves to the pre-grasp pose", vmax=0.5)
    A.R = R_
    g, _ = point_on_tail_at_W(run, w_mm)                  # live string (it may have moved a little)
    run.carts(k, g, R_, f"{name}: Panda {k} approaches the tail (fingers open)", speed=0.010, step_mm=2.0)
    run.wait(0.1, f"{name}: settle around the tail")
    grip = run.grasp(k, f"{name}: Panda {k} grasps the tail")
    run.allow_tail = set()
    S[name] = {"grasp_W_mm": w_mm, "grip_N": grip, "pad_local_mm": run.loc(run.pad(k)), "planner_rejections": rej,
               "status": run.status(f"{name} grasped")}


def tighten(run, k, targets, name, S, sig0):
    rows = []
    for F_ in targets:
        d_ = pull_dir(run)
        p1 = run.K_pad(k)[0] + d_ * 0.015
        st = run.carts(k, p1, run.A[k].R, f"{name}: Panda {k} tightens (pull limit {F_:.0f} N)", speed=0.004, step_mm=1.0, stop_force=F_)
        run.wait(0.3, f"{name}: Panda {k} holds {F_:.0f} N")
        f = float(np.linalg.norm(run.finger_forces(k)[1]))
        sig, ci = KR.core_sig(run)
        rows.append({"target_N": F_, "stopped": st, "pull_N_after_hold": round(f, 2), "core_match": sig == sig0, "core": sig, **ci,
                     "slip_mm": run.mon["max_slip_mm"]})
        print(name, rows[-1], flush=True)
    S[name] = {"pulls": rows, "status": run.status(f"{name} tightened")}
    return rows


def ease_release(run, k, name, S):
    rows = []
    for _ in range(30):
        f = float(np.linalg.norm(run.finger_forces(k)[1]))
        rows.append(round(f, 2))
        if f < 0.4:
            break
        run.carts(k, run.K_pad(k)[0] - pull_dir(run) * 0.0005, run.A[k].R, f"{name}: Panda {k} eases the pull", speed=0.002, step_mm=0.5)
        run.wait(0.05, f"{name}: ease settle")
    run.release(k, f"{name}: Panda {k} opens")
    r = R.planned_retreat(run, k, f"{name}: Panda {k} retreat")
    S[name] = {"ease_pull_N": rows, "retreat": r, "status": run.status(f"{name} released")}


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "_1"
    use_p2 = "--no-p2" not in sys.argv
    t0 = time.time()
    run, pl = K.make_run(tag)
    K.park_arms(run)
    s = K.load(run, K.CK / f"loose_parnell_settled{tag}.pkl")
    sig0 = s["extra"]["design_core_signature"]
    rec = K.Rec(run)
    out = {"tag": tag, "start": f"loose_parnell_settled{tag} (HUMAN-ASSISTED initialisation)", "design_core_signature": sig0, "stages": {}}
    S = out["stages"]
    last = "loose_parnell_settled"
    try:
        grasp_at(run, A1, W1, "R1", S)
        K.save(run, f"robot{tag}_after_R1"); last = "R1"
        tighten(run, A1, TARGETS if not use_p2 else TARGETS[:-1], "R2", S, sig0)
        K.save(run, f"robot{tag}_after_R2"); last = "R2"
        holder = A1
        if use_p2:
            try:
                grasp_at(run, A2, W2, "R3a", S)
                holder = A2
            except T.Stop as e:
                S["R3a"] = {"skipped": str(e)}
                print("R3a skipped:", e, flush=True)
            if holder == A2:
                run.release(A1, f"R3b: Panda {A1} opens (Panda {A2} holds the tail)")
                S["R3b"] = {"retreat": R.planned_retreat(run, A1, f"R3b: Panda {A1} retreat"), "status": run.status("R3b handoff done")}
                tighten(run, A2, TARGETS[-1:], "R3c", S, sig0)
                K.save(run, f"robot{tag}_after_R3"); last = "R3"
            else:
                tighten(run, A1, TARGETS[-1:], "R2b", S, sig0)
        ease_release(run, holder, "R4", S)
        run.wait(1.0, "R4 watch: knot after both robots released")
        sig, ci = KR.core_sig(run)
        S["R4"]["watch"] = {"core_match": sig == sig0, "core": sig, **ci}
        K.save(run, f"robot{tag}_after_R4_released"); last = "R4"
        print("R4", S["R4"]["watch"], flush=True)
        # ---- diagnostic actuator loads (not robot)
        run.d.eq_active[run.eq_clamp] = 0
        V = []
        prev = 0.0
        a0 = KR.core_sig(run)[1]["arc_inner_to_mouth_mm"]
        for L_ in (5.0, 10.0, 20.0):
            run.run_for(0.3, f"V DIAGNOSTIC ACTUATOR load ramp {L_:.0f} N", f_in=(prev, L_), quiet=True)
            run.run_for(1.0, f"V DIAGNOSTIC ACTUATOR load hold {L_:.0f} N", f_in=(L_, L_), quiet=True)
            sig, ci = KR.core_sig(run)
            V.append({"load_N": L_, "core_match": sig == sig0, "core": sig, "draw_in_mm": round(ci["arc_inner_to_mouth_mm"] - a0, 2), **ci})
            print("V", V[-1], flush=True)
            K.save(run, f"robot{tag}_load_{int(L_)}N"); last = f"V{int(L_)}"
            prev = L_
        run.run_for(0.2, "V DIAGNOSTIC ACTUATOR unload", f_in=(prev, 0.0), quiet=True)
        for k in range(4):
            run.run_for(0.5, f"V watch after unload {k + 1}", quiet=True)
        sig, ci = KR.core_sig(run)
        V.append({"load_N": 0, "after_unload_2s": True, "core_match": sig == sig0, "core": sig, "draw_in_mm": round(ci["arc_inner_to_mouth_mm"] - a0, 2), **ci})
        S["V"] = V
        K.save(run, f"final_stable_parnell{tag}"); last = "final"
        print("V final", V[-1], flush=True)
    except T.Stop as e:
        out["stop"] = str(e)
        K.save(run, f"robot{tag}_at_stop_after_{last}")
        print("STOP", e, flush=True)
    out["last_stage"] = last
    out["monitor"] = dict(run.mon)
    out["runtime_s"] = round(time.time() - t0, 1)
    rec.dump(f"robot{tag}")
    (K.C.RES / f"run_robot{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    print("DONE", last, out.get("stop"), out["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
