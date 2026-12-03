r"""kbg_run.py (copy of kbe_run.py + stage G/GC, 2026-12-03: near-frame positioning study) - receiver-first completion of the bimanual overhand (2026-12-02). Isolated, new file.
Start: kbe_K4a_loop_released (d1 robotic tip passage + Panda 1 opened on the loop; Panda 2 still holds the tail; det 3).
Receiver-first plan (kbe_plan.py, on this state): threading index 576 (knot determinant of the string cut at piece i), Panda 1
grasps planner-feasible on pieces 582-618 beyond it.
  K4b Panda 1 grasps the THREADED free tail (piece beyond the threading index; centring on free-tail pieces only)
  K4v validation: gripped index > threading index, grip forces, det 3; Panda 2 opens + retreats; diagnostic 20 mm pull must
      move the threading index back along the string (pull-through, not loop translation) -> only then K4_handoff_done
  K5a Panda 2 grasps the standing part near the hole        K5 cooperative strokes, pull-through measured by threading index
  K7  both pull apart, force-limited                        K8 ease, release both, 2 s watch
"""
import argparse
import json
import time

import mujoco

import numpy as np

import kbo_core as B
import kbo_run as KB
import ksho_core as S
import ksho_run as KRN
import kbc_probe as KP
import kbc_run as KC
import kbd_run as KD
import kbd_side as SD

K, C = S.K, S.C
T = C.T
KR, R = KRN.KR, KRN.R
SEG = 1.5
WIDE = 0.012          # m per finger (Panda finger range 0-0.04)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_f1")
    ap.add_argument("--resume", default="kbe_K4a_loop_released")
    ap.add_argument("--stage", default="K4")
    ap.add_argument("--strokes", type=int, default=22)
    ap.add_argument("--stroke-mm", type=float, default=25.0)
    ap.add_argument("--targets", default="2,4,6,8,10")
    ap.add_argument("--roll-deg", type=float, default=0.0)
    ap.add_argument("--p1-regrasp-mm", type=float, default=0.5)
    ap.add_argument("--ease-before-p2", action="store_true")
    ap.add_argument("--p2-close-in-place", action="store_true")
    ap.add_argument("--lower-before-release", type=float, default=0.0)
    ap.add_argument("--ease-steps", type=int, default=20)
    ap.add_argument("--p2-first", action="store_true")
    ap.add_argument("--gdir", default="string")
    ap.add_argument("--gspeed", type=float, default=0.004)
    ap.add_argument("--settle", type=float, default=0.3)
    ap.add_argument("--fcap", type=float, default=3.0)
    ap.add_argument("--mig-stop", type=float, default=25.0, help="stop when the hole->core arc grew this much (mm)")
    ap.add_argument("--gc", action="store_true", help="K5s variant: Panda 2 grasps the LOOP strand just past the crossing (knot stop)")
    ap.add_argument("--gc-clear", type=float, default=6.0)
    ap.add_argument("--stop-after", default="")
    ap.add_argument("--gpos", type=float, default=0.0, help="positioning: both Pandas move toward the hole (-W) by this many mm before tightening")
    ap.add_argument("--gpos-p1", type=float, default=0.0)
    ap.add_argument("--gpos-dir", default="0,0,-1")
    ap.add_argument("--loose-n", type=float, default=1.0, help="EXPERIMENTAL open-gripper-on-string limit (default 1.0 = unchanged)")
    a = ap.parse_args()
    C.CK = K.CK = S.M.CK = S.CK
    t0 = time.time()
    geo = B.install(HOOK_U=-0.265)
    run, _ = S.make_run(a.tag)
    K.park_arms(run)
    g = run.G
    KP.setup(run, geo)
    L0 = g.local(run.pts0) * 1000
    run.free_idx = run.tail_idx + int(np.argmin(L0[run.tail_idx:, 0])) + 12
    run.metrics = lambda label: {"label": label, "t": round(float(run.d.time), 4), "knot_det": S.knot_state(run)["determinant"],
                                 "speed_mm_s": None, "arc_inner_to_mouth_mm": None}
    out = {"tag": a.tag, "resumed_from": a.resume, "stages": {}, "grasp_log": []}
    S_, log = out["stages"], out["grasp_log"]
    K.load(run, S.CK / f"{a.resume}.pkl")
    rec = K.Rec(run)
    last = a.resume
    if a.loose_n != 1.0:
        # EXPERIMENTAL sensitivity configuration (this process only): open GRIPPER fingers on the string may reach a.loose_n N.
        # Arm links / hand body on the string stay at 1 N; open-hand contact > 1 N sustained > 0.5 s (wedging / drag) stops.
        import kdp_core as KDC
        KDC.LOOSE_N = a.loose_n
        out["EXPERIMENTAL_open_gripper_on_string_limit_N"] = a.loose_n
        acc = {"t": 0.0, "n": 0, "peak": 0.0, "over_1N_events": 0}
        out["open_hand_watch"] = acc
        f6 = np.zeros(6)
        _st = run.step
        dt5 = 5 * run.m.opt.timestep

        def step2(label):
            _st(label)
            acc["n"] += 1
            if acc["n"] % 5:
                return
            fo = 0.0
            for ci in range(run.d.ncon):
                c_ = run.d.contact[ci]
                for k_, A_ in run.A.items():
                    r_ = c_.geom1 if c_.geom1 in A_.geoms else (c_.geom2 if c_.geom2 in A_.geoms else None)
                    if r_ is None:
                        continue
                    o_ = c_.geom2 if r_ == c_.geom1 else c_.geom1
                    if o_ not in run.str or o_ in run.aset or r_ in A_.base_geoms:
                        continue
                    mujoco.mj_contactForce(run.m, run.d, ci, f6)
                    f_ = float(f6[0])
                    if r_ in A_.fset:
                        if A_.f_cmd >= C.OPEN - 1e-9 and not A_.closing:
                            fo = max(fo, f_)
                    elif f_ > 1.0:
                        raise T.Stop(f"{A_.name} link {run.m.body(run.m.geom_bodyid[r_]).name} presses on the tail {f_:.2f} N (link limit kept at 1 N) during '{label}'")
            if fo > 1.0:
                if acc["t"] == 0.0:
                    acc["over_1N_events"] += 1
                acc["t"] += dt5
            else:
                acc["t"] = 0.0
            acc["peak"] = max(acc["peak"], round(fo, 3))
            if acc["t"] > 0.5:
                raise T.Stop(f"open-hand contact > 1 N sustained {acc['t']:.2f} s (wedging / drag) during '{label}'")
        run.step = step2

    def meas(**kw):
        km = KB.knot_metrics(run)
        return {"det": S.knot_state(run)["determinant"], "thread_idx": SD.thread_index_fast(run),
                "p1_idx": KD.piece_at_pad(run, 1) if run.A[1].holding else None, "p2_idx": KD.piece_at_pad(run, 2) if run.A[2].holding else None,
                "F1_N": round(float(np.linalg.norm(run.finger_forces(1)[1])), 2), "F2_N": round(float(np.linalg.norm(run.finger_forces(2)[1])), 2),
                "slip1_mm": round(KD.slip_mm(run, 1), 3), "slip2_mm": round(KD.slip_mm(run, 2), 3),
                "pad1_local_mm": (g.local(run.K_pad(1)[0])[0] * 1000).round(1).tolist(), **km, **core_info(), **kw}

    def save(nm):
        K.save(run, f"kbg{a.tag}_{nm}")
        rec.dump(f"kbg{a.tag}")

    def grasp_any(k, idxs, name):
        for i in idxs:
            try:
                ok, rej = KC.grasp_live(run, k, i, name, S_, log)
            except T.Stop as e:
                if not any(x in str(e) for x in ("missed", "too far", "no string within")) and not str(e).startswith("planner"):
                    raise
                log.append({name: i, "fail": str(e)[:100]})
                print(name, "failed at", i, str(e)[:100], flush=True)
                continue
            if ok:
                return i
            log.append({name: i, "rejected": rej})
        return None

    try:
        if a.stage in ("K4", "K4c"):
          if a.stage == "K4":
              m0 = meas()
              S_["K4a"] = m0
              print("K4a", m0, flush=True)
              thr = m0["thread_idx"]
              if m0["det"] != 3 or thr is None:
                  raise T.Stop("K4a: not threaded")
              n = len(run.pts("tail"))
              cands = [i for i in (thr + 28, thr + 24, thr + 32, thr + 20) if i < n - 18]
              run.free_only = True
              got = grasp_any(1, cands, "K4b")
              run.free_only = False
              if got is None:
                  raise T.Stop(f"K4b: no Panda 1 grasp on the threaded tail ({log[-3:]})")
              m = meas(target_idx=got)
              S_["K4b_check"] = m
              print("K4b_check", m, flush=True)
              if m["det"] != 3 or m["thread_idx"] is None or m["p1_idx"] <= m["thread_idx"]:
                  raise T.Stop(f"K4b: Panda 1 piece {m['p1_idx']} is not beyond the threading index {m['thread_idx']}")
              save("K4b_P1_on_threaded_end_P2_holding")
          if True:
            # Panda 1 rolls its wrist 90 deg about the held string so its hand body leaves the frame side (where the collapsed loop
            # strands lie, g3/g4 contacts on Panda 1's hand) and sits above the string.
            R1 = run.A[1].R
            xa1 = C.unit(R1[:, 0])
            best1 = None
            for sgn in (1.0, -1.0):
                Kx = np.array([[0, -xa1[2], xa1[1]], [xa1[2], 0, -xa1[0]], [-xa1[1], xa1[0], 0]]) * sgn
                Rr = (np.eye(3) + Kx + Kx @ Kx) @ R1
                sc = float(Rr[:, 2] @ (-g.v))
                if best1 is None or sc > best1[0]:
                    best1 = (sc, Rr)
            run.carts(1, run.K_pad(1)[0], best1[1], "K4: Panda 1 rolls its wrist about the held threaded end (hand above the string)", speed=0.008, step_mm=1.0)
            run.wait(0.2, "K4: settle")
            S_["K4_p1roll"] = {"score": round(best1[0], 3), "slip1_mm": round(KD.slip_mm(run, 1), 3), "det": S.knot_state(run)["determinant"]}
            print("K4 p1roll", S_["K4_p1roll"], flush=True)
            # WIDE release: the standard 'open' is 2.125 mm per finger - the springing tail wedged in the finger taper (g1/f8
            # contacts on p2_L_taper 20-23 mm above the pad). Open to 12 mm per finger (Panda range 0-40 mm) instead.
            A2 = run.A[2]
            A2.closing = True
            try:
                run.fingers(2, C.CLOSED_PLAN, "K4: Panda 2 eases its grip", ramp=0.3, wait=0.1)
                A2.holding = False
                run.fingers(2, WIDE, "K4: Panda 2 opens WIDE (24 mm gap) - Panda 1 holds the threaded end", ramp=0.4, wait=0.2)
            finally:
                A2.closing = False
            run.wait(0.4, "K4: the released tail springs free between the wide-open fingers")
            Rh2 = run.d.site_xmat[run.A[2].pad_site].reshape(3, 3)
            rel = (run.tail() - run.pad(2)) @ Rh2 * 1000
            nr = rel[np.abs(rel[:, 0]) < 8]
            S_["K4_after_open"] = {"string_at_pad_yz_mm": nr[np.argmin(nr[:, 1] ** 2 + nr[:, 2] ** 2)].round(2).tolist() if len(nr) else None,
                                   "open_hand_N_max": run.mon["max_open_hand_on_tail_N"]}
            print("K4 after open", S_["K4_after_open"], flush=True)
            # ADAPTIVE release: centre the measured string in the wide gap, lift the fingertips off fast, withdraw outward, lift.
            sy, sz = (S_["K4_after_open"]["string_at_pad_yz_mm"] or [0, 0, 0])[1:]
            Rz = run.A[2].R
            run.allow_tail = {2}
            if abs(sy) > 2.0 and False:
                run.carts(2, run.K_pad(2)[0] + Rz[:, 1] * sy * 1e-3, Rz, "K4: Panda 2 centres the released string in its open hand", speed=0.004, step_mm=0.5)
            for nm, dv, mm, sp in (("fingertips off the string (fast)", -C.unit(Rz[:, 2]), 30, 0.040), ("withdraws outward (+W)", g.w, 40, 0.010),
                                   ("lift", g.v, 40, 0.012)):
                run.carts(2, run.K_pad(2)[0] + dv * mm * 1e-3, Rz, f"K4: Panda 2 {nm} {mm} mm", speed=sp, step_mm=1.0)
            run.allow_tail = set()
            S_["K4_p2ret"] = {"escape": ["wide open 24 mm", "no centring", "fast -approach 30", "+W 40", "lift 40"]}
            print("K4 retreat", S_["K4_p2ret"], "open hand max", run.mon["max_open_hand_on_tail_N"], flush=True)
            run.wait(0.3, "K4: handoff - only Panda 1 holds")
            m = meas()
            S_["K4c_check"] = m
            print("K4c_check", m, flush=True)
            if m["det"] != 3 or m["thread_idx"] is None or m["p1_idx"] <= m["thread_idx"]:
                raise T.Stop("K4c: threaded configuration lost after Panda 2 released")
            thr_b = m["thread_idx"]
            d_ = C.unit(KB.dir_k(run, 1))
            run.carts(1, run.K_pad(1)[0] + d_ * 0.020, run.A[1].R, "K4v: diagnostic pull of the threaded end (20 mm)", speed=0.010, step_mm=1.0, stop_force=4.0)
            m = meas()
            thr_a = m["thread_idx"]
            pt = None if thr_a is None else round((thr_b - thr_a) * SEG, 1)
            S_["K4v_diag"] = {**m, "thread_before": thr_b, "thread_after": thr_a, "pulled_through_mm": pt}
            print("K4v_diag", S_["K4v_diag"], flush=True)
            if m["det"] != 3 or pt is None or pt < 6.0:
                raise T.Stop(f"K4v: diagnostic pull did not pull string through the loop (pulled_through {pt} mm) - handoff rejected")
            save("K4_handoff_done")
            last = "K4"
        if a.stage in ("K4", "K4c", "K5a"):
          if True:
            # K5a Panda 2 on the standing part near the hole (centring restricted to the standing part's material range)
            Pn = run.pts("tail")
            Lp = g.local(Pn) * 1000
            cand = sorted([i for i in range(run.out_idx + 3, run.loop_idx[0]) if 8 <= Lp[i, 2] <= 22 and abs(Lp[i, 0]) < 15],
                          key=lambda i: abs(Lp[i, 2] - 14))[:12:3]
            run.centre_range = (run.out_idx, run.loop_idx[0])
            Pn_ = run.pts("tail")
            oth = np.vstack([Pn_[run.loop_idx[0] + 10:]])
            cand = [i for i in cand if np.min(np.linalg.norm(oth - Pn_[i], axis=1)) * 1000 >= 6] or cand
            try:
                got5 = grasp_any(2, cand, "K5a")
            finally:
                run.centre_range = None
            if got5 is None:
                raise T.Stop(f"K5a: no Panda 2 grasp on the standing part ({log[-3:]})")
            m = meas(p2_local_mm=(g.local(run.K_pad(2)[0])[0] * 1000).round(1).tolist())
            S_["K5a_check"] = m
            print("K5a_check", m, flush=True)
            on_standing = run.out_idx <= m["p2_idx"] < run.loop_idx[0] + 5
            at_hole = float(np.linalg.norm(np.asarray(m["p2_local_mm"]))) <= 20.0
            pinch = (not on_standing) and at_hole and m["thread_idx"] is not None and m["p2_idx"] < m["thread_idx"] - 40
            S_["K5a_hold"] = "standing part" if on_standing else ("crossing pinch at the hole (near-side strand piece %d)" % m["p2_idx"] if pinch else "INVALID")
            print("K5a hold", S_["K5a_hold"], flush=True)
            if not (on_standing or pinch):
                raise T.Stop("K5a: Panda 2 neither on the standing part nor pinching the crossing at the hole")
            save("K5a_both_holding")
            last = "K5a"
        if a.stage == "K5r":
            m = meas()
            S_["K5r0"] = m
            print("K5r0", m, flush=True)
            Pn_ = run.pts("tail")
            Lp = g.local(Pn_) * 1000
            cand = []
            for i in range(125, 100, -2):
                oth = np.r_[run.out_idx:i - 12, i + 12:len(Pn_)]
                if np.min(np.linalg.norm(Pn_[oth] - Pn_[i], axis=1)) * 1000 >= 8.0:
                    cand.append(i)
            S_["K5r_candidates"] = [(int(i), Lp[i].round(1).tolist()) for i in cand]
            print("K5r candidates", S_["K5r_candidates"][:6], flush=True)
            if not cand:
                raise T.Stop("K5r: no clear standing-part section")
            A2 = run.A[2]
            A2.closing = True
            try:
                run.fingers(2, C.CLOSED_PLAN, "K5r: Panda 2 eases the crossing pinch (Panda 1 holds the threaded end)", ramp=0.3, wait=0.1)
                A2.holding = False
                run.fingers(2, WIDE, "K5r: Panda 2 opens wide", ramp=0.4, wait=0.2)
            finally:
                A2.closing = False
            run.allow_tail = {2}
            run.carts(2, run.K_pad(2)[0] - C.unit(run.A[2].R[:, 2]) * 0.030, run.A[2].R, "K5r: Panda 2 fingertips off the crossing (fast)", speed=0.040, step_mm=1.0)
            run.allow_tail = set()
            run.A[2].f_cmd = C.OPEN
            run.fingers(2, C.OPEN, "K5r: Panda 2 back to the normal opening", ramp=0.3, wait=0.1)
            run.centre_range = (run.out_idx, 126)
            try:
                got = grasp_any(2, cand[:4], "K5r")
            finally:
                run.centre_range = None
            if got is None:
                raise T.Stop(f"K5r: no grasp on the standing part ({log[-3:]})")
            m = meas(p2_local_mm=(g.local(run.K_pad(2)[0])[0] * 1000).round(1).tolist())
            S_["K5r_check"] = m
            print("K5r_check", m, flush=True)
            if not (run.out_idx <= m["p2_idx"] <= 127) or m["det"] != 3:
                raise T.Stop("K5r: Panda 2 not on the standing part")
            save("K5r_P2_on_standing_part")
            last = "K5r"
        # every gripper opening from here on is WIDE (12 mm per finger): audited after h2 (narrow opening wedged the string)
        def release_wide(k, label, _run=run):
            A_ = _run.A[k]
            A_.closing = True
            try:
                _run.fingers(k, C.CLOSED_PLAN, label + ": ease", ramp=0.3, wait=0.1)
                A_.holding = False
                _run.fingers(k, WIDE, label + ": open WIDE (12 mm per finger)", ramp=0.4, wait=0.2)
            finally:
                A_.closing = False
        run.release = release_wide

        def retreat_wide(k, label, side=None):
            Rz = run.A[k].R
            run.allow_tail = {k}
            try:
                run.carts(k, run.K_pad(k)[0] - C.unit(Rz[:, 2]) * 0.030, Rz, f"{label}: fingertips off the string (fast) 30 mm", speed=0.040, step_mm=1.0)
                if side == "auto":            # move away from the hand's actual string contacts along the finger axis
                    Rh = run.d.site_xmat[run.A[k].pad_site].reshape(3, 3)
                    ys = []
                    for ci in range(run.d.ncon):
                        c_ = run.d.contact[ci]
                        nm = (mujoco.mj_id2name(run.m, mujoco.mjtObj.mjOBJ_GEOM, c_.geom1) or "") + "|" + (mujoco.mj_id2name(run.m, mujoco.mjtObj.mjOBJ_GEOM, c_.geom2) or "")
                        if "tail" in nm and ("p2_" in nm if k == 2 else ("p2_" not in nm and ("taper" in nm or "finger" in nm or "hand" in nm))):
                            ys.append(float((c_.pos - run.pad(k)) @ Rh[:, 1]) * 1000)
                    sy = -np.sign(np.mean(ys)) if ys else 0.0
                    S_.setdefault("auto_escape", []).append({"k": k, "contact_y_mm": [round(y, 1) for y in ys], "move_y": sy})
                    if sy:
                        run.carts(k, run.K_pad(k)[0] + Rh[:, 1] * sy * 0.015, Rz, f"{label}: away from the touching strand 15 mm", speed=0.006, step_mm=0.5)
                    side = ("lift", g.v, 30)
                for nm, dv, mm in ((("outward (+W)", g.w, 40) if side is None else side), ("lift", g.v, 40)):
                    run.carts(k, run.K_pad(k)[0] + dv * mm * 1e-3, Rz, f"{label}: {nm} {mm} mm", speed=0.012, step_mm=1.0)
                return ["wide open", "fast -approach 30", "+W 40", "lift 40"]
            except T.Stop as e:
                if not str(e).startswith("planner"):
                    raise
                r_ = R.planned_retreat(run, k, f"{label} (planned)")
                return ["wide open", "fast -approach 30", "planned " + str(r_.get("escape") if isinstance(r_, dict) else r_)]
            finally:
                run.allow_tail = set()

        def core_info():
            P = run.pts("tail")
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) * 1000
            o = run.out_idx
            Q = P[o:]
            D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
            ii, jj = np.nonzero((D < 0.0022) & (np.abs(np.arange(len(Q))[:, None] - np.arange(len(Q))[None]) > 8))
            sel = np.unique(np.concatenate([ii, jj])) + o if len(ii) else np.array([o])
            lo, hi = int(sel.min()), int(sel.max())
            Lc = g.local(P[sel]) * 1000
            return {"core_idx": [lo, hi], "hole_core_arc_mm": round(float(arc[lo] - arc[o]), 1),
                    "core_dist_mm": round(float(np.linalg.norm(Lc.mean(0))), 1), "core_c": Lc.mean(0).round(1).tolist()}
        out["core_info"] = core_info

        def cross_idx():
            P = run.pts("tail")
            tid = np.arange(run.loop_idx[1] + 5, len(P))
            cs_ = None
            for i in range(run.out_idx, run.loop_idx[0] + 120):
                if np.min(np.linalg.norm(P[tid] - P[i], axis=1)) * 1000 < 3.0:
                    cs_ = i
            return cs_
        if a.stage == "G":
            # Strategy B comparison: Panda 1 pulls the free end along a chosen direction in small, slow strokes with settling;
            # Panda 2 keeps the standing part. Feedback variable: string arc hole -> knot core (material indices).
            c0 = core_info()
            m0 = meas(**c0)
            S_["G0"] = m0
            print("G0", m0, flush=True)
            rows = []
            for s_ in range(a.strokes):
                if a.gdir == "string":
                    d_ = C.unit(KB.dir_k(run, 1))
                elif a.gdir == "core":       # straight away from the knot core
                    d_ = C.unit(run.K_pad(1)[0] - g.world(np.atleast_2d(np.asarray(core_info()["core_c"]) * 1e-3))[0])
                else:
                    d_ = C.unit(sum(float(x) * ax for x, ax in zip(a.gdir.split(","), (g.u, g.v, g.w))))
                try:
                    st = run.carts(1, run.K_pad(1)[0] + d_ * a.stroke_mm * 1e-3, run.A[1].R,
                                   f"G: Panda 1 pulls the free end ({a.gdir}) stroke {s_ + 1}, Panda 2 holds the standing part",
                                   speed=a.gspeed, step_mm=1.0, stop_force=a.fcap,
                                   stop_fn=lambda: KD.slip_mm(run, 1) > a.p1_regrasp_mm or KD.slip_mm(run, 2) > 0.5)
                except T.Stop as e:
                    if not str(e).startswith("planner"):
                        raise
                    st = {"why": str(e)[:90]}
                run.wait(a.settle, "G: settle")
                m = meas(stroke=s_ + 1, stopped=st, **core_info())
                rows.append(m)
                S_["G"] = rows
                print("G", {k_: m.get(k_) for k_ in ("stroke", "det", "thread_idx", "core_idx", "hole_core_arc_mm", "core_dist_mm", "knot_diameter_mm", "F1_N", "F2_N", "slip1_mm", "slip2_mm", "stopped")}, flush=True)
                if m["det"] != 3:
                    raise T.Stop("G: topology lost")
                if m["slip1_mm"] < a.p1_regrasp_mm and m["slip2_mm"] < 0.5:
                    save(f"G_stroke{s_ + 1:02d}")
                    last = f"G_stroke{s_ + 1:02d}"
                if st and (st.get("why") or "").startswith("planner"):
                    break
                if m["hole_core_arc_mm"] - c0["hole_core_arc_mm"] > a.mig_stop:
                    print("G: migration limit reached", flush=True)
                    break
                if st and st.get("why") == "force":
                    break
            raise T.Stop("G: comparison finished (not a failure)")
        if a.stage == "K5s":
            # independent standing-part grasp: Panda 2 leaves the two-strand crossing pinch (wide), re-plans on the settled string
            m = meas()
            S_["K5s0"] = m
            print("K5s0", m, flush=True)
            if a.roll_deg <= 0:      # i4 release: wide open, fast fingertip lift 30 mm, fingers stay wide
                run.release(2, "K5s: Panda 2 leaves the crossing pinch (Panda 1 holds the threaded end)")
                run.wait(0.3, "K5s: settle")
                Rz2 = run.A[2].R
                run.allow_tail = {2}
                run.carts(2, run.K_pad(2)[0] - C.unit(Rz2[:, 2]) * 0.030, Rz2, "K5s: Panda 2 fingertips off the crossing (fast) 30 mm", speed=0.040, step_mm=1.0)
                run.allow_tail = set()
                S_["K5s_ret"] = ["wide open", "fast -approach 30"]
            else:
                # lateral release (g3-validated geometry): roll the closed hand 90 deg about the pinched strands so the opening faces the
                # frame (-W), open wide, withdraw outward (+W) slowly - the strands leave through the opening, then lift.
                Rz2 = run.A[2].R
                xa = C.unit(Rz2[:, 0])
                Kx = np.array([[0, -xa[2], xa[1]], [xa[2], 0, -xa[0]], [-xa[1], xa[0], 0]])
                th_ = np.radians(a.roll_deg)
                Rr = max(((np.eye(3) + np.sin(th_) * sg * Kx + (1 - np.cos(th_)) * Kx @ Kx) @ Rz2 for sg in (1.0, -1.0)), key=lambda R__: float(R__[:, 2] @ (-g.w)))
                run.carts(2, run.K_pad(2)[0], Rr, f"K5s: Panda 2 rolls its gripping hand {a.roll_deg:.0f} deg about the pinched strands (opening toward the frame)",
                          speed=0.006, step_mm=1.0)
                run.wait(0.2, "K5s: settle")
                S_["K5s_roll"] = meas()
                print("K5s roll", {k_: S_["K5s_roll"][k_] for k_ in ("det", "slip1_mm", "slip2_mm", "F2_N")}, flush=True)
                run.release(2, "K5s: Panda 2 opens (Panda 1 holds the threaded end)")
                run.wait(0.3, "K5s: settle open")
                run.allow_tail = {2}
                run.carts(2, run.K_pad(2)[0] + g.w * 0.060, run.A[2].R, "K5s: Panda 2 withdraws outward (+W), the strands leave through the opening", speed=0.004, step_mm=1.0)
                run.carts(2, run.K_pad(2)[0] + g.v * 0.040, run.A[2].R, "K5s: Panda 2 lifts clear", speed=0.010, step_mm=1.0)
                run.allow_tail = set()
                S_["K5s_ret"] = ["roll 90 deg (opening -W)", "wide open", "+W 60", "lift 40"]
            run.wait(0.3, "K5s: settle")
            m = meas()
            S_["K5s_released"] = m
            print("K5s released", m, "open hand max", run.mon["max_open_hand_on_tail_N"], flush=True)
            if m["det"] != 3:
                raise T.Stop("K5s: topology lost after leaving the pinch")
            Pn_ = run.pts("tail")
            Lp = g.local(Pn_) * 1000
            cand = []
            cs = None
            if a.gc:     # live crossing: last standing/loop piece that touches the threaded tail (< 3 mm)
                tid = np.arange(run.loop_idx[1] + 5, len(Pn_))
                for i in range(run.out_idx, run.loop_idx[0] + 60):
                    if np.min(np.linalg.norm(Pn_[tid] - Pn_[i], axis=1)) * 1000 < 3.0:
                        cs = i
                S_["GC_crossing_std_idx"] = cs
                print("GC crossing (standing side) piece", cs, Lp[cs].round(1).tolist() if cs else None, flush=True)
                if cs is None:
                    raise T.Stop("GC: no crossing found")
            for i in (range(cs + 3, cs + 27) if a.gc else range(run.loop_idx[0] + 16, run.out_idx + 6, -2)):
                oth = np.r_[run.out_idx:max(run.out_idx, i - 12), i + 12:len(Pn_)]
                cl = float(np.min(np.linalg.norm(Pn_[oth] - Pn_[i], axis=1)) * 1000)
                if cl >= (a.gc_clear if a.gc else 8.0):
                    cand.append((i, round(cl, 1)))
            S_["K5s_candidates"] = [(int(i), c_, Lp[i].round(1).tolist()) for i, c_ in cand]
            print("K5s clear standing candidates", S_["K5s_candidates"][:8], flush=True)
            orig_pg = KR.plan_grasp

            def plan_wide(run_, k, g_, td, back=0.05):           # wider orientation search than the default (nmax 8, step 20)
                run_.allow_tail = {k}
                run_.sync_planner()
                P = run_.P
                cands, why = P.poses(k, g_, td, C.OPEN, step=15, nmax=30, extra_seeds=[run_.A[k].q_cmd], tail_ok=True)
                rej = dict(why)
                for z, R_, q in cands:
                    qpre = P.ik(k, g_ - z * back, R_, [q])
                    if qpre is None:
                        rej["pre IK"] = rej.get("pre IK", 0) + 1
                        continue
                    h = P.path(k, run_.A[k].q_cmd, qpre, C.OPEN, n=30)
                    if h:
                        rej["path " + h[:40]] = rej.get("path " + h[:40], 0) + 1
                        continue
                    _, _, h = P.move(k, qpre, g_ - z * back, g_, R_, R_, C.OPEN, step_mm=3, tail_ok=True)
                    if h:
                        rej["approach " + h[:40]] = rej.get("approach " + h[:40], 0) + 1
                        continue
                    return (qpre, R_, z), rej
                return None, rej
            Pn_ = run.pts("tail")
            p2now = run.K_pad(2)[0]
            order = sorted([i for i, _ in cand], key=(lambda i: i) if a.gc else (lambda i: np.linalg.norm(Pn_[i] - p2now)))
            S_["K5s_order"] = [(int(i), round(float(np.linalg.norm(Pn_[i] - p2now) * 1000), 1)) for i in order]
            print("K5s nearest-first", S_["K5s_order"][:6], flush=True)
            got = None
            run.centre_range = (cs + 1, cs + 40) if a.gc else (run.out_idx, run.loop_idx[0] + 20)
            try:
                for i in order[:(8 if a.gc else 5)]:
                    P_ = run.pts("tail")
                    td = C.unit(P_[i + 3] - P_[i - 3])
                    plan, rej = plan_wide(run, 2, P_[i], td, back=0.03)
                    run.allow_tail = {2}
                    if plan is None:
                        log.append({"K5s_rejected": int(i), "why": rej})
                        continue
                    _, R_, z = plan
                    try:      # SHORT Cartesian transition (collision-checked every step on the live string), fingers stay wide
                        run.carts(2, run.pts("tail")[i] - z * 0.030, R_, "K5s: Panda 2 moves directly to the standing part (Cartesian, fingers wide)",
                                  speed=0.008, step_mm=1.0)
                        for back in (0.012, 0.0):
                            P_ = run.pts("tail")
                            run.carts(2, P_[i] - z * back, KC.align_x(R_, C.unit(P_[i + 3] - P_[i - 3])),
                                      "K5s: Panda 2 approaches the standing part (following the live string)", speed=0.006, step_mm=1.0)
                        run.wait(0.15, "K5s: settle around the standing part")
                        WG = KRN.WG
                        orig = WG.centred
                        rng = run.centre_range

                        def cen(run_, kk, rng=rng):
                            Rh = run_.d.site_xmat[run_.A[kk].pad_site].reshape(3, 3)
                            rel = (run_.tail()[rng[0]:rng[1]] - run_.pad(kk)) @ Rh * 1000
                            near = rel[np.abs(rel[:, 0]) < 8]
                            return (near[int(np.argmin(near[:, 1] ** 2 + near[:, 2] ** 2))], Rh) if len(near) else (None, Rh)
                        WG.centred = cen
                        try:
                            fN = KRN.centred_grasp(run, 2, "K5s: Panda 2 grasps the standing part", log)
                        finally:
                            WG.centred = orig
                        S_["K5s_grip_N"] = fN
                        got = i
                        break
                    except T.Stop as e:
                        if not any(x in str(e) for x in ("missed", "too far", "no string within")) and not str(e).startswith("planner"):
                            raise
                        log.append({"K5s_failed": int(i), "why": str(e)[:100]})
                        print("K5s failed at", i, str(e)[:100], flush=True)
            finally:
                run.centre_range = None
                run.allow_tail = set()
            if got is None:
                raise T.Stop(f"K5s: no feasible independent standing-part grasp ({log[-4:]})")
            m = meas(p2_local_mm=(g.local(run.K_pad(2)[0])[0] * 1000).round(1).tolist())
            Rh2 = run.d.site_xmat[run.A[2].pad_site].reshape(3, 3)
            rel = (run.tail() - run.pad(2)) @ Rh2 * 1000
            inpad = np.where((np.abs(rel[:, 0]) < 10) & (np.abs(rel[:, 1]) < 3) & (np.abs(rel[:, 2]) < 6))[0]
            m["pieces_between_pads"] = inpad.tolist()
            S_["K5s_check"] = m
            print("K5s_check", m, flush=True)
            if a.gc:
                if not (cs < m["p2_idx"] <= cs + 40) or any(not (cs - 2 <= i <= cs + 45) for i in inpad):
                    raise T.Stop(f"GC: Panda 2 does not hold ONLY the loop strand next to the crossing (crossing {cs})")
            elif not (run.out_idx <= m["p2_idx"] <= run.loop_idx[0] + 20) or any(i > run.loop_idx[0] + 25 for i in inpad):
                raise T.Stop("K5s: Panda 2 does not hold ONLY the standing part")
            # load / unload test
            d_ = C.unit(KB.dir_k(run, 1))
            run.carts(1, run.K_pad(1)[0] + d_ * 0.003, run.A[1].R, "K5s: load test - Panda 1 pulls 3 mm against Panda 2", speed=0.002, step_mm=0.5, stop_force=2.0)
            mL = meas()
            run.carts(1, run.K_pad(1)[0] - d_ * 0.003, run.A[1].R, "K5s: unload test - Panda 1 eases 3 mm", speed=0.002, step_mm=0.5)
            mU = meas()
            S_["K5s_load_test"] = {"loaded": mL, "unloaded": mU}
            print("K5s load test", {k_: (mL[k_], mU[k_]) for k_ in ("F1_N", "F2_N", "slip1_mm", "slip2_mm", "det", "knot_to_mouth_mm")}, flush=True)
            if max(mL["slip2_mm"], mU["slip2_mm"], mL["slip1_mm"], mU["slip1_mm"]) > 0.5 or mU["det"] != 3:
                raise T.Stop("K5s: load/unload test failed")
            save("GC_loop_stop_grasp" if a.gc else "K5s_independent_standing_grasp")
            last = "GC" if a.gc else "K5s"
            if a.stop_after == "K5s":
                raise T.Stop("stop-after K5s (planned)")
        if a.stage == "K5v":
            # validate the independent standing-part grasp by ACTUAL finger contacts (j1: the geometric box also caught pieces
            # 251-252 lying next to the pads; only 85-88 touch Panda 2's fingers), then load / unload test
            f6_ = np.zeros(6)
            held = {1: {}, 2: {}}
            for ci in range(run.d.ncon):
                c_ = run.d.contact[ci]
                for k_, A_ in run.A.items():
                    r_ = c_.geom1 if c_.geom1 in A_.fset else (c_.geom2 if c_.geom2 in A_.fset else None)
                    if r_ is None:
                        continue
                    o_ = c_.geom2 if r_ == c_.geom1 else c_.geom1
                    if o_ in run.str:
                        mujoco.mj_contactForce(run.m, run.d, ci, f6_)
                        nm_ = run.m.geom(o_).name
                        held[k_][nm_] = round(held[k_].get(nm_, 0.0) + float(f6_[0]), 2)
            idx2 = sorted(int(n_.split("_g")[-1]) for n_ in held[2])
            idx1 = sorted(int(n_.split("_g")[-1]) for n_ in held[1])
            m = meas()
            S_["K5v_contacts"] = {"panda1_pieces": idx1, "panda2_pieces": idx2, "panda2_N": held[2]}
            print("K5v contacts", S_["K5v_contacts"], flush=True)
            ok2 = all(run.loop_idx[0] <= i_ < run.loop_idx[1] for i_ in idx2) if a.gc else all(run.out_idx <= i_ < run.loop_idx[0] for i_ in idx2)
            if not idx2 or not ok2 or not all(i_ >= (m["thread_idx"] or 10 ** 6) for i_ in idx1):
                raise T.Stop("K5v: grips are not on the intended strands only")
            d_ = C.unit(KB.dir_k(run, 1))
            run.carts(1, run.K_pad(1)[0] + d_ * 0.003, run.A[1].R, "K5v: load test - Panda 1 pulls 3 mm against Panda 2", speed=0.002, step_mm=0.5, stop_force=2.0)
            mL = meas()
            run.carts(1, run.K_pad(1)[0] - d_ * 0.003, run.A[1].R, "K5v: unload test - Panda 1 eases 3 mm", speed=0.002, step_mm=0.5)
            mU = meas()
            S_["K5v_load_test"] = {"loaded": mL, "unloaded": mU}
            print("K5v load test", {k_: (mL[k_], mU[k_]) for k_ in ("F1_N", "F2_N", "slip1_mm", "slip2_mm", "det", "knot_to_mouth_mm", "knot_diameter_mm")}, flush=True)
            if max(mL["slip2_mm"], mU["slip2_mm"], mL["slip1_mm"], mU["slip1_mm"]) > 0.5 or mU["det"] != 3:
                raise T.Stop("K5v: load/unload test failed")
            save("GC_loop_stop_validated" if a.gc else "K5s_independent_standing_grasp")
            last = "K5s"
        if a.gpos > 0:
            # POSITIONING: Panda 2 (holding the loop strand next to the crossing = knot stop) and Panda 1 (free end) move together
            # toward the frame; Panda 2's fingers push the loose crossing down the standing part toward the grommet.
            dv = C.unit(sum(float(x) * ax for x, ax in zip(a.gpos_dir.split(","), (g.u, g.v, g.w))))
            rowsP = [meas(cross=cross_idx())]
            print("GP0", {k_: rowsP[0].get(k_) for k_ in ("cross", "hole_core_arc_mm", "core_dist_mm", "knot_diameter_mm", "F1_N", "F2_N")}, flush=True)
            moved = 0.0
            while moved < a.gpos - 1e-6:
                stp = min(5.0, a.gpos - moved)
                try:
                    run.carts2({1: (run.K_pad(1)[0] + dv * stp * a.gpos_p1 * 1e-3, run.A[1].R), 2: (run.K_pad(2)[0] + dv * stp * 1e-3, run.A[2].R)},
                               "GP: both Pandas move the loose knot toward the grommet (Panda 2's fingers push the crossing)", speed=0.004, step_mm=0.5)
                except T.Stop as e:
                    if not str(e).startswith("planner"):
                        raise
                    rowsP.append({"planner": str(e)[:90]})
                    print("GP planner stop", str(e)[:90], flush=True)
                    break
                moved += stp
                run.wait(0.2, "GP: settle")
                mm_ = meas(cross=cross_idx(), moved_mm=moved)
                rowsP.append(mm_)
                S_["GP"] = rowsP
                print("GP", {k_: mm_.get(k_) for k_ in ("moved_mm", "det", "cross", "hole_core_arc_mm", "core_dist_mm", "knot_diameter_mm", "knot_to_mouth_mm", "F1_N", "F2_N", "slip1_mm", "slip2_mm")}, flush=True)
                if mm_["det"] != 3:
                    raise T.Stop("GP: topology lost")
                if mm_["slip1_mm"] < a.p1_regrasp_mm and mm_["slip2_mm"] < 0.5:
                    save(f"GP_{int(moved):02d}mm")
                    last = f"GP_{int(moved):02d}mm"
            if a.stop_after == "GP":
                raise T.Stop("stop-after GP (planned)")
        # K5 cooperative pull-through
        rows = []
        thr0 = SD.thread_index_fast(run)
        stall = 0
        for s_ in range(a.strokes):
            d_ = C.unit(KB.dir_k(run, 1))
            try:
                st = run.carts(1, run.K_pad(1)[0] + d_ * a.stroke_mm * 1e-3, run.A[1].R,
                               f"K5: Panda 1 pulls the threaded end, Panda 2 holds the standing part ({s_ + 1})", speed=0.020, step_mm=2.0, stop_force=6.0,
                               stop_fn=lambda: KD.slip_mm(run, 1) > a.p1_regrasp_mm or KD.slip_mm(run, 2) > 0.5)
            except T.Stop as e:
                if not str(e).startswith("planner"):
                    raise
                st = {"why": str(e)[:90]}
            m = meas(stroke=s_ + 1, stopped=st)
            m["pulled_through_mm"] = None if m["thread_idx"] is None else round((thr0 - m["thread_idx"]) * SEG, 1)
            rows.append(m)
            S_["K5"] = rows
            print("K5", m, flush=True)
            if m["det"] != 3:
                raise T.Stop("K5: overhand topology lost")
            pr = [r["pulled_through_mm"] for r in rows if r.get("stroke") and r.get("pulled_through_mm") is not None]
            if len(pr) >= 2 and pr[-1] - pr[-2] < 3 and not st and m["F1_N"] > 1.0:
                stall += 1
                if stall >= 2:
                    print("K5: no further pull-through (loop closed on the tail or translating)", flush=True)
                    break
            else:
                stall = 0
            for k in (1, 2):
                if KD.slip_mm(run, k) > (a.p1_regrasp_mm if k == 1 else 0.5):
                    if k == 2 and a.ease_before_p2:           # unload first: Panda 1 (still holding) eases its pull so the strands do not press Panda 2's fingers
                        ez = []
                        for _ in range(10):
                            f_ = float(np.linalg.norm(run.finger_forces(1)[1]))
                            ez.append(round(f_, 2))
                            if f_ < 0.5:
                                break
                            run.carts(1, run.K_pad(1)[0] - C.unit(KB.dir_k(run, 1)) * 0.0005, run.A[1].R, "K5: Panda 1 eases its pull before Panda 2 regrasps",
                                      speed=0.002, step_mm=0.5)
                            run.wait(0.05, "K5: ease settle")
                        print("K5 ease before P2 regrasp", ez, flush=True)
                    run.centre_range = (run.out_idx, run.loop_idx[1] + 140) if k == 2 else (run.free_idx - 40, None)
                    try:
                        run.release(k, f"K5: Panda {k} opens to regrasp in place (slip {KD.slip_mm(run, k):.2f} mm; the other Panda holds)")
                        WG = KRN.WG
                        orig = WG.centred
                        rng = run.centre_range

                        def cen(run_, kk, rng=rng):
                            Rh = run_.d.site_xmat[run_.A[kk].pad_site].reshape(3, 3)
                            rel = (run_.tail()[rng[0]:rng[1]] - run_.pad(kk)) @ Rh * 1000
                            near = rel[np.abs(rel[:, 0]) < 8]
                            return (near[int(np.argmin(near[:, 1] ** 2 + near[:, 2] ** 2))], Rh) if len(near) else (None, Rh)
                        WG.centred = cen
                        run.wait(0.3, f"K5: Panda {k} open wide, the string settles (the other Panda holds)")
                        try:
                            if k == 2 and a.p2_close_in_place:   # strands stay between the wide-open fingers: close WITHOUT moving the hand
                                run.allow_tail = {2}
                                fN = run.grasp(2, "K5 regrasp: Panda 2 closes again in place (no centring move on taut strands)")
                                run.allow_tail = set()
                                log.append({"in_place_regrasp_P2": fN})
                            else:
                                fN = KRN.centred_grasp(run, k, f"K5 regrasp: Panda {k} closes again on the same strand", log)
                        finally:
                            WG.centred = orig
                        if min(fN.values()) < 20.0:
                            raise T.Stop(f"K5 regrasp: weak grip {fN}")
                    finally:
                        run.centre_range = None
                    rows.append({"regrasp": k, **meas()})
                    print("K5 regrasp", rows[-1], flush=True)
                    if rows[-1]["det"] != 3:
                        raise T.Stop("K5: topology lost in a regrasp")
                    ok_idx = (run.out_idx <= rows[-1]["p2_idx"] <= run.loop_idx[1] + 140) if k == 2 else (rows[-1]["p1_idx"] >= (rows[-1]["thread_idx"] or 0))
                    if not ok_idx:
                        raise T.Stop(f"K5 regrasp: Panda {k} closed on the wrong strand ({rows[-1]})")
            if m["det"] == 3 and KD.slip_mm(run, 1) < a.p1_regrasp_mm and KD.slip_mm(run, 2) < 0.5 and run.A[1].holding and run.A[2].holding:
                save(f"K5_stroke{s_ + 1:02d}_validated")
            if st and "why" in st:                                   # Panda 1 out of reach: regrasp nearer the loop exit
                thr_ = SD.thread_index_fast(run)
                ip1 = KD.piece_at_pad(run, 1)
                if thr_ is None or thr_ + 30 >= ip1 - 5:
                    break
                run.free_only = True
                KD.regrasp(run, 1, thr_ + 30, "K5 reach regrasp P1", S_, log)
                run.free_only = False
                rows.append({"reach_regrasp": thr_ + 30, **meas()})
                print("K5 reach regrasp", rows[-1], flush=True)
                continue
            if st and st.get("why") == "force":
                break
        save("K5_pulled_through")
        last = "K5"
        # K7 cooperative tightening
        rows7 = []
        for F_ in [float(x) for x in a.targets.split(",") if x.strip()]:
            km = KB.knot_metrics(run)
            kc = g.world(np.atleast_2d(np.asarray(km.get("knot_centre_local_mm", [0, 20, 30])) * 1e-3))[0]
            d1 = C.unit(run.K_pad(1)[0] - kc)
            d2 = C.unit(run.K_pad(2)[0] - kc)
            try:
                run.carts2({1: (run.K_pad(1)[0] + d1 * 0.0015, run.A[1].R), 2: (run.K_pad(2)[0] + d2 * 0.0003, run.A[2].R)},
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
                raise T.Stop("K7: topology lost")
            save(f"K7_{int(F_)}N")
            last = f"K7_{int(F_)}N"
            for k in (1, 2):
                if KD.slip_mm(run, k) > (a.p1_regrasp_mm if k == 1 else 0.5):
                    run.release(k, f"K7: Panda {k} opens to regrasp in place (the other Panda holds)")
                    run.wait(0.3, "K7: settle")
                    KRN.centred_grasp(run, k, f"K7 regrasp: Panda {k} closes again", log)
        if a.p2_first:           # Panda 2 releases the standing part FIRST (Panda 1 still holds the free end) and lifts clear
            run.release(2, "K8: Panda 2 opens first (Panda 1 holds the free end)")
            run.wait(0.3, "K8: settle")
            S_["K8_p2ret"] = retreat_wide(2, "K8: Panda 2 retreat")
            run.carts(2, run.K_pad(2)[0] + g.v * 0.080, run.A[2].R, "K8: Panda 2 lifts well clear", speed=0.012, step_mm=2.0)
            S_["K8_after_p2"] = meas()
            print("K8 after P2 release", {k_: S_["K8_after_p2"][k_] for k_ in ("det", "F1_N", "knot_diameter_mm", "knot_to_mouth_mm")}, flush=True)
        ease = []
        for _ in range(a.ease_steps):
            f_ = float(np.linalg.norm(run.finger_forces(1)[1]))
            ease.append(round(f_, 2))
            if f_ < 0.4:
                break
            run.carts(1, run.K_pad(1)[0] - C.unit(KB.dir_k(run, 1)) * 0.0005, run.A[1].R, "K8: Panda 1 eases the pull", speed=0.002, step_mm=0.5)
            run.wait(0.05, "K8: ease settle")
        S_["K8_ease_N"] = ease
        if a.lower_before_release > 0:          # lay the free end down before letting go (no drop onto the machine)
            st_l = run.carts(1, run.K_pad(1)[0] - g.v * a.lower_before_release * 1e-3, run.A[1].R, "K8: Panda 1 lowers the free end before releasing",
                             speed=0.006, step_mm=1.0, stop_force=1.5)
            run.wait(0.5, "K8: the free end settles")
            S_["K8_lower"] = {"stopped": st_l, "F1_N": round(float(np.linalg.norm(run.finger_forces(1)[1])), 2)}
            print("K8 lower", S_["K8_lower"], flush=True)
        run.release(1, "K8: Panda 1 opens")
        run.wait(0.3, "K8: settle")
        S_["K8_p1ret"] = retreat_wide(1, "K8: Panda 1 retreat")
        if not a.p2_first:
            run.release(2, "K8: Panda 2 opens")
            run.wait(0.3, "K8: settle")
            S_["K8_p2ret"] = retreat_wide(2, "K8: Panda 2 retreat")
        print("K8 retreats", S_.get("K8_p1ret"), S_.get("K8_p2ret"), "open hand max", run.mon["max_open_hand_on_tail_N"], flush=True)
        run.wait(1.0, "K8 watch: knot alone (no robot contact)")
        S_["K8_1s"] = meas()
        run.wait(1.0, "K8 watch: knot alone (no robot contact)")
        S_["K8_2s"] = meas()
        run.wait(1.0, "K8 watch: knot alone (no robot contact)")
        S_["K8_3s"] = meas()
        print("K8", S_["K8_1s"], S_["K8_2s"], flush=True)
        save("K8_released")
        last = "K8"
        out["result"] = "released, overhand " + ("kept" if S_["K8_2s"]["det"] == 3 else "LOST")
    except T.Stop as e:
        out["stop"] = str(e)
        print("STOP", e, flush=True)
        try:
            K.save(run, f"kbg{a.tag}_STOPPED_after_{last}")
        except Exception as e2:
            print("save failed", e2)
    finally:
        out.update(last=last, monitor=run.mon, sim_t=float(run.d.time), wall_s=round(time.time() - t0, 1))
        (S.RES / f"run_kbg{a.tag}.json").write_text(json.dumps(out, indent=1, default=str))
        if rec.rows:
            rec.dump(f"kbg{a.tag}")
        print("DONE", last, out.get("result"), out.get("stop", ""), out["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
