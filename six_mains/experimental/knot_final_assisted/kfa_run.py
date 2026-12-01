r"""kfa_run.py - final assisted Parnell at official 5H (corrected experimental geometry, kfa_core).
  I0  HUMAN-ASSISTED INITIALISATION: loose Parnell (kpr_scene.parnell_wp, the validated design) placed around the anchor
      outside 5H with the refined string; both Pandas folded and open. No weld/lock beyond the existing inner-end clamp
      weld and the two anchor welds in the bed (same as every earlier run).
  I1  settle 1 s, no robot contact.
  R*  robot stages (see kfa_robot.py)
Per-step monitor = kdp_core.DualRun.step (unchanged limits). Checkpoints: six_mains/checkpoints/knot_final_assisted/.
"""
import json
import sys
import time

import numpy as np

import kfa_core as K
import kpr_geom as G

C, T = K.C, K.T


def core_sig(run):
    F = run.F
    Tp, Ap = run.pts("tail"), run.pts("anchor")
    nin = int(np.argmin(np.linalg.norm(Tp - F.hole["entry"], axis=1)))
    LA = F.local(Ap)[:, 2]
    oi = np.nonzero(LA > -2.5e-3)[0]
    tp = G.topology(F, Tp, Ap[oi[0]:oi[-1] + 1], first=max(nin - 1, 0))
    L = F.local(Tp) * 1000
    ins = np.nonzero((np.abs(L[:, 0]) < 12) & (np.abs(L[:, 1]) < 14) & (L[:, 2] < 7))[0]
    ins = ins[ins >= nin]
    last = int(ins.max()) + 2 if len(ins) else nin
    sig = [("A" if c["with"] == "anchor" else "T") + ("+" if c["tail_is"] == "over" else "-") for c in tp["crossings"]
           if c["piece"] <= last and (c["with"] == "anchor" or int(c["with"].split()[-1]) <= last) and abs(c["dW_mm"]) < 5]
    return sig, {"core_pieces": [nin, last], "wraps_U_mm": round(float(L[ins, 0].mean()), 2) if len(ins) else None,
                 "arc_inner_to_mouth_mm": round(float(run.arc_at_point(F.hole["entry"])) * 1000, 2)}


def tail_profile(run, every=10):
    L = run.F.local(run.pts("tail")) * 1000
    nin = int(np.argmin(np.linalg.norm(run.pts("tail") - run.F.hole["entry"], axis=1)))
    return [np.round(L[i], 1).tolist() for i in range(nin, len(L), every)] + [np.round(L[-1], 1).tolist()]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "_1"
    t0 = time.time()
    run, pl = K.make_run(tag)
    park = K.park_arms(run)
    rec = K.Rec(run)
    out = {"tag": tag, "geometry": K.GEOM_INFO, "park_collisions": park, "stages": {}}
    S = out["stages"]
    info = run.check()
    sig0, ci = core_sig(run)
    out["design_core_signature"] = sig0
    S["I0"] = {"label": "HUMAN-ASSISTED INITIALISATION (loose Parnell placed, not robot-formed)", "penetration_min_dist_mm": K.penetrations(run),
               "full_signature": info["topology"], "core_signature": sig0, **ci, "tail": tail_profile(run)}
    K.save(run, f"loose_parnell_init{tag}", {"design_core_signature": sig0})
    print("I0", json.dumps(S["I0"], default=str)[:800], flush=True)
    try:
        sigs = []
        for k in range(10):
            run.wait(0.1, "I1 settle (robots folded, no contact)")
            s, ci = core_sig(run)
            sigs.append((round(float(run.d.time), 2), s == sig0, ci["wraps_U_mm"]))
        S["I1"] = {"signatures_match": sigs, "core_signature": s, **ci, "monitor": dict(run.mon), "tail": tail_profile(run)}
        K.save(run, f"loose_parnell_settled{tag}", {"design_core_signature": sig0})
        print("I1", json.dumps(S["I1"], default=str)[:1500], flush=True)
    except T.Stop as e:
        out["stop"] = str(e)
        K.save(run, f"init{tag}_at_stop")
        print("STOP", e, flush=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    rec.dump(f"init{tag}")
    (K.C.RES / f"run_init{tag}.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
