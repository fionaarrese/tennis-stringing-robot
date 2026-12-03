r"""kbc_probe.py - diagnostics for the K4 handoff (2026-12-02, task 'complete the bimanual overhand'). Loads a saved
bimanual checkpoint (never writes one), reports its real contents, and optionally
  plan    : planner feasibility of a Panda 1 / Panda 2 grasp at points along the threaded tail beyond the loop plane
  p2open  : physics - Panda 2 opens while Panda 1 keeps the loop; does the tip stay through the loop?
    python kbc_probe.py <checkpoint-name> <geo-json> [plan|p2open]
"""
import json
import sys
import time

import numpy as np

import kbo_core as B
import ksho_core as S
import kbo_run as KB
import ksho_run as KRN

K, C = S.K, S.C
KR = KRN.KR


def setup(run, geo):
    g = run.G
    Rr, WC = geo["R"], geo["WC"]
    q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(run.pts0, axis=0), axis=1))])
    run.out_idx = int(np.argmax(q >= run.sho["marks_m"]["outside"]))
    L0 = g.local(run.pts0) * 1000
    lo = run.out_idx + int(np.argmax(L0[run.out_idx:, 2] >= WC * 1000 - 1))
    hi = lo + 20 + int(np.argmax((L0[lo + 20:, 2] < (WC - Rr * 0.6) * 1000) & (L0[lo + 20:, 1] < Rr * 1000 * 0.5)))
    run.loop_idx = (lo, hi)
    run.tail_idx = hi + int(np.argmax(L0[hi:, 0] < -60))


def report(run, nm):
    g = run.G
    thr, info = KB.tip_through(run)
    L = g.local(run.pts("tail")) * 1000
    out = {"name": nm, "det": S.knot_state(run)["determinant"], "through": thr, **info, "tip_local_mm": L[-1].round(1).tolist(),
           "pad1_local_mm": (g.local(run.K_pad(1)[0])[0] * 1000).round(1).tolist(),
           "pad2_local_mm": (g.local(run.K_pad(2)[0])[0] * 1000).round(1).tolist(),
           "grip1_N": round(float(np.linalg.norm(run.finger_forces(1)[1])), 2), "grip2_N": round(float(np.linalg.norm(run.finger_forces(2)[1])), 2),
           "closed": {k: bool(run.A[k].closed) if hasattr(run.A[k], "closed") else None for k in (1, 2)}}
    print("REPORT", json.dumps(out), flush=True)
    return out


def main():
    ck, geo_s = sys.argv[1], sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else ""
    C.CK = K.CK = S.M.CK = S.CK
    t0 = time.time()
    geo = B.install(**json.loads(geo_s))
    run, _ = S.make_run("_kbc_probe")
    K.park_arms(run)
    setup(run, geo)
    K.load(run, S.CK / f"{ck}.pkl")
    run.metrics = lambda label: {"label": label, "t": round(float(run.d.time), 4), "knot_det": S.knot_state(run)["determinant"],
                                 "speed_mm_s": None, "arc_inner_to_mouth_mm": None}
    report(run, ck)
    if mode == "plan":
        thr, info = KB.tip_through(run)
        L = run.G.local(run.pts("tail")) * 1000
        P = run.pts("tail")
        for back in (3, 6, 10, 14, 20, 28):
            i = len(P) - back
            td = C.unit(P[min(i + 3, len(P) - 1)] - P[i - 3])
            for k in (1, 2):
                plan, rej = KR.plan_grasp(run, k, P[i], td)
                print("PLAN", k, back, L[i].round(1).tolist(), "OK" if plan else "NO", {a: b for a, b in rej.items()} if not plan else "", flush=True)
    elif mode == "p2open":
        run.release(2, "probe: Panda 2 opens, Panda 1 keeps the loop")
        for i in range(5):
            run.wait(0.2, "probe: watch")
            report(run, f"p2open+{0.2 * (i + 1):.1f}s")
    print("wall", round(time.time() - t0), "s", "monitor", run.mon, flush=True)


if __name__ == "__main__":
    main()
