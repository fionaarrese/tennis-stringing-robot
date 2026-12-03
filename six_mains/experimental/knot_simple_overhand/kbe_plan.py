r"""kbe_plan.py - receiver-first planning (2026-12-02). Re-creates the d1r 'loop released, Panda 2 still holds the tail' state
deterministically from kbc_d1_STOPPED_after_K2 (= post-K3 state), saves it as kbe_K4a_loop_released, then ONLY plans:
threading index (fan-surface test) and Panda 1 grasp plans on free-tail pieces BEYOND the threading point."""
import json
import numpy as np
import kbo_core as B, ksho_core as S, kbc_probe as KP, ksho_run as KRN, kbd_side as SD, kbd_run as KD
K, C = S.K, S.C
C.CK = K.CK = S.M.CK = S.CK
geo = B.install(HOOK_U=-0.265)
run, _ = S.make_run("_kbe_plan"); K.park_arms(run); KP.setup(run, geo)
L0 = run.G.local(run.pts0) * 1000
run.free_idx = run.tail_idx + int(np.argmin(L0[run.tail_idx:, 0])) + 12
run.metrics = lambda label: {"label": label, "t": round(float(run.d.time), 4), "knot_det": S.knot_state(run)["determinant"], "speed_mm_s": None, "arc_inner_to_mouth_mm": None}
import sys
if "--fresh" in sys.argv:
    K.load(run, S.CK / "kbc_d1_STOPPED_after_K2.pkl")
    run.release(1, "K4: Panda 1 opens on the loop (Panda 2 keeps the tail through it)")
    run.wait(0.6, "K4: the released loop settles on the tail")
    K.save(run, "kbe_K4a_loop_released")
else:
    K.load(run, S.CK / "kbe_K4a_loop_released.pkl")
P = run.pts("tail"); L = run.G.local(P) * 1000
thr = [SD.thread_index_det(run)]
print('det-threading', thr, 'fan', SD.threading(run), flush=True)
print("STATE det", S.knot_state(run)["determinant"], "threading", thr, "p2_piece", KD.piece_at_pad(run, 2), "tip", L[-1].round(1).tolist(), flush=True)
other = P[run.out_idx:run.free_idx - 4]
for i in range(thr[-1] + 6, len(P) - 8, 4):
    cl = float(np.min(np.linalg.norm(other - P[i], axis=1)) * 1000)
    td = C.unit(P[i + 3] - P[i - 3])
    plan, rej = KRN.KR.plan_grasp(run, 1, P[i], td)
    run.allow_tail = set()
    print("PLAN", i, L[i].round(1).tolist(), "clear_mm", round(cl, 1), "beyond_thr_mm", round((i - thr[-1]) * 1.5, 1), "OK" if plan else ("NO", rej), flush=True)
