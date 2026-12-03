r"""kbg_probe.py - read-only geometry probe for the near-frame positioning study (2026-12-03)."""
import sys, numpy as np
import kbo_core as B, ksho_core as S, kbc_probe as KP, kbd_run as KD, kbd_side as SD, kbo_run as KB
K, C = S.K, S.C
C.CK = K.CK = S.M.CK = S.CK
geo = B.install(HOOK_U=-0.265); run, _ = S.make_run("_gp"); K.park_arms(run); KP.setup(run, geo)
g = run.G
for ck in sys.argv[1:]:
    K.load(run, S.CK / f"{ck}.pkl")
    P = run.pts("tail"); L = g.local(P) * 1000
    print("==", ck, "det", S.knot_state(run)["determinant"], "thr", SD.thread_index_fast(run), "n", len(P))
    print("bases", {k: (g.local(run.d.xpos[run.m.body(A.base_body).id][None])[0]*1000).round(0).tolist() if hasattr(A,'base_body') else None for k, A in run.A.items()})
    for k in (1, 2):
        print("pad", k, (g.local(run.K_pad(k)[0][None])[0]*1000).round(1).tolist(), "hold", run.A[k].holding, "idx", KD.piece_at_pad(run, k) if run.A[k].holding else None, "F", round(float(np.linalg.norm(run.finger_forces(k)[1])),2))
    print("km", KB.knot_metrics(run))
    for i in list(range(60, 130, 6)) + list(range(130, 420, 15)) + list(range(420, 640, 20)):
        if i < len(L): print(i, L[i].round(1).tolist())
