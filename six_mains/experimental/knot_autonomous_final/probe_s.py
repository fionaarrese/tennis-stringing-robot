import sys, json, numpy as np, mujoco
import kaf_run  # noqa  (geometry + folders)
import kdo_run as R
K = kaf_run.K; C = K.C
pl = R.placement(); run = R.make_run("_probe", pl)
F = run.F; P0 = run.L(C.UA, 0, -1.65)
for nm in sys.argv[1:]:
    run.load(nm.split("|")[0], tag=nm.split("|")[1])
    mujoco.mj_forward(run.m, run.d)
    S = run.arc_at_point(P0) - run.arc_at_point(F.hole["entry"])
    L = F.local(run.tail()) * 1000
    nin = int(np.argmin(np.linalg.norm(run.tail() - F.hole["entry"], axis=1)))
    on_top = [np.round(p, 1).tolist() for p in L[nin:] if p[1] > 6 and p[2] < -2.5 and -10 < p[0] < 30][:5]
    print(nm, "S_mm", round(S * 1000, 1), "tail on frame top (U,V,W):", on_top, flush=True)
