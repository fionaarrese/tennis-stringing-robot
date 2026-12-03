r"""kbg_reach.py - read-only: which Panda can place a planner-feasible pad pose around the knot region (role-swap study)."""
import sys, json, numpy as np
import kbo_core as B, ksho_core as S, kbc_probe as KP
K, C = S.K, S.C
C.CK = K.CK = S.M.CK = S.CK
geo = B.install(HOOK_U=-0.265); run, _ = S.make_run("_gr"); K.park_arms(run); KP.setup(run, geo)
g = run.G
K.load(run, S.CK / f"{sys.argv[1]}.pkl")
res = {}
for k in (1, 2):
    row = {}
    for U in (-60, -30, 0, 30, 60, 100, 150):
        for W in (15, 40, 70):
            p = g.world(np.array([[U, 0, W]]) * 1e-3)[0]
            n = 0
            for sd in (g.u, g.w, g.v):
                try:
                    ps = run.P.poses(k, p, sd, C.OPEN, step=30, nmax=1, tail_ok=True)
                    n += len(ps[0]) if isinstance(ps, tuple) else len(ps)
                except Exception as e:
                    pass
            row[f"{U},{W}"] = n
    res[k] = row
    print(k, row, flush=True)
