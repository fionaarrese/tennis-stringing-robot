import os, sys, numpy as np, mujoco
os.environ.setdefault("KDO_LEAD", "130")
import kdo_core as O, kdo_run as R
C = O.C
tag, ck = sys.argv[1], sys.argv[2]
pl = R.placement(); run = R.make_run(tag, pl); run.load(ck, tag=tag)
m, d, F = run.m, run.d, run.F
mujoco.mj_forward(m, d)
loc = lambda x: np.round(F.local(np.atleast_2d(x))[0] * 1000, 1)
print("UA", C.UA, "P2 pad", loc(run.pad(2)), "P1 pad", loc(run.pad(1)))
print("hole entry", loc(F.hole["entry"]), "exit", loc(F.hole["exit"]), "h0", loc(F.h0["entry"]), "h1", loc(F.h1["entry"]))
s_m = run.arc_at_point(F.hole["entry"]); s_p = run.arc_at_point(run.L(C.UA, 0, -1.65)); s_1 = run.arc_at_pad(1); tot = run.total_arc()
print("arc mouth", round(s_m*1000,1), "passage", round(s_p*1000,1), "P1 pad", round(s_1*1000,1), "total", round(tot*1000,1), "S", round((s_p-s_m)*1000,1))
for s in np.arange(s_m - 0.01, s_p + 0.03, 0.015):
    g, sd = run.point_at_arc(s)
    print(f"arc {(s-s_m)*1000:6.1f}", loc(g), np.round(F.local(F.O+sd)[0], 2))
print("status", run.status("probe", quiet=True))
