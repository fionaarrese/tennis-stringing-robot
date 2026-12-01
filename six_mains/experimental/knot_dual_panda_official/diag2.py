import os, sys, numpy as np, mujoco
os.environ.setdefault("KDO_LEAD", "100")
import kdo_core as O, kdo_run as R
C = O.C
tag, ck = sys.argv[1], sys.argv[2]
pl = R.placement(); run = R.make_run(tag, pl); run.load(ck, tag=tag)
m, d, F = run.m, run.d, run.F
mujoco.mj_forward(m, d)
loc = lambda x: np.round(F.local(x)[0] * 1000, 1)
A = run.A[2]
print("P2 pad", loc(run.pad(2)), "hand x(string)", np.round(F.local(F.O + A.R[:, 0])[0], 2), "z(approach)", np.round(F.local(F.O + A.R[:, 2])[0], 2))
print("P1 pad", loc(run.pad(1)))
tl = F.local(run.tail()) * 1000
for g in sorted(A.fset):
    p = d.geom_xpos[g]
    dd = np.linalg.norm(run.tail() - p, axis=1); i = int(np.argmin(dd))
    if dd[i] < 0.02: print(m.geom(g).name, "nearest tail piece", i, "dist", round(dd[i]*1000, 1), "at", np.round(tl[i], 1))
f6 = np.zeros(6)
for i in range(d.ncon):
    c = d.contact[i]; n = m.geom(c.geom1).name + "|" + m.geom(c.geom2).name
    if "p2_" in n and "tail" in n:
        mujoco.mj_contactForce(m, d, i, f6); print("contact", n, round(f6[0], 3), loc(c.pos))
print("tail every 5:"); [print(k, np.round(tl[k], 1)) for k in range(0, 200, 8)]
