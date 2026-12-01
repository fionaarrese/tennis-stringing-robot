import os, sys, math, numpy as np, mujoco
os.environ.setdefault("KDO_LEAD", "100")
import kdo_core as O
import kdo_run as R
C = O.C
tag, ck = sys.argv[1], sys.argv[2]
pl = R.placement(); run = R.make_run(tag, pl); run.load(ck, tag=tag)
m, d = run.m, run.d
mujoco.mj_forward(m, d)
f6 = np.zeros(6); rows = []
for i in range(d.ncon):
    c = d.contact[i]; n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
    if not any(s in n1 + n2 for s in ("tail", "anchor")): continue
    mujoco.mj_contactForce(m, d, i, f6)
    rows.append((round(float(f6[0]), 2), n1, n2, np.round(run.F.local(c.pos)[0] * 1000, 1).tolist()))
for r in sorted(rows, reverse=True)[:14]: print(r)
print("guide fingers", run.finger_forces(2)[0], "P1", run.finger_forces(1)[0])
print("tail pts local (every 10th, first 60):"); tl = run.F.local(run.tail()) * 1000
for k in range(0, 80, 5): print(k, np.round(tl[k], 1))
