import os, sys, pickle, numpy as np, mujoco
os.environ.setdefault("KDO_LEAD", "130")
import kdo_core as O, kdo_run as R
C = O.C
pl = R.placement(); run = R.make_run("_pt", pl)
st = pickle.load(open(C.CK / sys.argv[1], "rb"))
print(len(st), "states; first", type(st[0]), len(st[0]))
last = None
for i, s in enumerate(st):
    t, q, lab = s[0], s[1], s[-1]
    run.d.qpos[:] = q; mujoco.mj_kinematics(run.m, run.d)
    tl = run.F.local(run.tail()) * 1000
    idx = [k for k in range(len(tl) - 1) if tl[k, 1] >= 0 > tl[k + 1, 1]]
    u = None
    if idx:
        k = idx[-1]; a = tl[k, 1] / (tl[k, 1] - tl[k + 1, 1]); u = round(float(tl[k, 0] + (tl[k + 1, 0] - tl[k, 0]) * a), 1)
    key = (lab.split(":")[0][:40], u)
    if lab != last or i % 30 == 0:
        print(f"{t:7.2f} {u} {lab[:70]}")
        last = lab
