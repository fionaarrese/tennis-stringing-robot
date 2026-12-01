import math, numpy as np, mujoco
import kdo_core as O
C = O.C
O.P1_BASE.update(base=(0.55, -0.2), yaw=math.radians(160), bz=0.495)
F = C.KS.Frame()
pts = C.tail_points(F, lead=90, tip_v=8)
run = C.DualRun(pts, "_chk", (-0.55, -0.4), 0.5, bz2=0.85)
print("grommet", C.KG.INFO)
print("hole_true", np.round(F.hole_true["entry"], 4), "tail hole", np.round(F.hole["entry"], 4), "anchor h0", np.round(F.h0["entry"], 4))
m, d = run.m, run.d
mujoco.mj_forward(m, d)
worst = []
for c in d.contact[:d.ncon]:
    n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
    if any(s in n1 + n2 for s in ("tail", "anchor")):
        worst.append((round(-c.dist * 1000, 3), n1, n2))
print("initial string contacts (overlap mm):", sorted(worst, reverse=True)[:6])
PARK = np.array([0.0, -0.6, 0.0, -2.6, 0.0, 2.0, 0.78])
for a in run.A.values():
    d.qpos[a.qadr] = PARK; a.q_cmd = PARK.copy()
mujoco.mj_forward(m, d)
try:
    run.wait(0.3, "settle")
    print("settled OK", run.status("settle", quiet=True))
except Exception as e:
    print("STOP", e)
print("mon", {k: v for k, v in run.mon.items() if "overlap" in k or "force" in k})
