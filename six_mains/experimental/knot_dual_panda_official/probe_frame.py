import os, numpy as np, mujoco
os.environ.setdefault("KDO_LEAD", "130")
import kdo_core as O, kdo_run as R
C = O.C
pl = R.placement(); run = R.make_run("_probe", pl)
m, d, F = run.m, run.d, run.F
mujoco.mj_forward(m, d)
# sample a grid of points in local (U, W) at several V; find the frame surface by mj point probes using a small sphere geom distance
pts = {}
ft = np.zeros(6)
rk = sorted(run.racket | run.gromm)
xs = []
for g in rk:
    l = F.local(d.geom_xpos[g][None])[0] * 1000
    if -40 < l[0] < 90 and -40 < l[1] < 40 and -60 < l[2] < 20:
        xs.append((g, l, m.geom_rbound[g] * 1000))
print(len(xs), "racket/grommet geoms near")
# extremes: per U band, max V (top) and max W (outer wall) of geom centres +- bound
for u0 in range(-30, 90, 10):
    sel = [x for x in xs if u0 <= x[1][0] < u0 + 10]
    if not sel: continue
    top = max(x[1][1] + x[2] for x in sel); out = max(x[1][2] + x[2] for x in sel); inn = min(x[1][2] - x[2] for x in sel)
    print(f"U {u0:4d}..{u0+10:3d}: n {len(sel):3d}  top V {top:6.1f}  outer W {out:6.1f}  inner W {inn:6.1f}")
