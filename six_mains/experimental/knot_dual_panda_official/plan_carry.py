"""planner only: from a checkpoint where Panda 2 grips the passage-side leg, which carry end points / end orientations are
collision-free (robot-string ignored) and keep the strand off the frame box, and how close to the passage they get."""
import os, sys, itertools, numpy as np
os.environ.setdefault("KDO_LEAD", "130")
import kdo_core as O, kdo_run as R
import kdo_feed_plan as FP
C = O.C
pl = R.placement(); run = R.make_run("_pcr", pl); run.load(sys.argv[2], tag=sys.argv[1])
F, P = run.F, run.P
run.sync_planner(); P.tail_check = "ignore"
Rg = run.A[2].R; x = C.unit(Rg[:, 0]); p = run.K_pad(2)[0]
loc = lambda q: F.local(np.atleast_2d(q))[0] * 1000
P0l = loc(run.L(C.UA, 0, -1.65))
zl = [None] + [tuple(v) for v in itertools.product((-0.6, 0, 0.6), (-0.8, -0.4, 0, 0.4), (0.3, 0.8, -0.3))]
ok = []
for fin in itertools.product((-30, -15, -3), (15, 25, 40, 55), (8, 18, 30, 45)):
    for zz in zl:
        if zz is None: Rf = Rg
        else:
            z = F.world(np.array([zz], float))[0] - F.O; z = z - x * float(z @ x)
            if np.linalg.norm(z) < 0.3: continue
            Rf = C.rot(x, C.unit(z))
        q_, _, h = P.move(2, run.A[2].q_cmd, p, run.L(*fin), Rg, Rf, C.CLOSED_PLAN, step_mm=4)
        if h: continue
        bad = FP.frame_box_hit(FP.seg(np.array(fin, float), P0l)[:-3])
        d = float(np.linalg.norm(np.array(fin) - P0l))
        ok.append((round(d, 1), fin, zz, len(bad)))
        break
ok.sort()
print(len(ok), "feasible end points (dist to passage, end, approach, strand-on-frame points):")
for r in ok[:25]: print(r)
