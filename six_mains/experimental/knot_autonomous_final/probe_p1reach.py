"""probe_p1reach.py - PLANNER ONLY. From _a1 after_H5r (Panda 1 holds the tip below the frame, Panda 2 clear): how far can
Panda 1's pad move in a straight line (continuous IK + no robot-solid / robot-robot collision, string ignored, grip
orientation kept or turned to the pull) for pull directions in the V-W plane (+-U tilt)? Tray per kaf_tray (KAF_TRAY)."""
import json, os, sys
import numpy as np
import kaf_tray
import kaf_run
import kdo_run as R
C = R.C
pl = R.placement()
run = R.make_run("_probe", pl)
run.load("after_H5r", tag="_a1")
run.sync_planner()
P, F = run.P, run.F
P.tail_check = "ignore"
q0 = run.A[1].q_cmd.copy()
p0, R0 = P.arm[1].fk(q0)
loc = lambda x: np.round(F.local(np.atleast_2d(x))[0] * 1000, 1).tolist()
rows = []
for u in (0.0, -0.4, 0.4):
    for ang in range(-90, 91, 15):          # 0 = +W (straight out of the frame), -90 = -V (down)
        a = np.radians(ang)
        dl = np.array([u, np.sin(a), np.cos(a)])
        d = C.unit(run.L(C.UA + dl[0] * 10, dl[1] * 10, dl[2] * 10) - run.L(C.UA, 0, 0))
        best = (0, None)
        for Rt in (R0, C.held_R(d, R0)):
            q, qs, h = P.move(1, q0, p0, p0 + d * 0.30, R0, Rt, C.CLOSED_PLAN, step_mm=5)
            dist = (len(qs) - 1) / max(1, int(np.ceil(300 / 5))) * 300
            if dist > best[0]:
                best = (dist, h)
        rows.append({"u": u, "deg_from_W_toward_V": ang, "max_mm": round(best[0]), "stop": best[1]})
        print(rows[-1], flush=True)
out = {"tray": kaf_tray.INFO, "p1_pad_local": loc(p0), "rows": rows}
(C.RES / f"p1reach_{kaf_tray.MODE}.json").write_text(json.dumps(out, indent=1, default=str))
