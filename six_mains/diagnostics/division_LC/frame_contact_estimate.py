"""Run _stepL_A5, L7: where/when was the 35.6 N string-on-racket-frame contact? The recording holds positions only, so
this is a static estimate (mj_forward with qvel = 0: penetration-driven contact force, no damping). Recording only."""
import sys, json, numpy as np, mujoco
sys.path.insert(0, r"C:\Users\farre\tennis-stringing-robot\research_videos\research_progress_nov2026")
import progress_lib as L
from progress_lib import m, d
L.RECS["A5"] = ("six_recording_stepL_A5.npz", "run _stepL_A5")
Q, T = L.rec("A5")
rack = np.array([m.body(m.geom_bodyid[g]).name.startswith("racket") or m.geom(g).name.startswith("racket") for g in range(m.ngeom)])
sg = set(int(g) for g in L.SG) if hasattr(L, "SG") else None
out = []
f6 = np.zeros(6)
for k in range(len(T)):
    if T[k] > 529.9: break
    d.qpos[:] = Q[k]; d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    best = (0.0, None, None)
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = c.geom1, c.geom2
        if rack[g1] == rack[g2]: continue
        other = g2 if rack[g1] else g1
        if sg is not None and other not in sg: continue
        mujoco.mj_contactForce(m, d, i, f6)
        if f6[0] > best[0]:
            best = (float(f6[0]), m.geom(g1 if rack[g1] else g2).name, round(-c.dist * 1000, 3))
    out.append((round(float(T[k]), 3), *best))
out.sort(key=lambda r: -r[1])
print("top static estimates (t, N, racket geom, overlap mm):")
for r in out[:8]: print(" ", r)
json.dump(out[:50], open(__file__.replace(".py", ".json"), "w"))
