import json, numpy as np
import kfa_core as K
run, pl = K.make_run("_park")
K.park_arms(run)
C = K.C
cands = {"home": run.P.arm[1].home, "park": K.PARK_Q,
         "park_up": np.array([0.0, -0.9, 0.0, -2.4, 0.0, 1.6, 0.78]), "home_up": np.array([0, -0.5, 0, -2.2, 0, 1.8, 0.78]),
         "fold_hi": np.array([0.0, -1.2, 0.0, -2.8, 0.0, 1.7, 0.78])}
out = {}
for k in (2,):
    for nm, q in cands.items():
        run.P.cfg = {1: (cands["fold_hi"], C.OPEN), 2: (cands["fold_hi"], C.OPEN)}
        h = run.P.collide(k, q, C.OPEN)
        out[f"P{k} {nm}"] = h
        print(k, nm, h, np.round(run.P.arm[k].fk(q)[0], 3), flush=True)
