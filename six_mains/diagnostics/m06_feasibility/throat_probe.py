r"""throat_probe.py - PLANNER ONLY (mj_step disabled; reads a checkpoint; writes only throat_probe.json here).
Why is there no grasp 40-90 mm outside M06-throat (m06_access.py)? For points on M06-throat's outward axis and for
hand rolls about the string: the IK error, else the first collision the planner reports (racket / TF7000 / clamp),
plus what lies on the axis (ray) and the hole geometry of M05/M06/M07-throat.
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\throat_probe.py
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F  # noqa: E402,F401  (disables mj_step)
import nhf_test as N  # noqa: E402
import reserve_loop as RL  # noqa: E402
from nhf_test import OPEN  # noqa: E402
from loop_access import load  # noqa: E402

ck = sys.argv[1] if len(sys.argv) > 1 else "nhf_takeup/after_M07_partially_seated"
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / f"{ck}.pkl")
run.S.active = "A"
S, P = run.S, run.P
m, d = S.model, S.data
mujoco.mj_forward(m, d)
out = {"checkpoint": ck, "holes": {}}
for n in ("M05-throat", "M06-throat", "M07-throat", "M08-throat", "M06-head"):
    h = run._rl_h(n)
    out["holes"][n] = {"entry_mm": np.round(h["entry"] * 1000, 1).tolist(), "exit_mm": np.round(h["exit"] * 1000, 1).tolist(),
                       "dir": np.round(h["dir"], 3).tolist()}
h = run._rl_h("M06-throat")
t = -np.asarray(h["dir"])
gid = np.array([-1], dtype=np.int32)
rays = []
for off in (np.zeros(3), np.array([0, 0, 0.003]), np.array([0, 0, -0.003])):
    hit = mujoco.mj_ray(m, d, h["entry"] + t * 1e-3 + off, t, None, 1, -1, gid)
    rays.append({"offset_mm": (off * 1000).tolist(), "hit_mm": round(hit * 1000, 1) if hit >= 0 else None,
                 "geom": (m.body(m.geom_bodyid[gid[0]]).name + "/" + (m.geom(gid[0]).name or "")) if gid[0] >= 0 else None})
out["ray_out_of_M06_throat_along_axis"] = rays
q0 = S.q_cmd.copy()
rows = []
for s in (8, 12, 16, 20, 30, 40, 60, 90, 120, 150):
    g = h["entry"] + t * s / 1000
    row = {"out_mm": s, "rolls": {}}
    for roll in RL.RL_ROLLS:
        rot, n = run._rl_rot(t, roll)
        run._rl_place(lambda s_: False)
        best = None
        for seed in [q0] + list(P.arm.seeds):
            q, pe, ae = P.arm.solve(seed, g, rot, iters=400)
            if not P.arm.good(pe, ae):
                best = best or f"IK err {pe * 1000:.1f} mm / {np.degrees(ae):.1f} deg"
                continue
            hit = P.collision(q, OPEN)
            if hit is None:
                best = "ok"
                break
            best = f"collision: {hit}"
        row["rolls"][roll] = best
        row.setdefault("approach_n", {})[roll] = np.round(n, 2).tolist()
    rows.append(row)
    print(s, json.dumps(row["rolls"]), flush=True)
out["axis_poses"] = rows
(HERE / "throat_probe.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps({k: out[k] for k in ("holes", "ray_out_of_M06_throat_along_axis")}, indent=1))
