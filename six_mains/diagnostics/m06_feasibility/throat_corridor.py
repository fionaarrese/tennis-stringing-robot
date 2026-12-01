r"""throat_corridor.py - PLANNER ONLY (no physics; reads a checkpoint; writes throat_corridor.json here).
Free distance (mm) from the outer entries of M05-/M06-/M07-throat to the first solid (racket, TF7000, clamps) along
directions = the hole's outward axis turned `yaw` in the string plane (+ = toward +x, i.e. toward M07) and raised
`elev` out of the string plane (+ = up, +z). Rays start 1 mm outside the entry, 3 rays (centre and +-0.6 mm in z).
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\throat_corridor.py
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F  # noqa: E402,F401
import nhf_test as N  # noqa: E402
from loop_access import load  # noqa: E402

ck = sys.argv[1] if len(sys.argv) > 1 else "nhf_takeup/after_M07_partially_seated"
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / f"{ck}.pkl")
S = run.S
m, d = S.model, S.data
mujoco.mj_forward(m, d)
robot = set(S.robot)
string_bodies = {m.geom_bodyid[m.geom(f"string_g{i}").id] for i in range(S.n)}
# geom group mask: rays hit everything; we skip string and robot hits by re-casting past them
gid = np.array([-1], dtype=np.int32)


def free(p, u, maxd=0.3):
    s = 0.0
    while s < maxd:
        h = mujoco.mj_ray(m, d, p + u * s, u, None, 1, -1, gid)
        if h < 0:
            return maxd, None
        b = m.geom_bodyid[gid[0]]
        if b in string_bodies or b in robot:
            s += h + 0.0005
            continue
        return s + h, m.body(b).name + "/" + (m.geom(gid[0]).name or "")
    return maxd, None


out = {"checkpoint": ck}
for hole in ("M05-throat", "M06-throat", "M07-throat"):
    h = run._rl_h(hole)
    t = -np.asarray(h["dir"])
    side = np.array([1.0, 0, 0])
    side = side - (side @ t) * t
    side /= np.linalg.norm(side)
    z = np.cross(t, side)
    if z[2] < 0:
        z = -z
    tab = {}
    for elev in (-75, -60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60, 75, 90):
        row = {}
        for yaw in (-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60):
            a, e = math.radians(yaw), math.radians(elev)
            u = (t * math.cos(a) + side * math.sin(a)) * math.cos(e) + z * math.sin(e)
            ds = [free(h["entry"] + t * 0.001 + z * dz, u) for dz in (0.0, 0.0006, -0.0006)]
            dm = min(ds, key=lambda x: x[0])
            row[yaw] = [round(dm[0] * 1000, 1), dm[1]]
        tab[elev] = row
    out[hole] = tab
    print(hole, "free mm (rows elev, cols yaw -60..60):")
    for e, row in tab.items():
        print(f"  {e:+4d}", " ".join(f"{v[0]:6.1f}" for v in row.values()))
(HERE / "throat_corridor.json").write_text(json.dumps(out, indent=1))
