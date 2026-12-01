r"""post_contact.py - PLANNER ONLY: string contacts with tf7000_post_head_L / _R (distance < 0 = overlap) at checkpoints."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first"):
    sys.path.insert(0, str(p))
import m07_feasibility as F
import m06_test as M6
from loop_access import load
mj = F.mujoco
run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
for ck in sys.argv[1:]:
    load(run, SIX / "checkpoints" / ck)
    S = run.S; m, d = S.model, S.data
    mj.mj_forward(m, d)
    posts = [m.geom(n).id for n in ("tf7000_post_head_L", "tf7000_post_head_R")]
    rows = []
    ft = np.zeros(6)
    for g in sorted(S.string_geoms):
        for pg in posts:
            v = mj.mj_geomDistance(m, d, g, pg, 0.003, ft)
            if v < 0.003:
                rows.append((m.geom(g).name, m.geom(pg).name, round(v * 1000, 3)))
    gp = m.geom(posts[0])
    print(ck, "post_head_L type", int(gp.type[0]), "size_mm", np.round(gp.size * 1000, 1).tolist(), "pos_mm", np.round(d.geom_xpos[posts[0]] * 1000, 1).tolist(),
          "contacts(<3mm):", sorted(rows, key=lambda r: r[2])[:6])
