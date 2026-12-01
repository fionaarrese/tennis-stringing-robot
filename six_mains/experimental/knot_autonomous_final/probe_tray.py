"""probe_tray.py - read-only: the fc_* bodies in the corrected experimental dual scene, their geoms, parents and
world boxes; relation to the 5H site and the Panda bases."""
import json, sys
from pathlib import Path
import numpy as np, mujoco
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "knot_final_assisted"))
import kfa_core as K
s = K.KS.scene_fc.build_spec(with_string=False)
m = s.compile(); d = mujoco.MjData(m); d.qpos[:] = m.key_qpos[0]; mujoco.mj_forward(m, d)
F = K.Frame()
out = {"site_O": np.round(F.O, 4).tolist(), "w": np.round(F.w, 3).tolist(), "bodies": {}}
for b in range(m.nbody):
    n = m.body(b).name
    if not n.startswith("fc_"): continue
    gs = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b: continue
        gs.append({"name": m.geom(g).name, "pos": np.round(d.geom_xpos[g], 4).tolist(), "size": np.round(m.geom_size[g], 4).tolist(),
                   "contype": int(m.geom_contype[g]), "conaff": int(m.geom_conaffinity[g])})
    out["bodies"][n] = {"parent": m.body(m.body_parentid[b]).name, "joints": int(m.body_jntnum[b]), "geoms": gs}
for x in s.excludes: out.setdefault("excludes", []).append([x.bodyname1, x.bodyname2])
for e in s.equalities: out.setdefault("eq", []).append([e.name, e.name1, e.name2])
print(json.dumps(out, indent=1))
