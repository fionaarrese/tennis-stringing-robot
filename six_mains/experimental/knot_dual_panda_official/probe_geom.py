import sys; sys.path.insert(0, r"../knot_dual_panda")
import numpy as np, mujoco
import kdp_core as C
KS = C.KS
for h in ["C15-y","M04-head","M05-head","M12-head","M13-head","M14-head","M15-head","M03-throat","M14-throat","M13-throat","M15-throat","M16-head","M01-head"]:
    w = KS.scene_fc.hole_world(h)
    print(h, np.round(w["entry"],4), "dir", np.round(w["dir"],3))
m = KS.scene_fc.build_spec(with_string=False).compile(); d = mujoco.MjData(m); d.qpos[:] = m.key_qpos[0]; mujoco.mj_forward(m, d)
print("link0", d.xpos[m.body("link0").id], "racket", d.xpos[m.body("racket").id])
# bounding boxes of machine bodies near the racket
import collections
bb = collections.defaultdict(lambda: [np.full(3, 9.), np.full(3, -9.)])
for g in range(m.ngeom):
    if not (m.geom_contype[g] | m.geom_conaffinity[g]): continue
    b = m.body(m.body_rootid[m.geom_bodyid[g]]).name
    nm = m.body(m.geom_bodyid[g]).name
    key = nm if b != "link0" else "panda1"
    p, r = d.geom_xpos[g], m.geom_rbound[g]
    bb[key][0] = np.minimum(bb[key][0], p - r); bb[key][1] = np.maximum(bb[key][1], p + r)
for k, (a, b) in sorted(bb.items()):
    if k.startswith(("link", "finger", "hand", "left", "right")): continue
    print(f"{k:28s} min {np.round(a,3)} max {np.round(b,3)}")
