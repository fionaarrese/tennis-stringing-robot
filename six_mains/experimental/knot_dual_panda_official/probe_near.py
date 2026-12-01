import sys; sys.path.insert(0, r"../knot_dual_panda")
import numpy as np, mujoco
import kdp_core as C
KS = C.KS
m = KS.scene_fc.build_spec(with_string=False).compile(); d = mujoco.MjData(m); d.qpos[:] = m.key_qpos[0]; mujoco.mj_forward(m, d)
ft = np.zeros(6)
for h in sys.argv[1:]:
    w = KS.scene_fc.hole_world(h)["entry"]
    # use a tiny sphere probe: geom distance via point -> approximate with mj_geomDistance on a temp? use rbound filter + aabb
    print("==", h, np.round(w, 4))
    rows = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] | m.geom_conaffinity[g]): continue
        r = m.body(m.body_rootid[m.geom_bodyid[g]]).name
        if r == "link0": continue
        dist = np.linalg.norm(d.geom_xpos[g] - w) - m.geom_rbound[g]
        if dist < 0.12:
            rows.append((dist, m.body(m.geom_bodyid[g]).name, m.geom(g).name, mujoco.mjtGeom(m.geom_type[g]).name[8:], np.round(d.geom_xpos[g], 3), np.round(m.geom_size[g], 3)))
    from collections import Counter
    agg = {}
    for r in rows:
        k = r[1]
        agg.setdefault(k, []).append(r)
    for k, rs in sorted(agg.items(), key=lambda kv: min(x[0] for x in kv[1])):
        r0 = min(rs, key=lambda x: x[0])
        print(f"  {k:26s} n={len(rs):4d} nearest(bound) {r0[0]*1000:6.1f} mm {r0[2]:22s} {r0[3]:8s} pos {r0[4]} size {r0[5]}")
