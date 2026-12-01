import sys; sys.path.insert(0, r"../knot_dual_panda")
import numpy as np, mujoco
import kdp_core as C
m = C.KS.scene_fc.build_spec(with_string=False).compile(); d = mujoco.MjData(m); d.qpos[:] = m.key_qpos[0]; mujoco.mj_forward(m, d)
for b in range(m.nbody):
    if m.body(b).name in ("robot_pedestal", "link0") or m.body_rootid[b] == m.body("robot_pedestal").id:
        print("body", m.body(b).name, "parent", m.body(m.body_parentid[b]).name, "pos", m.body_pos[b], "quat", m.body_quat[b])
for g in range(m.ngeom):
    if m.body_rootid[m.geom_bodyid[g]] == m.body("robot_pedestal").id:
        print(" geom", m.geom(g).name, mujoco.mjtGeom(m.geom_type[g]).name, np.round(d.geom_xpos[g],3), m.geom_size[g], m.geom_contype[g], m.geom_conaffinity[g])
print("excludes with pedestal:", [ (m.body(m.exclude_signature[i] >> 16).name, m.body(m.exclude_signature[i] & 0xFFFF).name) for i in range(m.nexclude)])
