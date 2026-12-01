import sys; sys.path.insert(0, r"../knot_dual_panda")
import numpy as np, mujoco
import kdp_core as C
m = C.KS.scene_fc.build_spec(with_string=False).compile(); d = mujoco.MjData(m); d.qpos[:] = m.key_qpos[0]; mujoco.mj_forward(m, d)
for g in range(m.ngeom):
    n = m.geom(g).name
    if any(k in n for k in ("post", "pad", "fc_tray", "arm_", "guide")) and (m.geom_contype[g] | m.geom_conaffinity[g]):
        R = d.geom_xmat[g].reshape(3,3)
        print(f"{n:26s} {mujoco.mjtGeom(m.geom_type[g]).name[8:]:9s} pos {np.round(d.geom_xpos[g],3)} size {np.round(m.geom_size[g],3)} zaxis {np.round(R[:,2],2)}")
print("turntable/qpos machine:", [ (m.joint(j).name, round(float(d.qpos[m.jnt_qposadr[j]]),3)) for j in range(m.njnt) if m.body(m.jnt_bodyid[j]).name.startswith(("tf7000","racket"))][:12])
