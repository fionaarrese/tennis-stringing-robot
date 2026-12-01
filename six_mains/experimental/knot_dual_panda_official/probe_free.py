import sys; sys.path.insert(0, r"../knot_dual_panda")
import numpy as np, mujoco
import kdp_core as C
KS = C.KS
spec = KS.scene_fc.build_spec(with_string=False)
b = spec.worldbody.add_body(name="probe", mocap=True, pos=[0, 0, 3])
b.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0], contype=0, conaffinity=0)
m = spec.compile(); d = mujoco.MjData(m); d.qpos[:] = m.key_qpos[0]; mujoco.mj_forward(m, d)
pg = m.geom("probe").id; ft = np.zeros(6)
sol = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and m.body(m.body_rootid[m.geom_bodyid[g]]).name not in ("link0",) and m.geom(g).name != "floor"]
def clr(p):
    d.mocap_pos[0] = p; mujoco.mj_kinematics(m, d)
    best, who = 0.2, ""
    for g in sol:
        if np.linalg.norm(d.geom_xpos[g] - p) - m.geom_rbound[g] > 0.2: continue
        x = mujoco.mj_geomDistance(m, d, pg, g, 0.2, ft)
        if x < best: best, who = x, m.geom(g).name
    return (best + 0.03) * 1000, who
for name in sys.argv[1:]:
    h = KS.scene_fc.hole_world(name); e = h["entry"]; out = -h["dir"]; out[2] = 0; out /= np.linalg.norm(out)
    print("==", name, "outward", np.round(out, 3))
    for dz in (0.03, 0.0, -0.03, -0.06, -0.10, -0.15):
        row = []
        for dist in (0.01, 0.03, 0.06, 0.10):
            c, w = clr(e + out * dist + np.array([0, 0, dz]))
            row.append(f"{c:5.0f}{w[:14]:>15s}")
        print(f" dz {dz*1000:5.0f} |" + "|".join(row))
