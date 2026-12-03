r"""kbg_contacts.py - read-only: which string pieces do each Panda's fingers actually touch (contact forces)."""
import sys, mujoco, numpy as np
import kbo_core as B, ksho_core as S, kbc_probe as KP
K, C = S.K, S.C
C.CK = K.CK = S.M.CK = S.CK
geo = B.install(HOOK_U=-0.265); run, _ = S.make_run("_gk"); K.park_arms(run); KP.setup(run, geo)
f6 = np.zeros(6)
for ck in sys.argv[1:]:
    K.load(run, S.CK / f"{ck}.pkl"); mujoco.mj_forward(run.m, run.d)
    out = {}
    for ci in range(run.d.ncon):
        c = run.d.contact[ci]
        for k, A in run.A.items():
            r = c.geom1 if c.geom1 in A.geoms else (c.geom2 if c.geom2 in A.geoms else None)
            if r is None: continue
            o = c.geom2 if r == c.geom1 else c.geom1
            if o not in run.str: continue
            mujoco.mj_contactForce(run.m, run.d, ci, f6)
            nm = mujoco.mj_id2name(run.m, mujoco.mjtObj.mjOBJ_GEOM, o)
            out.setdefault(k, []).append((nm, mujoco.mj_id2name(run.m, mujoco.mjtObj.mjOBJ_GEOM, r), round(float(f6[0]), 2)))
    print(ck, {k: sorted(v) for k, v in out.items()})
