r"""release_piece.py - ANALYSIS ONLY. The released piece (string near the pad) in the hand frame and finger contacts.
args: frames.npz t0 t1 dt"""
import json, sys
from pathlib import Path
import mujoco, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa
import nhf_test as N  # noqa
from loop_access import load  # noqa
f, t0, t1, dt = sys.argv[1], *map(float, sys.argv[2:5])
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, N.OUT / "after_T01.pkl"); run.S.active = "A"
S = run.S; m, d = S.model, S.data
z = np.load(f); Q, T = z["qpos"], z["t"]
sgs = {m.geom(f"string_g{i}").id: i for i in range(S.n)}
fb = {b: m.body(b).name for b in S.robot}
ff = np.zeros(6)
for tt in np.arange(t0, t1 + 1e-9, dt):
    k = int(np.clip(np.searchsorted(T, tt), 0, len(T) - 1))
    d.qpos[:] = Q[k]; mujoco.mj_forward(m, d)
    pts, aA = run._rl_arcs(); pad = S.pad(); R = d.site_xmat[S.arm.site].reshape(3, 3)
    ig = int(np.argmin(np.linalg.norm(pts - pad, axis=1)))
    loc = R.T @ (pts[ig] - pad)
    # tangent of the string there, in the hand frame
    tg = R.T @ (pts[min(ig + 2, len(pts) - 1)] - pts[max(ig - 2, 0)]); tg /= np.linalg.norm(tg)
    con = []
    for c in d.contact[:d.ncon]:
        g1, g2 = c.geom1, c.geom2
        for a, b in ((g1, g2), (g2, g1)):
            if a in sgs and m.geom_bodyid[b] in S.robot:
                i = [j for j in range(d.ncon) if d.contact[j].geom1 == c.geom1 and d.contact[j].geom2 == c.geom2][0]
                mujoco.mj_contactForce(m, d, i, ff)
                nrm = R.T @ c.frame[:3]
                con.append([sgs[a], m.geom(b).name, round(float(ff[0]), 3), np.round(R.T @ (c.pos - pad) * 1000, 1).tolist(),
                            np.round(nrm, 2).tolist()])
    print(json.dumps({"t": round(float(T[k]), 2), "pad_mm": np.round(pad*1000,1).tolist(), "y_hand": np.round(R[:,1],2).tolist(), "fingers_mm": round(float(np.mean(d.qpos[S.arm.fadr])) * 1000, 2),
                      "piece_in_hand_mm": np.round(loc * 1000, 1).tolist(), "string_dir_in_hand": np.round(tg, 2).tolist(),
                      "contacts[piece, geom, N, pos_hand_mm, normal_hand]": con[:6]}), flush=True)
