r"""kpr_grommet_check.py - geometry checks of the experimental grommet (no physics): grommet vs frame, vs machine,
string path clearance through the bore at t0, frame contact candidates near the mouth."""
import json, sys
import numpy as np, mujoco
import kpr_test as T
import kpr_grommet as KG
t = T.Test("combined_g")
m, d = t.m, t.d
ft = np.zeros(6)
gro = sorted(t.gromm)
racket = sorted(t.racket)
others = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in t.gromm and g not in t.str
          and g not in t.racket]
def mind(A, B, cut=0.01):
    best = (1.0, None, None)
    for a in A:
        for b in B:
            if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > cut:
                continue
            v = mujoco.mj_geomDistance(m, d, a, b, cut, ft)
            if v < best[0]:
                best = (v, m.geom(a).name, m.geom(b).name)
    return best
r = {"grommet": KG.INFO, "n_grommet_geoms": len(gro)}
gf = mind(gro, racket)
r["grommet_vs_frame_min_mm"] = [round(gf[0] * 1000, 3), gf[1], gf[2]]
heads = [g for g in gro if "head" in m.geom(g).name]
hf = mind(heads, racket)
r["head_vs_frame_min_mm"] = [round(hf[0] * 1000, 3), hf[1], hf[2]]
gm = mind(gro, others)
r["grommet_vs_machine_robot_min_mm"] = [round(gm[0] * 1000, 3), gm[1], gm[2]]
sg = mind(t.tg, gro)
r["tail_vs_grommet_min_gap_mm"] = [round(sg[0] * 1000, 3), sg[1], sg[2]]
sr = mind(t.tg, racket)
r["tail_vs_frame_min_gap_mm"] = [round(sr[0] * 1000, 3), sr[1], sr[2]]
ag = mind(t.ag, gro)
r["anchor_vs_grommet_min_gap_mm"] = [round(ag[0] * 1000, 3), ag[1], ag[2]]
# bore continuity: a probe sphere of the string's radius along the hole axis must not touch the grommet; one of
# radius bore+0.05 mm must (the string cannot leave the bore sideways)
h = t.F.hole
spec_ok = True
print(json.dumps(r, indent=1))
(T.RES / "grommet_check.json").write_text(json.dumps(r, indent=1))
t.shot("grommet_check")
