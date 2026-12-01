r"""straight_span_check.py - PLANNER ONLY. Longest STRAIGHT free string from M05-throat's entry along each direction in
the channel's entry cone (a cantilever held by the fingers is straight until the channel guides the tip), before the
string itself (real radius 0.625 mm) would touch the racket; from 3 mm out (inside the mouth it is the channel)."""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
for p in (HERE.parents[1], HERE.parent / "m07_feasibility", HERE.parent / "next_hole_first", HERE):
    sys.path.insert(0, str(p))
if len(sys.argv) < 2:
    sys.argv.append("m06_long")
import single_stroke_plan as SP
from m07_feasibility import unit
mj, P, m = SP.mj, SP.P, SP.P.model
RAC = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("racket_col") and (m.geom_contype[g] | m.geom_conaffinity[g])]
PROBE = int(P.caps[-1]); RP = float(m.geom_size[PROBE][0])
cd = P.cdata; cd.qpos[:] = P.template
ft = np.zeros(6)
def clear(a, b):
    m.geom_pos[PROBE] = (a + b) / 2
    q = np.zeros(4); mj.mju_quatZ2Vec(q, unit(b - a)); m.geom_quat[PROBE] = q
    m.geom_size[PROBE][1] = np.linalg.norm(b - a) / 2
    mj.mj_kinematics(m, cd)
    best, who = 0.05, None
    for g in RAC:
        if np.linalg.norm(cd.geom_xpos[g] - cd.geom_xpos[PROBE]) - m.geom_rbound[g] - m.geom_rbound[PROBE] > best:
            continue
        v = mj.mj_geomDistance(m, cd, PROBE, g, best, ft)
        if v < best:
            best, who = v, m.geom(g).name
    return (best + RP - 0.000625) * 1000, who
size0 = m.geom_size[PROBE].copy()
out = []
for yaw in range(-12, 13, 2):
    for pitch in (-10, -6, -3, 0, 3, 6, 10):
        u = SP.M6.rot_dir(SP.ax_out, yaw, pitch)
        ang = math.degrees(math.acos(np.clip(u @ SP.ax_out, -1, 1)))
        band = (4.0 - 1.25) - 12.7 * math.tan(math.radians(ang))
        if band < 0.3:
            continue
        free, hitw = None, None
        for s in np.arange(4.0, 120.1, 1.0):
            c, w = clear(SP.E5 + u * (s - 1) / 1000, SP.E5 + u * s / 1000)
            if c < 0.0:
                free, hitw = s - 1, w
                break
        out.append({"yaw": yaw, "pitch": pitch, "angle_deg": round(ang, 1), "aim_band_mm": round(band, 2),
                    "straight_free_span_mm": free if free is not None else ">120", "hits": hitw})
        print(json.dumps(out[-1]), flush=True)
m.geom_size[PROBE] = size0
(HERE / f"straight_span_check_{SP.CKD}.json").write_text(json.dumps(out, indent=1))
