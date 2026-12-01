r"""guide_surface_check.py - PLANNER ONLY (no mj_step; reads m06_long/after_G5a; writes guide_surface_check_<ck>.json).
Can an EXISTING surface guide end A into M05-throat? A pushed string's leading free part (beyond its last support)
moves straight; a surface it touches can only steer it ALONG that surface (a compressed string pushed against a convex
edge bows away from it; it is guided only from the outside of a bend, i.e. by a surface it slides along). So a surface
guides the tip into the hole only if it runs alongside an entry line that lies in the channel's straight-pass cone,
close to the string (<= 1 mm real gap, so that it is touched and slid along) over a useful length, and ends at the mouth.
For every entry line in the cone (in plane and out of plane), this measures along the line, from 3 mm out (inside the
mouth it is the channel) to where it is blocked:
  - the real clearance from the string (0.625 mm radius) to every racket and TF7000 solid, and which one it is;
  - at the blocking solid: the incidence angle between the line and that surface (a head-on hit cannot guide).
Also the Tecnifibre supports' distance from the string plane at the entry.
"""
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
SOL = [g for g in range(m.ngeom) if ((m.geom(g).name or "").startswith("racket_col") or
       (m.body(m.geom_bodyid[g]).name.startswith("tf7000"))) and (m.geom_contype[g] | m.geom_conaffinity[g])]
PROBE = int(P.caps[-1]); RP = float(m.geom_size[PROBE][0]); RS = 0.000625
cd = P.cdata; cd.qpos[:] = P.template
ft = np.zeros(6)
size0 = m.geom_size[PROBE].copy()


def clear(a, b):
    m.geom_pos[PROBE] = (a + b) / 2
    q = np.zeros(4); mj.mju_quatZ2Vec(q, unit(b - a)); m.geom_quat[PROBE] = q
    m.geom_size[PROBE][1] = np.linalg.norm(b - a) / 2
    mj.mj_kinematics(m, cd)
    best, who, fr = 0.03, None, None
    for g in SOL:
        if np.linalg.norm(cd.geom_xpos[g] - cd.geom_xpos[PROBE]) - m.geom_rbound[g] - m.geom_rbound[PROBE] > best:
            continue
        f6 = np.zeros(6)
        v = mj.mj_geomDistance(m, cd, PROBE, g, best, f6)
        if v < best:
            best, who, fr = v, m.geom(g).name, f6.copy()
    return (best + RP - RS) * 1000, who, fr


E, ax = SP.E5, SP.ax_out
out = {"checkpoint": SP.CKD, "lines": []}
for yaw in range(-12, 13, 2):
    for pitch in (-10, -6, -3, 0, 3, 6, 10):
        u = SP.M6.rot_dir(ax, yaw, pitch)
        ang = math.degrees(math.acos(np.clip(u @ ax, -1, 1)))
        band = (4.0 - 1.25) - 12.7 * math.tan(math.radians(ang))
        if band < 0.0:
            continue
        prof, hit = [], None
        for s in np.arange(4.0, 80.1, 1.0):
            c, w, fr = clear(E + u * (s - 1) / 1000, E + u * s / 1000)
            prof.append((float(s), round(c, 2), w))
            if c < 0.0:
                n = unit(fr[0:3] - fr[3:6]) if np.linalg.norm(fr[0:3] - fr[3:6]) > 1e-9 else None
                inc = None if n is None else round(math.degrees(math.asin(min(1.0, abs(float(u @ n))))), 1)
                hit = {"s_mm": float(s), "solid": w, "incidence_deg_to_surface": inc}
                break
        free = [p for p in prof if p[1] >= 0.0 and p[0] >= 4.0]
        # the longest stretch where a solid runs alongside within 1 mm real (a guide the string could slide along)
        run_, best_run, cur = [], (0, None), None
        for s_, c_, w_ in free:
            if c_ <= 1.0:
                cur = (cur or s_)
                if s_ - cur + 1 > best_run[0]:
                    best_run = (s_ - cur + 1, (cur, s_, w_))
            else:
                cur = None
        mins = min(free[:-1] or free, key=lambda p: p[1]) if free else None
        row = {"yaw": yaw, "pitch": pitch, "angle_deg": round(ang, 1), "aim_band_mm": round(band, 2),
               "blocked": hit, "min_clearance_before_block_mm": None if mins is None else {"mm": mins[1], "at_s": mins[0], "solid": mins[2]},
               "alongside_within_1mm": None if best_run[1] is None else {"length_mm": best_run[0], "from_to_s": best_run[1][:2], "solid": best_run[1][2]}}
        out["lines"].append(row)
        print(json.dumps(row), flush=True)
m.geom_size[PROBE] = size0
# TF7000 support surfaces near the entry (closest point and its height relative to the string plane)
TF = [g for g in SOL if m.body(m.geom_bodyid[g]).name.startswith("tf7000") and "clamp" not in m.body(m.geom_bodyid[g]).name]
mj.mj_kinematics(m, cd)
near = sorted(((float(np.linalg.norm(cd.geom_xpos[g] - E)) * 1000, m.geom(g).name, round(float((cd.geom_xpos[g][2] - E[2]) * 1000), 1)) for g in TF))[:6]
out["tf7000_nearest_geoms_centre_dist_mm_name_dz"] = near
print("TF7000 nearest:", near)
(HERE / f"guide_surface_check_{SP.CKD}.json").write_text(json.dumps(out, indent=1))
