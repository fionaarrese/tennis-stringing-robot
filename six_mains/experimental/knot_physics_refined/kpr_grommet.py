r"""kpr_grommet.py - EXPERIMENTAL tie-off grommet for hole C15+y (2026-11-27). Scene-only, added in memory to the
racket body (fixed to the frame, moves with it; no contact with the frame pieces since it is the same body). The
baseline racket mesh / hole data are not changed.

Measured (racket collision model, kpr_grommet check): C15+y channel 4.0 x 4.0 mm square, 9.51 mm long, axis world -x,
about 19 deg off the local outer-surface normal; sharp mesh edges at both ends.
ESTIMATED grommet (typical tennis grommet strip; no measurement of this racket's grommets available):
  barrel   bore 2.2 mm diameter (single-string tie-off hole), wall 0.9 mm -> outer diameter 4.0 mm (fits the channel)
           modelled as BARREL_N capsules (r 0.45 mm) parallel to the hole axis on a 1.55 mm circle: a closed tube
           (neighbouring capsules overlap), string-tight
  head     rounded entrance on the outer surface: a torus (tube radius 0.7 mm = entrance radius) lying flat on the
           surface around the mouth, top 1.4 mm proud; 20 capsule chords
  exit     rounded inner exit: torus tube radius 0.45 mm, 16 chords, at the bed end of the barrel
Material: nylon-type plastic. Contact uses the project's validated STRING contact parameters (solref 0.002/1, solimp
as the string) via priority 1 (the convention of Setting A) - a hard plastic surface; friction 0.25 (estimate for
polyester on nylon, 0.2-0.3).
"""
import math

import mujoco
import numpy as np

import kpr_model as KM

BORE_R = 0.0011
WALL = 0.0009
BARREL_N = 12
HEAD_RT = 0.0007
HEAD_N = 20
EXIT_RT = 0.00045
EXIT_N = 16
FRICTION = 0.25
PROUD_GAP = 0.00012          # head torus 0.12 mm above the mouth point (0.05: 0.058 mm into the frame where it rises)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _capsule(body, name, a, b, r, Rb, pb, rgba):
    """capsule between world points a, b (converted into the body frame Rb, pb)."""
    la, lb = Rb.T @ (a - pb), Rb.T @ (b - pb)
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=np.concatenate([la, lb]).tolist(), size=[r, 0, 0],
                  rgba=rgba, contype=1, conaffinity=1, condim=4, priority=1, friction=[FRICTION, 0.005, 0.0001],
                  solref=KM.SB.STRING_SOLREF, solimp=KM.SB.STRING_SOLIMP, density=0)


def ring(center, normal, radius, n):
    e1 = unit(np.cross(normal, [0.3, 0.2, 0.9]))
    e2 = np.cross(normal, e1)
    return [center + radius * (math.cos(t) * e1 + math.sin(t) * e2) for t in np.linspace(0, 2 * math.pi, n + 1)]


def add(spec, hole, surface_normal, Rb, pb, prefix="grommet", rgba=(0.95, 0.95, 0.92, 1)):
    """hole: scene_fc.hole_world dict (entry = outer mouth, exit = bed side); Rb, pb: racket body pose (world)."""
    body = spec.body("racket")
    e, x = np.asarray(hole["entry"]), np.asarray(hole["exit"])
    ax = unit(x - e)                                   # into the bed
    nrm = unit(surface_normal)                         # out of the frame
    rc = BORE_R + WALL / 2
    head_c = e + nrm * (HEAD_RT + PROUD_GAP)
    k = 0
    for p in ring(np.zeros(3), ax, rc, BARREL_N)[:-1]:
        b = x + p                                       # bed end
        # outer end: where this line reaches the head torus' centre plane
        t = ((head_c - (e + p)) @ nrm) / (ax @ nrm)
        a = e + p + ax * t
        _capsule(body, f"{prefix}_barrel{k}", a, b, WALL / 2, Rb, pb, rgba)
        k += 1
    hr = BORE_R / math.cos(math.acos(abs(ax @ nrm))) + 0.0001 + HEAD_RT      # bore ellipse in the head plane + tube
    pts = ring(head_c, nrm, hr, HEAD_N)
    for i in range(HEAD_N):
        _capsule(body, f"{prefix}_head{i}", pts[i], pts[i + 1], HEAD_RT, Rb, pb, rgba)
    pts = ring(x + ax * 0.0, ax, BORE_R + EXIT_RT, EXIT_N)
    for i in range(EXIT_N):
        _capsule(body, f"{prefix}_exit{i}", pts[i], pts[i + 1], EXIT_RT, Rb, pb, rgba)
    return {"bore_d_mm": BORE_R * 2000, "wall_mm": WALL * 1000, "head_tube_r_mm": HEAD_RT * 1000,
            "head_ring_r_mm": round(hr * 1000, 3), "head_proud_mm": round((2 * HEAD_RT + PROUD_GAP) * 1000, 2),
            "exit_tube_r_mm": EXIT_RT * 1000, "axis_to_normal_deg": round(math.degrees(math.acos(abs(ax @ nrm))), 1)}
