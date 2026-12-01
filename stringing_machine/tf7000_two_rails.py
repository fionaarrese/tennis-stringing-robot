"""
tf7000_two_rails.py - TF7000 variant with TWO independent clamp rails, one per clamp (2026-11-11).

The original model (tf7000.py, unchanged and still the default) puts both clamp bases on ONE rail along the racket,
so they keep their order and their jaws stay >= 44 mm apart along the racket. The user has confirmed that the real
TF7000 has two separate clamp rails, and a photo of the user's Tecnifibre TF8000 (2026-11-11) shows two parallel
clamp tracks on the cradle, one per clamp. No published drawing or dimension of them was found (see
six_mains/results/tf7000_two_rails_validation.json, "sources"), so every new dimension below is an ESTIMATE; the
validation script reports how each one affects what the clamps can reach.

What changes (and only this):
  * each clamp base slides on its own rail along the racket (racket x), placed RAIL_Y[key] to the side of the centre
    line, on a rail bed fixed to the cradle;
  * the bases are narrower across the racket (BASE_HALF), so that the two clamps can pass each other;
  * everything above the base is the original mechanism: cross slide (racket y), swivel, lift (scene_fc), two jaws,
    servos and locks, with the same joint names, ranges and meanings (rail = racket x of the base, cross = racket y of
    the jaws). Saved checkpoints of the one-rail model therefore load unchanged.

Usage (before the model is built):  import tf7000_two_rails; tf7000_two_rails.enable()
"""
import tf7000
from tf7000 import (BAR_TOP, BITS, BLACK, CLAMP_PARK, CROSS_RANGE, DARK, JAW, RAIL_RANGE, RED, STEEL, TOWER_R, _box,
                    _cyl, _jaws, _lock, _servo, dim, yaw_q)

# Rail positions estimated from the user's photo of a Tecnifibre TF8000 cradle (2026-11-11: two parallel tracks with
# brass strips, one each side of the centre line; scaled by the toothed jaw block, taken as ~25 mm wide): track centres
# ~60-70 mm apart (+-30 %). Not measured.
RAIL_Y = {"A": dim("two-rail model: clamp A rail, racket y (side of mains M01-M07)", -0.035, "estimate",
                   "from the TF8000 photo, +-30 %"),
          "B": dim("two-rail model: clamp B rail, racket y (side of mains M09-M16)", 0.035, "estimate",
                   "from the TF8000 photo, +-30 %")}
BASE_HALF = (dim("two-rail model: base length along the rail / 2", 0.022, "estimate", "as the one-rail base"),
             dim("two-rail model: base width across / 2", 0.022, "estimate", "one-rail base: 45 mm; narrowed so the "
                 "bases pass each other (26 mm between them with the rails 70 mm apart)"),
             0.010)
RAIL_BED_HALF_W = dim("two-rail model: rail bed half width", 0.016, "estimate")
_beds_done = set()


def add_clamp_two_rails(spec, cradle, key, z_plane):
    """tf7000.add_clamp with the base on its own rail at racket y = RAIL_Y[key]."""
    x0, y0, a0 = CLAMP_PARK[key]
    ry = RAIL_Y[key]
    p = f"tf7000_clamp{key}"
    if key not in _beds_done:          # the rail bed: a black beam on the cradle with a steel rail on top
        _box(cradle, f"tf7000_railbed{key}", [(RAIL_RANGE[0] + RAIL_RANGE[1]) / 2, ry, BAR_TOP / 2 + 0.0005],
             [(RAIL_RANGE[1] - RAIL_RANGE[0]) / 2 + BASE_HALF[0], RAIL_BED_HALF_W, BAR_TOP / 2 - 0.0005], BLACK)
        _box(cradle, f"tf7000_rail{key}", [(RAIL_RANGE[0] + RAIL_RANGE[1]) / 2, ry, BAR_TOP - 0.001],
             [(RAIL_RANGE[1] - RAIL_RANGE[0]) / 2 + BASE_HALF[0], 0.008, 0.0012], STEEL, collide=False)
        _beds_done.add(key)
    base = cradle.add_body(name=p, pos=[x0, ry, BAR_TOP])
    base.add_joint(name=f"{p}_rail", type=tf7000.mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], ref=x0,
                   range=list(RAIL_RANGE), damping=80, armature=0.05)
    _box(base, f"{p}_base", [0, 0, BASE_HALF[2]], list(BASE_HALF), BLACK, mass=0.4)
    _box(base, f"{p}_lever", [0.0, 0.0, 0.026], [0.006, 0.012, 0.008], RED, collide=False)
    # cross slide: same joint meaning as the one-rail model (qpos = racket y of the jaws)
    cross = base.add_body(name=f"{p}_cross", pos=[0, y0 - ry, 0.020])
    cross.add_joint(name=f"{p}_cross", type=tf7000.mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], ref=y0,
                    range=[-CROSS_RANGE, CROSS_RANGE], damping=60, armature=0.05)
    _box(cross, f"{p}_carriage", [0, 0, 0.006], [0.014, 0.014, 0.006], DARK, mass=0.2)
    sw = cross.add_body(name=f"{p}_swivel", pos=[0, 0, 0.012], quat=yaw_q(a0))
    sw.add_joint(name=f"{p}_swivel", type=tf7000.mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], ref=a0, damping=0.5,
                 armature=0.002)
    top = z_plane - BAR_TOP - 0.032 - JAW[2] - 0.003
    _cyl(sw, f"{p}_tower", [0, 0, top / 2], TOWER_R, top / 2, DARK, mass=0.1)
    _box(sw, f"{p}_head", [0, 0, top + 0.0015], [JAW[1] + 0.001, 0.0062, 0.0015], DARK, mass=0.02)
    _jaws(spec, sw, p, top + 0.003 + JAW[2], string_along_x=True)
    for j, kp, kv in ((f"{p}_rail", 3000, 0), (f"{p}_cross", 3000, 0), (f"{p}_swivel", 20, 0)):
        _servo(spec, j, j, kp, kv)
        _lock(spec, j)
    return base


def enable():
    """Build the two-rail clamps from now on (call before the model is built)."""
    tf7000.add_clamp = add_clamp_two_rails
    _beds_done.clear()
