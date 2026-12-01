"""
generate_racket_v3.py - Wilson Blade 98 16x19 (v9) reconstruction, built from references.

    .venv\\Scripts\\python.exe racket_v3\\extract_references.py      (once: references -> numbers)
    .venv\\Scripts\\python.exe racket_v3\\generate_racket_v3.py

v1 (backups/v1_simple_racket) and v2 (racket/) are not touched. Outputs go to racket_v3/:
  racket_visual.stl, racket_collision.json, hole_data.json, and solidworks/v3/make_racket_v3.swb.

Where every number comes from (see reference/SOURCES.txt):
  SPEC      Wilson v9 specifications: 685.8 mm long, 98 sq in head, 20.6 mm beam, 16x19,
            "Parallel Drilling" grommet construction.
  DIAGRAM   official Wilson stringing diagram (Blade 98 16x19, 2019, vector drawing): the string-bed
            outline and the 16 main + 19 cross string lines (= where every hole meets the string bed).
            Scaled so the string bed is 98 sq in. Older model than v9 -> supporting evidence.
  PHOTO     v9 front product photo, scaled from the 685.8 mm length: outside outline of the head,
            throat arms, throat opening, shaft, grip and butt cap.
  ESTIMATE  not visible in any reference (marked in hole_data.json and in the report).

Racket frame ("local", same as v1/v2): x along the racket toward the tip of the head, y across,
z perpendicular to the string plane. Origin = center of the string bed. Meters.
"""
import json
import math
from pathlib import Path

import manifold3d as m3d
import mujoco
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
REF = json.loads((HERE / "reference" / "reference_data.json").read_text())
MM = 0.001

# ------------------------------------------------------------------ SPEC (confirmed)
TOTAL_LENGTH = 685.8 * MM
BEAM = 20.6 * MM                                  # frame thickness perpendicular to the strings, everywhere
N_MAINS, N_CROSSES = 16, 19

# ------------------------------------------------------------------ DIAGRAM (Wilson 2019, scaled to 98 sq in)
BED = np.array(REF["diagram"]["bed_outline_mm"]) * MM          # string-bed outline, symmetric, counter-clockwise
MAIN_Y = np.array(REF["diagram"]["main_y_mm_symmetric"]) * MM  # 8 values, from the center outward
CROSS_X = np.array(REF["diagram"]["cross_x_mm"]) * MM          # 19 values, tip -> throat

# ------------------------------------------------------------------ PHOTO (v9 front view, scaled to 685.8 mm)
PHOTO = REF["photo"]
FRAME_WIDTH = REF["derived"]["frame_width_sides_mm"] * MM      # frame width in the string plane (photo width - bed width) / 2
BED_BOTTOM_FROM_TIP = PHOTO["bridge_rows_mm_from_tip"][0] * MM # string bed ends here (top of the throat bridge)
BRIDGE_WIDTH = (PHOTO["bridge_rows_mm_from_tip"][1] - PHOTO["bridge_rows_mm_from_tip"][0]) * MM

# ------------------------------------------------------------------ ESTIMATES (not visible in the references)
BUMPER_HALF_ANGLE = 50.0      # deg: bumper guard on the top of the head (photo shows it; exact extent estimated)
BUMPER_FADE = 15.0            # deg: the bumper tapers out over this angle (estimate)
EDGE_RADIUS = 3.0 * MM        # rounded edges of the frame cross-section
HOLE_DIAMETER = 4.0 * MM      # grommet hole in the frame
GRIP_DEPTH = 31.0 * MM        # octagon depth: grip size 3 = 4 3/8 in (label on the v9 throat photo) = ~111 mm around,
                              # with the photo width 34.5 mm and the bevel below (bevel = ESTIMATE)
GRIP_BEVEL = 8.5 * MM
GRIP_TAPER = 25.0 * MM        # "Top Grip Taper" (spec mentions it; length estimated)
BRIDGE_SPAN = 45.0 * MM       # the bridge is thicker than the sides over |y| < this (estimated from the photo)
MIN_WEB = 1.0 * MM            # at least this much material between two holes
FREE_SPACE = 4.0 * MM         # free space needed in front of a hole (room for the string to turn)

# Placement in the original vertical scene (same as v1/v2)
RACKET_POS = [0.45, 0.0, 0.25]
RACKET_X_IN_WORLD = [-1.0, 0.0, 0.0]
RACKET_Y_IN_WORLD = [0.0, 0.0, 1.0]

# ------------------------------------------------------------------ derived positions along the racket
BED_TOP_X = BED[:, 0].max()
BED_BOTTOM_X = BED[:, 0].min()
TIP_X = BED_BOTTOM_X + BED_BOTTOM_FROM_TIP                 # outside of the head (bumper) at the tip
TOP_WALL = TIP_X - BED_TOP_X                               # frame + bumper at the tip (photo + diagram)
BUMPER = TOP_WALL - FRAME_WIDTH
BUTT_X = TIP_X - TOTAL_LENGTH


def x_from_tip(d_mm):
    return TIP_X - d_mm * MM


# ---------------------------------------------------------------------------------------------------
# 2D helpers
# ---------------------------------------------------------------------------------------------------
def point_in_polygon(p, poly):
    a, b = poly, np.roll(poly, -1, axis=0)
    crosses = ((a[:, 1] > p[1]) != (b[:, 1] > p[1]))
    x_at = a[:, 0] + (p[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(crosses, b[:, 1] - a[:, 1], 1)
    return np.count_nonzero(crosses & (p[0] < x_at)) % 2 == 1


def clip_polygon(poly, normal, offset):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        da, db = normal @ a - offset, normal @ b - offset
        if da <= 0:
            out.append(a)
        if da * db < 0:
            out.append(a + (b - a) * da / (da - db))
    return np.array(out).reshape(-1, 2)


def polygon_area(poly):
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def convex_intersection(p, q):
    inside = q.mean(axis=0)
    out = p
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        normal = np.array([b[1] - a[1], a[0] - b[0]])
        if normal @ (inside - a) > 0:
            normal = -normal
        out = clip_polygon(out, normal, normal @ a)
        if len(out) < 3:
            return np.zeros((0, 2))
    return out


def convex_hull_2d(pts):
    pts = sorted(set(map(tuple, np.round(pts, 9))))
    if len(pts) < 3:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def quat_from_axes(x_axis, y_axis, z_axis):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x_axis, y_axis, z_axis]).flatten())
    return quat


# ---------------------------------------------------------------------------------------------------
# 1) The racket outline in the string plane
# ---------------------------------------------------------------------------------------------------
def _resample_closed(poly, n):
    seg = np.linalg.norm(np.diff(np.vstack([poly, poly[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    u = np.linspace(0, s[-1], n, endpoint=False)
    closed = np.vstack([poly, poly[:1]])
    return np.stack([np.interp(u, s, closed[:, 0]), np.interp(u, s, closed[:, 1])], 1), s[-1]


BED_DENSE, BED_PERIMETER = _resample_closed(BED, 2000)
_t = np.roll(BED_DENSE, -1, 0) - np.roll(BED_DENSE, 1, 0)
_t /= np.linalg.norm(_t, axis=1, keepdims=True)
BED_NORMAL = np.stack([_t[:, 1], -_t[:, 0]], 1)            # outward (bed is counter-clockwise)


def wall_width(p):
    """Frame width (string plane) at bed point p: sides = photo value; top = + bumper guard
    (photo); throat bridge = photo value at the center, blended over BRIDGE_SPAN (estimate)."""
    ang = math.degrees(math.atan2(abs(p[1]), p[0]))          # 0 at the tip, 180 at the throat
    w = FRAME_WIDTH
    if ang < BUMPER_HALF_ANGLE + BUMPER_FADE:
        f = 1.0 if ang < BUMPER_HALF_ANGLE else 0.5 * (1 + math.cos(math.pi * (ang - BUMPER_HALF_ANGLE) / BUMPER_FADE))
        w += BUMPER * f
    if p[0] < 0 and abs(p[1]) < BRIDGE_SPAN:
        f = 0.5 * (1 + math.cos(math.pi * abs(p[1]) / BRIDGE_SPAN))
        w += (BRIDGE_WIDTH - FRAME_WIDTH) * f
    return w


RING_OUTER = np.array([p + n * wall_width(p) for p, n in zip(BED_DENSE, BED_NORMAL)])


def _photo_rows(key, d_min=None, d_max=None):
    rows = np.array(PHOTO[key])
    keep = np.ones(len(rows), bool)
    if d_min is not None:
        keep &= rows[:, 0] >= d_min
    if d_max is not None:
        keep &= rows[:, 0] <= d_max
    return rows[keep]


def _ring_half_width_at(x):
    """Half width of the head ring's outside at position x (0 if the ring does not reach x)."""
    best = 0.0
    for a, b in zip(RING_OUTER, np.roll(RING_OUTER, -1, 0)):
        if (a[0] - x) * (b[0] - x) <= 0 and a[0] != b[0]:
            best = max(best, abs(a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])))
    return best


# Throat / shaft outline from the photo: from where the arms start to stick out of the head,
# down to the start of the grip.
_outer = _photo_rows("outer_half_width_mm")
_apex = PHOTO["throat_opening_apex_mm"]
_after = _outer[_outer[:, 0] > _apex + 5]
GRIP_START_FROM_TIP = float(_after[np.argmax(_after[:, 1] > np.median(_after[:, 1]) - 0.3), 0])   # grip width reached
THROAT_START_FROM_TIP = next(float(d) for d, h in _outer[_outer[:, 0] > 200]
                             if h * MM > _ring_half_width_at(x_from_tip(d)) + 0.5 * MM)
SHAFT_END_FROM_TIP = GRIP_START_FROM_TIP - GRIP_TAPER / MM


MIN_WALL = 5.0 * MM           # ESTIMATE: the throat opening never cuts the frame thinner than this


def outline_polygons():
    """(frame footprint as manifold CrossSection, dict of the pieces used to build it)."""
    sil = _photo_rows("outer_half_width_mm", THROAT_START_FROM_TIP - 2, SHAFT_END_FROM_TIP + 1)[::3]
    right = np.stack([x_from_tip(sil[:, 0]), sil[:, 1] * MM], 1)
    throat = np.vstack([right, (right * [1, -1])[::-1]])          # symmetric silhouette (photo)
    cs = lambda poly: m3d.CrossSection([np.asarray(poly)[::(1 if _ccw(poly) else -1)].tolist()])   # noqa: E731
    # Throat opening = every background gap below the string bed in the photo (incl. the two upper corners
    # beside the ends of the bridge), as thin rectangles, both sides.
    row_h = PHOTO["mm_per_px"] * MM
    rects = []
    for d, lo, hi in PHOTO["throat_gaps_mm"]:
        if hi - lo < 2.0:
            continue                                              # slivers = highlights, not real gaps
        x = x_from_tip(d)
        for y0, y1 in ((lo, hi), (-hi, -lo)):
            rects.append(m3d.CrossSection.square([row_h * 1.6, (y1 - y0) * MM]).translate([x - row_h * 0.8, y0 * MM]))
    opening = m3d.CrossSection.batch_boolean(rects, m3d.OpType.Add)
    ring_out, bed = cs(RING_OUTER), cs(BED_DENSE)
    keep = bed.offset(MIN_WALL, m3d.JoinType.Round)               # the opening may not cut into this band
    opening = opening - keep
    # drop small fragments left next to the protected frame band (thin slits, not part of the real opening)
    big = [p for p in opening.to_polygons() if polygon_area(np.array(p)) > 30e-6]
    opening = m3d.CrossSection(big)
    footprint = (ring_out + cs(throat)) - bed - opening
    return footprint, {"ring_outer": RING_OUTER, "bed": BED_DENSE, "throat": throat,
                       "opening": [np.array(p) for p in opening.to_polygons()]}


def _ccw(poly):
    x, y = np.asarray(poly)[:, 0], np.asarray(poly)[:, 1]
    return np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) > 0


FOOTPRINT, PARTS = outline_polygons()
FOOTPRINT_LOOPS = [np.array(p) for p in FOOTPRINT.to_polygons()]


def in_material(p):
    """Inside the frame/throat/shaft footprint (even-odd over all outline loops), or inside the grip."""
    inside = sum(point_in_polygon(p, loop) for loop in FOOTPRINT_LOOPS) % 2 == 1
    if inside:
        return True
    hw = _grip_half_width_at(p[0])
    return hw is not None and abs(p[1]) <= hw


def _grip_half_width_at(x):
    d = (TIP_X - x) / MM
    if d < SHAFT_END_FROM_TIP or d > TOTAL_LENGTH / MM:
        return None
    rows = _outer
    return float(np.interp(d, rows[:, 0], rows[:, 1])) * MM


# ---------------------------------------------------------------------------------------------------
# 2) Holes: where each string line (diagram) meets the string bed, drilled parallel to the string
# ---------------------------------------------------------------------------------------------------
def _bed_intersections(origin, direction):
    """Points where the line origin + t*direction crosses the string-bed outline."""
    hits = []
    for a, b in zip(BED_DENSE, np.roll(BED_DENSE, -1, 0)):
        m = np.column_stack([direction, a - b])
        if abs(np.linalg.det(m)) < 1e-15:
            continue
        t, u = np.linalg.solve(m, a - origin)
        if 0 <= u <= 1:
            hits.append(origin + t * direction)
    return hits


def _arc_of(p):
    i = int(np.argmin(np.linalg.norm(BED_DENSE - p, axis=1)))
    return i / len(BED_DENSE) * BED_PERIMETER


def _bed_point_at_arc(s):
    i = (s / BED_PERIMETER * len(BED_DENSE)) % len(BED_DENSE)
    i0 = int(i)
    f = i - i0
    return (1 - f) * BED_DENSE[i0] + f * BED_DENSE[(i0 + 1) % len(BED_DENSE)], BED_NORMAL[i0]


def string_hole_specs():
    """Name, kind, Wilson label, inner point on the string bed and string direction (into the head)."""
    specs = []
    mains_lr = np.concatenate([-MAIN_Y[::-1], MAIN_Y])            # M01 (-y) ... M16 (+y)
    for i, y in enumerate(mains_lr):
        c = abs(i - 7.5) + 0.5                                       # 1 = center ... 8 = outermost
        side = "right" if y > 0 else "left"
        top, bottom = sorted(_bed_intersections(np.array([0.0, y]), np.array([1.0, 0.0])), key=lambda p: -p[0])[::len(
            _bed_intersections(np.array([0.0, y]), np.array([1.0, 0.0]))) - 1]
        head_label = f"{9 if c == 8 else int(c)}H {side}"
        throat_label = f"{9 if c == 8 else int(c)}T {side}"
        specs.append((f"M{i + 1:02d}-head", "main", head_label, top, np.array([-1.0, 0.0])))
        specs.append((f"M{i + 1:02d}-throat", "main", throat_label, bottom, np.array([1.0, 0.0])))
    for j, x in enumerate(CROSS_X):
        pts = sorted(_bed_intersections(np.array([x, 0.0]), np.array([0.0, 1.0])), key=lambda p: -p[1])
        plus, minus = pts[0], pts[-1]
        label = {0: "8H", N_CROSSES - 1: "8T"}.get(j, "side")
        specs.append((f"C{j + 1:02d}+y", "cross", f"{label} right" if label != "side" else "side",
                      plus, np.array([0.0, -1.0])))
        specs.append((f"C{j + 1:02d}-y", "cross", f"{label} left" if label != "side" else "side",
                      minus, np.array([0.0, 1.0])))
    return specs


TIE_OFFS = {"5H": "mains tie-off", "6T": "crosses tie-off (one piece and two piece)",
            "9H": "crosses tie-off (two piece)", "8H": "crosses start (top)"}


def _leave_material(p, d, max_d=0.08):
    """Distance along d from p until the outline footprint is left (refined to 0.05 mm)."""
    t = 0.0
    while t < max_d and in_material(p + d * (t + 0.0003)):
        t += 0.0003
    lo, hi = t, t + 0.0003
    for _ in range(4):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if in_material(p + d * mid) else (lo, mid)
    return hi


def _channel(exit_pt, d):
    """Entry point and whether the space in front of the hole is free (FREE_SPACE, both hole edges)."""
    to_entry = _leave_material(exit_pt - d * 0.0003, -d) + 0.0003
    entry = exit_pt - d * to_entry
    side = np.array([-d[1], d[0]]) * HOLE_DIAMETER / 2
    # Follow the center line and both edge lines of the hole outward. Each line leaves the frame at its
    # own point (for a hole that meets the frame at an angle, one edge leaves later than the center);
    # after that point, FREE_SPACE must be free of any material (another part of the frame, a throat arm).
    free = True
    for o in (0 * side, side, -side):
        start = exit_pt + o
        # an edge line may start just inside the open string bed (the bed edge is slanted): first find
        # where it enters the frame, then where it leaves it
        t_in = 0.0
        while t_in < 0.015 and not in_material(start - d * t_in):
            t_in += 0.0002
        t_out = t_in + _leave_material(start - d * t_in, -d)
        if t_out > to_entry + 0.015:                  # an edge line runs inside material far beyond the entry
            free = False
            break
        if any(in_material(start - d * (t_out + t)) for t in np.arange(0.0005, FREE_SPACE, 0.0005)):
            free = False
            break
    return entry, free


_OPEN_LOOPS = PARTS["opening"]
OPENING_MAX_HALF_WIDTH = max(float(np.abs(p[:, 1]).max()) for p in _OPEN_LOOPS)
_TOP_CACHE = {}


def _opening_top_x(y_abs):
    """x of the top edge of the throat opening at |y| (photo): the bottom of the bridge / frame there."""
    key = round(y_abs, 4)
    if key not in _TOP_CACHE:
        top = None
        for x in np.arange(BED_BOTTOM_X, BED_BOTTOM_X - 0.06, -0.0002):
            if sum(point_in_polygon(np.array([x, y_abs]), p) for p in _OPEN_LOOPS) % 2 == 1:
                top = x
                break
        _TOP_CACHE[key] = top
    return _TOP_CACHE[key]


def in_head_frame(p):
    """Head frame = the ring around the string bed plus the throat bridge (everything between the
    string bed and the top of the throat opening, as in the photo). Not the arms, shaft or handle."""
    if point_in_polygon(p, RING_OUTER) and not point_in_polygon(p, BED_DENSE):
        return True
    if p[0] < 0 and abs(p[1]) < OPENING_MAX_HALF_WIDTH and in_material(p):
        top = _opening_top_x(abs(p[1]))
        return top is not None and p[0] > top
    return False


def _ring_crossing(inner, d):
    """Length of the path from the string bed along -d until it leaves the head frame (incl. bridge)."""
    t = 0.0
    while t < 0.06 and (in_head_frame(inner - d * (t + 0.0003)) or t < 0.0003):
        t += 0.0003
    return t + 0.0003


def _rotate(v, deg):
    a = math.radians(deg)
    return np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])


def _build_half(max_angle):
    """Holes of the +y half of the racket (the -y half is its mirror image). Each hole is drilled
    parallel to its string, unless that is more than `max_angle` away from the frame's normal:
    then it is limited to max_angle (Parallel Drilling cannot follow the string at the steep corners)."""
    holes = []
    for name, kind, label, inner, string_in in string_hole_specs():
        if inner[1] < 0:
            continue
        normal_in = -_bed_point_at_arc(_arc_of(inner))[1]
        phi = math.degrees(math.atan2(normal_in[0] * string_in[1] - normal_in[1] * string_in[0], normal_in @ string_in))
        limit = max_angle.get(name, 90.0) if isinstance(max_angle, dict) else max_angle
        if abs(phi) <= limit:
            d, note = string_in.copy(), "parallel to the string (Wilson Parallel Drilling, v9 spec)"
        else:
            d = _rotate(normal_in, math.copysign(limit, phi))
            note = (f"ESTIMATE: {abs(phi) - limit:.0f} deg less steep than the string (limited to {limit:.0f} deg "
                    "from the frame normal so neighboring holes do not cross)")
        entry, free = _channel(inner, d)
        # A hole must only go through the head frame (incl. the throat bridge). If it would also run through
        # a throat arm, turn it from the string direction toward the frame normal (and up to 20 deg beyond)
        # by the smallest angle that keeps it inside the head frame with free space in front. ESTIMATE; the
        # 2019 diagram also draws angled grommets at these holes next to the arms.
        extra = np.linalg.norm(entry - inner) - _ring_crossing(inner, d)
        if extra > 0.002:
            found = None
            for k in range(1, 31):                          # 2, 4, ... 60 deg, both directions, smallest first
                for sgn in (1, -1):
                    dd = _rotate(d, sgn * 2.0 * k)
                    if dd @ normal_in <= 0.1:               # must still go out through the frame
                        continue
                    e2, f2 = _channel(inner, dd)
                    if f2 and np.linalg.norm(e2 - inner) - _ring_crossing(inner, dd) < 0.002:
                        found = (dd, e2, f2)
                        break
                if found:
                    break
            if found:
                d, entry, free = found
                ang_string = math.degrees(math.acos(np.clip(d @ string_in, -1, 1)))
                toward = "the frame normal" if (d @ normal_in) > (string_in @ normal_in) else "the throat opening"
                note = (f"ESTIMATE: a hole parallel to the string would run {extra * 1000:.0f} mm through the "
                        f"throat arm; turned {ang_string:.0f} deg toward {toward} (the diagram shows an angled "
                        "grommet here)")
        holes.append({"name": name, "kind": kind, "wilson_label": label, "_inner": inner, "_d": d, "_entry": entry,
                      "free": bool(free), "direction_source": note, "_string_in": string_in,
                      "_angle_from_normal": min(abs(phi), limit),
                      "position_source": "Wilson 2019 diagram string line (symmetrized), scaled to 98 sq in"})
    return holes


def _mirror(h):
    m = dict(h)
    if h["kind"] == "main":
        num = int(h["name"][1:3])
        m["name"] = f"M{17 - num:02d}" + h["name"][3:]
    else:
        m["name"] = h["name"].replace("+y", "-y")
    m["wilson_label"] = h["wilson_label"].replace("right", "left")
    flip = np.array([1.0, -1.0])
    for k in ("_inner", "_d", "_entry", "_string_in"):
        if k in h:
            m[k] = h[k] * flip
    return m


DRILL_ANGLE_LIMIT = None


def compute_holes():
    global DRILL_ANGLE_LIMIT
    rot = np.column_stack([RACKET_X_IN_WORLD, RACKET_Y_IN_WORLD, np.cross(RACKET_X_IN_WORLD, RACKET_Y_IN_WORLD)])
    pos = np.array(RACKET_POS)
    # Some corner holes overlap whatever their angle (the diagram puts them only 2-3 mm apart); those are
    # separated afterwards. Choose the largest angle limit (from fully parallel down to radial) that does not
    # create any OTHER overlap.
    def names(holes):
        return {(holes[i]["name"], holes[j]["name"]) for i, j in _overlapping_pairs(holes)}
    radial = _build_half(0)
    unavoidable = names(radial + [_mirror(h) for h in radial])
    def right_name(n):
        """The +y-half hole that n is (or mirrors)."""
        if n[0] == "C":
            return n.replace("-y", "+y")
        num = int(n[1:3])
        return n if num >= 9 else f"M{17 - num:02d}" + n[3:]
    limits = {right_name(n): 0.0 for pair in unavoidable for n in pair}     # these go radial before any move
    for _ in range(40):
        half = _build_half(limits)
        extra = names(half + [_mirror(h) for h in half]) - unavoidable
        if not extra:
            break
        current = {h["name"]: h for h in half}
        for pair in extra:
            for n in pair:
                rn = right_name(n)
                h = current[rn]
                angle_now = h.get("_angle_from_normal", 90.0)
                limits[rn] = max(0.0, min(limits.get(rn, 90.0), angle_now) - 5.0)
    DRILL_ANGLE_LIMIT = {k: v for k, v in limits.items() if v < 90}
    _separate_conflicts(half)                     # only if even radial holes overlap (reported)
    holes = half + [_mirror(h) for h in half]
    for h in holes:
        h.pop("_string_in")
        h.pop("_angle_from_normal", None)
    for h in holes:
        exit_, entry, d = h.pop("_inner"), h.pop("_entry"), h.pop("_d")
        h["_d"] = d
        lift = lambda v: np.array([v[0], v[1], 0.0])                      # noqa: E731
        center = (entry + exit_) / 2
        h["length"] = round(float(np.linalg.norm(exit_ - entry)), 6)
        h["drill_angle_from_string_deg"] = round(math.degrees(math.acos(np.clip(
            d @ (np.array([-1.0, 0]) if h["name"].endswith("head") else np.array([1.0, 0]) if h["name"].endswith("throat")
                 else np.array([0, -1.0]) if h["name"].endswith("+y") else np.array([0, 1.0])), -1, 1))), 2)
        h["local"] = {"center": lift(center).round(6).tolist(), "entry": lift(entry).round(6).tolist(),
                      "exit": lift(exit_).round(6).tolist(), "direction": lift(d).round(6).tolist()}
        h["world"] = {k: (rot @ np.array(v) + pos).round(6).tolist() for k, v in h["local"].items() if k != "direction"}
        h["world"]["direction"] = (rot @ lift(d)).round(6).tolist()
        h["arc_position_from_tip"] = round(_arc_of(exit_), 6)
        for code, what in TIE_OFFS.items():
            if h["wilson_label"].startswith(code + " "):
                h["wilson_role"] = what
    holes.sort(key=lambda h: h["arc_position_from_tip"])
    for i, h in enumerate(holes):
        h["id"] = i + 1
    return holes


def channel_rectangle(h, extra_width=0.0, extra_length=0.001):
    entry, exit_, d = (np.array(h["_entry"] if "_entry" in h else h["local"]["entry"][:2]),
                       np.array(h["_inner"] if "_inner" in h else h["local"]["exit"][:2]), h["_d"])
    side = np.array([-d[1], d[0]]) * (HOLE_DIAMETER / 2 + extra_width)
    a, b = entry - d * extra_length, exit_ + d * extra_length
    return np.array([a + side, b + side, b - side, a - side])


def _overlapping_pairs(holes):
    rects = [channel_rectangle(h, MIN_WEB / 2, 0.0) for h in holes]
    pairs = []
    for i in range(len(holes)):
        for j in range(i + 1, len(holes)):
            if np.linalg.norm(holes[i]["_inner"] - holes[j]["_inner"]) < 0.03 and \
                    polygon_area(convex_intersection(rects[i], rects[j])) > 1e-10:
                pairs.append((i, j))
    return pairs


def _separate_conflicts(holes):
    """Where two holes from the diagram would overlap (the corners), move their inner points apart
    along the string bed in 0.25 mm steps until MIN_WEB of material separates them. ESTIMATE, reported."""
    for _ in range(200):
        pairs = _overlapping_pairs(holes)
        if not pairs:
            return
        for i, j in pairs:
            si, sj = _arc_of(holes[i]["_inner"]), _arc_of(holes[j]["_inner"])
            step = 0.00025 if ((si - sj + BED_PERIMETER / 2) % BED_PERIMETER - BED_PERIMETER / 2) > 0 else -0.00025
            for h, sgn in ((holes[i], 1), (holes[j], -1)):
                s = _arc_of(h["_inner"]) + sgn * step
                h["_inner"] = _bed_point_at_arc(s)[0]
                h["_entry"], h["free"] = _channel(h["_inner"], h["_d"])
                h["moved_mm"] = round(h.get("moved_mm", 0.0) + 0.25, 2)
                h["position_source"] = ("ESTIMATE: diagram position moved {:.2f} mm along the frame so it does not "
                                        "overlap its neighbor (the diagram puts the two ~2 mm apart)").format(h["moved_mm"])
    raise RuntimeError("could not separate overlapping holes")


# ---------------------------------------------------------------------------------------------------
# 3) Collision model: convex pieces of the footprint (+ grip), with real openings for the holes
# ---------------------------------------------------------------------------------------------------
def _footprint_pieces():
    pieces = []
    # head ring: quads between the string bed and the ring outside, 4 mm along the frame
    n = len(BED_DENSE)
    step = max(1, int(round(0.004 / (BED_PERIMETER / n))))
    for k in range(0, n, step):
        k2 = (k + step) % n
        quad = np.array([BED_DENSE[k], BED_DENSE[k2], RING_OUTER[k2], RING_OUTER[k]])
        pieces.append(("ring", quad))
    # throat / shaft: everything outside the ring, sliced across in 3 mm bands
    ring_cs = m3d.CrossSection([RING_OUTER.tolist()]) if _ccw(RING_OUTER) else m3d.CrossSection([RING_OUTER[::-1].tolist()])
    rest = FOOTPRINT - ring_cs
    xs = np.arange(x_from_tip(SHAFT_END_FROM_TIP) - 0.0005, x_from_tip(THROAT_START_FROM_TIP - 5), 0.003)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        band = m3d.CrossSection.square([x1 - x0, 0.4]).translate([x0, -0.2])
        for poly in (rest ^ band).to_polygons():
            poly = np.array(poly)
            if polygon_area(poly) < 2e-7:
                continue
            hull = convex_hull_2d(poly)
            pieces.append(("throat", hull))
    return pieces


def _grip_sections():
    """Octagon cross-sections along the grip (photo width; depth from the beam to GRIP_DEPTH: estimate)."""
    sections = []
    ds = np.concatenate([np.arange(SHAFT_END_FROM_TIP, TOTAL_LENGTH / MM - 6, 6.0),
                         np.arange(TOTAL_LENGTH / MM - 6, TOTAL_LENGTH / MM + 0.01, 1.0)])
    for d in ds:
        w = 2 * float(np.interp(d, _outer[:, 0], _outer[:, 1])) * MM
        f = min(1.0, max(0.0, (d - SHAFT_END_FROM_TIP) / (GRIP_TAPER / MM)))
        depth = BEAM + (GRIP_DEPTH - BEAM) * f
        if d > GRIP_START_FROM_TIP:
            depth = max(depth, GRIP_DEPTH * w / (2 * float(np.median(_after[:, 1])) * MM))
        bevel = min(GRIP_BEVEL, w / 3, depth / 3)
        sections.append((x_from_tip(d), w, depth, bevel))
    return sections


def _octagon(w, depth, c):
    a, b = w / 2, depth / 2
    return [(a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c), (-a + c, -b), (a - c, -b)]


def compute_collision(holes):
    h = HOLE_DIAMETER / 2
    channels = [(hole, channel_rectangle(hole)) for hole in holes]
    boxes, pieces = [], []
    for k, (kind, poly) in enumerate(_footprint_pieces()):
        hits = [(hole, r) for hole, r in channels if polygon_area(convex_intersection(r, poly)) > 1e-10]
        if not hits:
            pieces.append(_prism(f"{kind}_{k:04d}", poly, -BEAM / 2, BEAM / 2))
            continue
        pieces.append(_prism(f"{kind}_{k:04d}_top", poly, h, BEAM / 2))
        pieces.append(_prism(f"{kind}_{k:04d}_bottom", poly, -BEAM / 2, -h))
        middle = [poly]
        for hole, _ in hits:
            c = np.array(hole["local"]["exit"][:2])
            side = np.array([-hole["_d"][1], hole["_d"][0]])
            new = []
            for p in middle:
                new.append(clip_polygon(p, side, side @ c - h))
                new.append(clip_polygon(p, -side, -(side @ c + h)))
            middle = [p for p in new if polygon_area(p) > 2e-7]
        for m, p in enumerate(middle):
            pieces.append(_prism(f"{kind}_{k:04d}_mid{m}", p, -h, h))
    secs = _grip_sections()
    for i, (a, b) in enumerate(zip(secs[:-1], secs[1:])):
        verts = [[s[0], y, z] for s in (a, b) for y, z in _octagon(s[1], s[2], s[3])]
        pieces.append({"name": f"grip_{i:03d}", "vertices": np.round(verts, 6).tolist()})
    return boxes, pieces


def _prism(name, poly, z0, z1):
    return {"name": name, "vertices": np.round([[x, y, z] for x, y in poly for z in (z0, z1)], 6).tolist()}


# ---------------------------------------------------------------------------------------------------
# 4) Visual mesh: footprint with rounded edges (stacked offsets), octagonal grip, drilled holes
# ---------------------------------------------------------------------------------------------------
def build_visual_mesh(holes):
    r = EDGE_RADIUS
    levels = 5
    slabs = []
    zs = np.concatenate([[-BEAM / 2], -BEAM / 2 + r - r * np.cos(np.linspace(0, np.pi / 2, levels + 1))[1:],
                         BEAM / 2 - r + r * np.sin(np.linspace(0, np.pi / 2, levels + 1))[:-1], [BEAM / 2]])
    zs = np.sort(np.unique(np.round(zs, 7)))
    for z0, z1 in zip(zs[:-1], zs[1:]):
        zm = max(abs(z0), abs(z1))
        over = max(0.0, zm - (BEAM / 2 - r))
        inset = r - math.sqrt(max(r * r - over * over, 0.0))
        cs = FOOTPRINT.offset(-inset, m3d.JoinType.Round) if inset > 1e-6 else FOOTPRINT
        # neighboring layers overlap by 0.01 mm (inside the racket only), so no two faces lie exactly on top
        # of each other (that leaves seams in the mesh)
        lo = z0 - (1e-5 if z0 > -BEAM / 2 + 1e-7 else 0.0)
        hi = z1 + (1e-5 if z1 < BEAM / 2 - 1e-7 else 0.0)
        slabs.append(m3d.Manifold.extrude(cs, hi - lo).translate([0, 0, lo]))
    secs = _grip_sections()
    for a, b in zip(secs[:-1], secs[1:]):
        pts = [[s[0], y, z] for s in (a, b) for y, z in _octagon(s[1], s[2], s[3])]
        slabs.append(m3d.Manifold.hull_points(pts))
    solid = m3d.Manifold.batch_boolean(slabs, m3d.OpType.Add)
    drills = []
    for hole in holes:
        drill = m3d.Manifold.cylinder(height=hole["length"] + 0.006, radius_low=HOLE_DIAMETER / 2,
                                      circular_segments=28, center=True)
        c = np.array(hole["local"]["center"])
        axis = -np.array(hole["local"]["direction"])
        side = np.cross([0, 0, 1.0], axis)
        drills.append(drill.transform(np.column_stack([side, [0, 0, 1.0], axis, c])))
    solid = solid - m3d.Manifold.batch_boolean(drills, m3d.OpType.Add)
    # Drilling through the stepped rounded edges can cut off tiny slivers; keep only real pieces (> 1 mm^3).
    parts = [p for p in solid.decompose() if p.volume() > 1e-9]
    solid = m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
    # STL files store 32-bit numbers: merge points closer than 1 micrometer first, or they collapse on export
    # and leave seams (manifold keeps the solid valid while simplifying).
    solid = solid.simplify(1e-6)
    mesh = solid.to_mesh64()
    tm = trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3], faces=np.asarray(mesh.tri_verts))
    return max(tm.split(only_watertight=False), key=lambda p: len(p.faces))


# ---------------------------------------------------------------------------------------------------
# 5) SolidWorks macro (footprint extruded 20.6 mm with sharp edges, octagonal grip prisms, holes)
# ---------------------------------------------------------------------------------------------------
def write_solidworks_macro(holes, path):
    out_dir = path.parent

    def lines_for(pts):
        return [f"    sm.CreateLine {a[0]:.6f}, {a[1]:.6f}, 0, {b[0]:.6f}, {b[1]:.6f}, 0"
                for a, b in zip(pts, np.roll(pts, -1, axis=0))]

    v2_macro = (PROJECT / "solidworks" / "make_racket.swb").read_text(encoding="ascii")
    helpers = v2_macro[v2_macro.index("Sub SelectFrontPlane()"):v2_macro.index("Sub main()")]   # same proven helpers as v2
    L = ["' make_racket_v3.swb - GENERATED by racket_v3/generate_racket_v3.py. Edit the Python file, not this one.",
         "' Wilson Blade 98 16x19 (v9) reconstruction. Sharp frame edges here; the MuJoCo mesh has rounded edges.",
         "Dim swApp As Object", "Dim Part As Object", "Dim sm As Object", "Dim fm As Object", ""]
    # (the v2 file has an empty line after every line, which breaks "_" line continuations: drop them)
    L += [line for line in helpers.splitlines() if line.strip()]
    # The long lists go into several small procedures (the macro language does not like very long ones).
    def chunked(name, body, size=250):
        subs, calls = [], []
        for k in range(0, len(body), size):
            calls.append(f"    {name}{k // size}")
            subs += [f"Sub {name}{k // size}()"] + body[k:k + size] + ["End Sub", ""]
        return subs, calls

    sketch = []
    for loop in FOOTPRINT_LOOPS:
        sketch += lines_for(loop[::max(1, len(loop) // 400)])
    secs = _grip_sections()
    grip = []
    for a, b in zip(secs[:-1:2], secs[2::2]):
        xc, length = (a[0] + b[0]) / 2, abs(a[0] - b[0]) + 0.0005
        w, depth, c = max(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
        grip.append(f"    OctagonPrism {xc:.6f}, {length:.6f}, {w:.6f}, {depth:.6f}, {c:.6f}")
    cuts = []
    for hole in holes:
        mid = np.array(hole["local"]["center"][:2])
        b = mid + hole["_d"] * 0.010
        cuts.append(f"    CutHole {mid[0]:.6f}, {mid[1]:.6f}, {b[0]:.6f}, {b[1]:.6f}, {HOLE_DIAMETER / 2:.6f}, "
                    f"{hole['length'] + 0.006:.6f}   ' {hole['name']}")
    sub_sketch, call_sketch = chunked("DrawFrame", sketch)
    sub_grip, call_grip = chunked("BuildGrip", grip)
    sub_cuts, call_cuts = chunked("DrillHoles", cuts, 35)
    L += sub_sketch + sub_grip + sub_cuts
    L += ["Sub main()", "    Set swApp = Application.SldWorks",
          "    Set Part = swApp.NewDocument(swApp.GetUserPreferenceStringValue(8), 0, 0, 0)",
          "    If Part Is Nothing Then Exit Sub", "    Part.Extension.SetUserPreferenceInteger 263, 0, 5",
          "    Set sm = Part.SketchManager", "    Set fm = Part.FeatureManager", "    sm.AddToDB = True",
          f"    ' frame: head, throat bridge, arms and shaft ({BEAM / MM:.1f} mm beam)",
          "    SelectFrontPlane", "    sm.InsertSketch True"] + call_sketch + [
          f"    ExtrudeMidPlane {BEAM:.6f}",
          "    ' octagonal handle and butt cap (prisms following the photo widths)"] + call_grip + [
          f"    ' {len(holes)} holes"] + call_cuts + [
          "    sm.AddToDB = False", "    Part.ClearSelection2 True", "    Part.ShowNamedView2 \"*Isometric\", 7",
          "    Part.ViewZoomtofit2", "    Part.ForceRebuild3 False",
          "    swApp.SetUserPreferenceIntegerValue 211, 0", "    swApp.SetUserPreferenceIntegerValue 78, 2",
          "    swApp.SetUserPreferenceToggle 71, True",
          f"    Part.SaveAs3 \"{out_dir / 'racket_v3_solidworks.SLDPRT'}\", 0, 1",
          f"    Part.SaveAs3 \"{out_dir / 'racket_v3_solidworks_mm.STL'}\", 0, 1", "End Sub"]
    # write the bytes exactly (Python's text mode would turn every \r\n into \r\r\n on Windows)
    path.write_bytes(("\r\n".join(line.rstrip("\r\n") for line in L) + "\r\n").encode("ascii"))


# ---------------------------------------------------------------------------------------------------
def main():
    holes = compute_holes()
    blocked = [h["name"] for h in holes if not h["free"]]
    boxes, pieces = compute_collision(holes)
    mesh = build_visual_mesh(holes)
    mesh.export(HERE / "racket_visual.stl")
    (HERE / "racket_collision.json").write_text(json.dumps(
        {"units": "meters", "version": 3, "boxes": boxes, "convex_pieces": pieces}, indent=0))
    rot = np.column_stack([RACKET_X_IN_WORLD, RACKET_Y_IN_WORLD, np.cross(RACKET_X_IN_WORLD, RACKET_Y_IN_WORLD)])
    clean = [{k: v for k, v in h.items() if not k.startswith("_")} for h in holes]
    (HERE / "hole_data.json").write_text(json.dumps({
        "units": "meters", "version": 3, "model": "Wilson Blade 98 16x19 v9 reconstruction",
        "string_pattern": "16 mains x 19 crosses", "hole_diameter": HOLE_DIAMETER, "hole_diameter_source": "ESTIMATE",
        "frame_wall": FRAME_WIDTH, "frame_depth": BEAM,
        "stringing_rules_2019_diagram": REF["diagram"]["rules"],
        "racket_pose_in_world": {"pos": RACKET_POS, "quat": quat_from_axes(*rot.T).round(6).tolist()},
        "notes": "direction points from entry (outside) to exit (string bed). Wilson labels: holes numbered from the "
                 "center outward at the head (H) and throat (T), per side; 8H/8T are cross holes (mains skip them).",
        "holes": clean}, indent=2))
    sw = PROJECT / "solidworks" / "v3"
    sw.mkdir(parents=True, exist_ok=True)
    write_solidworks_macro(holes, sw / "make_racket_v3.swb")
    ext = (mesh.bounds[1] - mesh.bounds[0]) / MM
    print(f"Visual mesh: {len(mesh.faces)} triangles, watertight={mesh.is_watertight}, "
          f"size {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm")
    print(f"String bed {np.ptp(BED[:, 0]) / MM:.1f} x {np.ptp(BED[:, 1]) / MM:.1f} mm, area "
          f"{polygon_area(BED) / MM ** 2 / 645.16:.1f} sq in; frame width {FRAME_WIDTH / MM:.2f} mm, top (with bumper) "
          f"{TOP_WALL / MM:.2f} mm, bridge {BRIDGE_WIDTH / MM:.2f} mm")
    print(f"Throat arms start {THROAT_START_FROM_TIP:.0f} mm, opening apex {_apex:.0f} mm, grip from "
          f"{GRIP_START_FROM_TIP:.0f} mm from the tip")
    moved = [(h["name"], h["moved_mm"]) for h in holes if h.get("moved_mm")]
    limited = [(h["name"], h["drill_angle_from_string_deg"]) for h in holes if h["direction_source"].startswith("ESTIMATE")]
    print(f"Holes: {len(holes)}; per-hole drill-angle limits (estimate, deg from the frame normal): "
          f"{ {k: round(v) for k, v in DRILL_ANGLE_LIMIT.items()} }")
    print(f"  exactly parallel to the string: {70 - len(limited)}; limited (angle to the string): {limited}")
    print(f"  moved apart (estimate): {moved or 'none'}; holes without free space in front: {blocked or 'none'}")
    print(f"Collision model: {len(pieces)} convex pieces")


if __name__ == "__main__":
    main()
