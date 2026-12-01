"""
test_racket.py - automatic checks of the racket geometry (no robot motion, no window).

Run:  .venv\\Scripts\\python.exe test_racket.py

Checks:
  1. The STL has the requested size, is a closed (watertight) solid, and the
     JSON file has the full 16 x 19 hole pattern (70 holes).
  2. VISUAL mesh: a ray along each hole axis passes through the frame wall
     without touching anything (the hole is a real opening), while rays 3 mm
     off the axis DO hit the wall (the frame is solid around the hole).
  3. COLLISION boxes: the same two ray tests, using MuJoCo's own ray casting.
  4. PHYSICS: a probe-thick cylinder filling each hole (3 mm beyond both ends)
     must have no contact with the frame (MuJoCo's distance function); the same
     cylinder shifted 1.5 mm sideways MUST collide.
  4b. Information: which holes a straight 100 mm probe + gripper can line up with
     from outside (robot access; not a pass/fail test).
"""
import mujoco
import numpy as np
import trimesh

from build_scene import PROBE_LENGTH, PROBE_RADIUS, RACKET_DIR, build_spec, load_holes

failures = []


def check(ok, message):
    print(("  PASS  " if ok else "  FAIL  ") + message)
    if not ok:
        failures.append(message)


def check_every_hole(description, test):
    """Run test(hole) -> (ok, detail) on every hole; print one summary line."""
    bad = []
    for h in holes["holes"]:
        ok, detail = test(h)
        if not ok:
            bad.append(f"{h['name']} ({detail})" if detail else h["name"])
    check(not bad, f"{description}: {len(hole_list) - len(bad)}/{len(hole_list)} holes")
    for b in bad[:10]:
        print("          failed:", b)


def ray_hits_mesh(mesh, origin, direction, max_dist):
    """Moller-Trumbore ray/triangle test on every triangle. Returns hit distances < max_dist."""
    tri = mesh.triangles
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    s = origin - tri[:, 0]
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < max_dist)
    return t[hit]


def offsets_around(direction, distance, plane_normal):
    """4 points `distance` away from the hole axis: 2 along the frame, 2 across it.
    plane_normal = the racket's z axis (perpendicular to the string plane)."""
    side = np.cross(plane_normal, direction)
    return [side * distance, -side * distance, plane_normal * distance, -plane_normal * distance]


def mesh_hole_test(mesh):
    def test(h):
        entry = np.array(h["local"]["entry"])
        d = np.array(h["local"]["direction"])
        start = entry - d * 0.005  # 5 mm outside the frame
        through = ray_hits_mesh(mesh, start, d, h["length"] + 0.010)
        blocked = [len(ray_hits_mesh(mesh, start + o, d, h["length"] + 0.010)) > 0
                   for o in offsets_around(d, 0.003, LOCAL_Z)]
        if len(through):
            return False, "axis blocked"
        return all(blocked), "" if all(blocked) else "wall missing next to the hole"
    return test


holes = load_holes()
hole_list = holes["holes"]
wall = holes["frame_wall"]
LOCAL_Z = np.array([0, 0, 1.0])
WORLD_Z_OF_RACKET = np.zeros(3)
mujoco.mju_rotVecQuat(WORLD_Z_OF_RACKET, LOCAL_Z, holes["racket_pose_in_world"]["quat"])

print("1. Visual mesh size and hole list")
mesh = trimesh.load(RACKET_DIR / "racket_visual.stl")
size_mm = (mesh.bounds[1] - mesh.bounds[0]) * 1000
print(f"     size = {size_mm.round(1)} mm")
check(abs(size_mm[0] - 685.8) < 0.5, "total length 685.8 mm (Blade 98 v9: 27 in)")
check(abs(size_mm[1] - 262.5) < 1.0, "head width 262.5 mm (v9 photo)")
check(mesh.is_watertight, "mesh is watertight")
n_main = sum(h["kind"] == "main" for h in hole_list)
n_cross = sum(h["kind"] == "cross" for h in hole_list)
check(n_main == 32 and n_cross == 38, f"16 x 19 pattern: {n_main} main holes + {n_cross} cross holes")

print("2. Visual mesh: holes are real openings")
check_every_hole("axis ray clear, 4/4 rays 3 mm off-axis hit the wall", mesh_hole_test(mesh))

sw_stl = RACKET_DIR.parent / "solidworks" / "v3" / "racket_v3_solidworks_mm.STL"   # SolidWorks part of the active racket (v3)
if sw_stl.exists():
    print("2b. SolidWorks STL (optional, made by solidworks/v3/make_racket_v3.swb): same checks")
    sw_mesh = trimesh.load(sw_stl)
    sw_mesh.apply_scale(0.001)  # millimeters -> meters
    sw_size = (sw_mesh.bounds[1] - sw_mesh.bounds[0]) * 1000
    check(np.allclose(sw_size[:2], size_mm[:2], atol=1.0), f"same length and width as the Python mesh: {sw_size.round(1)} mm")
    check_every_hole("SolidWorks holes open on axis, solid around them", mesh_hole_test(sw_mesh))
else:
    print("2b. (skipped: no SolidWorks STL found; run solidworks/make_racket.swb to create it)")

print("3. Collision boxes: holes are real openings")
spec = build_spec()
# Add a free-floating copy of the probe so we can place it anywhere for testing.
test_body = spec.worldbody.add_body(name="test_probe", pos=[0, 0, 2])
test_body.add_freejoint(name="test_probe")
test_body.add_geom(name="test_probe", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   size=[PROBE_RADIUS, PROBE_LENGTH / 2, 0], contype=0, conaffinity=0)
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

only_collision_group = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
geom_id = np.zeros(1, dtype=np.int32)


def collision_ray_test(h):
    entry = np.array(h["world"]["entry"])
    d = np.array(h["world"]["direction"])
    start = entry - d * 0.005

    def ray(origin):
        return mujoco.mj_ray(model, data, origin, d, only_collision_group, 1, -1, geom_id)

    clear = ray(start)
    if 0 <= clear < h["length"] + 0.010:   # -1 = no hit; a far hit = the other side of the head
        return False, "axis blocked"
    blocked = [0 <= ray(start + o) < h["length"] + 0.010 for o in offsets_around(d, 0.003, WORLD_Z_OF_RACKET)]
    return all(blocked), "" if all(blocked) else "wall missing next to the hole"


check_every_hole("axis ray clear, 4/4 off-axis rays blocked", collision_ray_test)

print("4. Physics: probe-sized cylinder slides through each hole")
probe_gid = model.geom("test_probe").id
qadr = model.jnt_qposadr[model.joint("test_probe").id]
racket_gids = np.array([i for i in range(model.ngeom) if model.geom(i).name.startswith("racket_col_")])


def place_probe(tip, direction, length=PROBE_LENGTH):
    """Put the test cylinder (probe thickness, given length) so its tip is at `tip`, pointing along `direction`."""
    z = direction / np.linalg.norm(direction)
    x = np.cross(WORLD_Z_OF_RACKET, z)   # any axis perpendicular to z works for a cylinder
    x /= np.linalg.norm(x)
    mat = np.column_stack([x, np.cross(z, x), z]).flatten()
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat)
    model.geom_size[probe_gid][1] = length / 2
    model.geom_rbound[probe_gid] = np.hypot(PROBE_RADIUS, length / 2)
    data.qpos[qadr:qadr + 3] = tip - z * length / 2   # geom center
    data.qpos[qadr + 3:qadr + 7] = quat
    mujoco.mj_forward(model, data)


def min_distance(nearby):
    fromto = np.zeros(6)
    return min(mujoco.mj_geomDistance(model, data, probe_gid, g, 0.05, fromto) for g in nearby)


worst_clearance = []


def physics_test(h):
    """Does the HOLE fit the probe? A probe-thick cylinder that fills the whole hole,
    from 3 mm outside the entry to 3 mm past the exit, must touch nothing; shifted
    1.5 mm sideways it must hit the frame. (Whether a long straight tool can get
    behind the hole is a robot-access question, reported separately below.)"""
    entry = np.array(h["world"]["entry"])
    exit_ = np.array(h["world"]["exit"])
    d = np.array(h["world"]["direction"])
    length = h["length"] + 0.006
    # Only the collision pieces within 6 cm of the hole can touch the cylinder here (much faster).
    nearby = racket_gids[np.linalg.norm(data.geom_xpos[racket_gids] - entry, axis=1) < 0.06]
    place_probe(exit_ + d * 0.003, d, length)
    clearance = min_distance(nearby)
    worst_clearance.append(clearance)
    shifted = []
    for o in offsets_around(d, 0.0015, WORLD_Z_OF_RACKET):
        place_probe(exit_ + d * 0.003 + o, d, length)
        shifted.append(min_distance(nearby))
    ok = clearance > 0 and max(shifted) < 0
    return ok, f"clearance {clearance*1000:.2f} mm, shifted {max(shifted)*1000:.2f} mm"


check_every_hole("probe-thick cylinder fills the hole without touching, collides when shifted 1.5 mm", physics_test)
print(f"     smallest clearance in a hole: {min(worst_clearance)*1000:.2f} mm")

# Robot access (information, not a failure): can a straight 100 mm probe held by the
# gripper reach the hole from outside, along the hole axis, without the probe, fingers
# or hand overlapping the racket? (2D check in the racket plane, like the reachability study.)
from racket.generate_racket import in_material  # noqa: E402

blocked_access = []
for h in holes["holes"]:
    e = np.array(h["local"]["entry"][:2])
    out = -np.array(h["local"]["direction"][:2])
    side = np.array([-out[1], out[0]])
    zones = [(0.005, 0.063, 0.003), (0.063, 0.106, 0.012), (0.106, 0.166, 0.032)]   # probe, fingers, hand
    if any(in_material(e + out * s + side * w) for a, b, hw in zones
           for s in np.arange(a, b, 0.002) for w in np.linspace(-hw, hw, 7)):
        blocked_access.append(h["name"])
print(f"4b. Robot access (info): a straight 100 mm probe + gripper can line up with "
      f"{70 - len(blocked_access)}/70 holes from outside; blocked by the racket itself: "
      f"{', '.join(blocked_access) if blocked_access else 'none'}")

print()
print("ALL TESTS PASSED" if not failures else f"{len(failures)} TEST(S) FAILED")
