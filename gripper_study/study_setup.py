"""
study_setup.py - models for the gripper / hardware feasibility study (cross string C10).

Nothing in the existing simulation is changed. The scene starts from the turntable scene
(turntable/turntable_setup.py, racket flat at 0 deg, robot base at (+0.30, -0.10) m) and adds:

  * STRINGS already in the racket, as fixed collision capsules, 1.25 mm thick (simplified:
    straight mains in the string plane; crosses weave over / under the mains by +-1.25 mm).
      state "empty"          no strings
      state "mains"          all 16 mains
      state "mains_crosses"  16 mains + crosses C01..C09 (the crosses strung before C10)
  * GRIPPER variants on the Panda hand
      "panda"  the standard Franka Hand fingers (MuJoCo Menagerie collision shapes, unchanged)
      "slim"   a DESIGNED (not existing) tweezer-like finger set for the same Franka Hand:
               finger blade 8 x 4 x 45 mm with a fingertip 4 x 1.5 x 15 mm (estimates)
  * the HELD STRING: one capsule fixed to the hand (rigid, 1.25 mm). Only the part between the
    finger pads and the tip is modeled; the string behind the pads is flexible and not modeled.
  * AUXILIARY mechanism (option 4): a "shed comb" (like the shedding of a weaving loom) that
    pushes every main the new cross must pass OVER down by 2.5 mm, and every main it must pass
    UNDER up by 2.5 mm, so a straight rigid needle (2 mm, 330 mm long) can cross the bed in one line.
  * optionally a SECOND Panda (arm "B") for the two-arm option.

Coordinates: the racket head center is at (0, 0, RACKET_HEIGHT); x toward the head tip, y across,
the string plane is horizontal. Cross C10 runs along y at x = 8.9 mm.
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "turntable"))
sys.path.insert(0, str(PROJECT / "reachability"))
sys.path.insert(0, str(PROJECT))

from turntable_setup import RACKET_HEIGHT, ROBOT_BASE, build_turntable_spec  # noqa: E402
from horizontal_setup import base_yaw, yaw_quat  # noqa: E402

PANDA_DIR = PROJECT / "mujoco_menagerie" / "franka_emika_panda"

STRING_R = 0.000625          # 1.25 mm string
WEAVE_DZ = 0.00125           # installed crosses: center 1.25 mm above / below the main they cross
TIP_WEAVE_Z = 0.00175        # the new cross tip passes 1.75 mm above / below a main (0.5 mm clearance)
PAD_CLEAR = 0.001            # pad edge kept 1 mm from a string or the frame wall
OPEN_EXTRA = 0.002           # an open finger is 2 mm away from the string on each side
NEEDLE_R = 0.001             # 2 mm needle (option 4, estimate)
NEEDLE_LEN = 0.330
SHED_DZ = 0.0025             # shed comb moves each main 2.5 mm up or down (estimate)
COMB_PIN_R = 0.00075
COMB_OFFSET = -0.006         # comb pins 6 mm from the C10 line, on the not-yet-strung (C11) side
SAFE_DZ = 0.060              # transit height of the finger pads above the string plane

STATES = {"empty": "empty racket", "mains": "16 mains installed",
          "mains_crosses": "16 mains + crosses C01-C09 installed"}

# Gripper geometry. pad_z = finger-pad center along the hand z axis, tip_z = fingertip end,
# pad_hw = half width of the part that goes down between the strings, measured ALONG the string;
# body_hw = half width of the finger just above it (it is at the height of the frame, so next to
# the frame wall this wider part sets the clearance).
FINGER_BASE_Z = 0.0584
GRIPPERS = {
    "panda": {"label": "standard Franka Hand fingers", "pad_z": FINGER_BASE_Z + 0.0445,
              "tip_z": 0.1123, "pad_hw": 0.0085, "body_hw": 0.0105, "finger_width": 0.021, "finger_thickness": 0.0095},
    "slim": {"label": "slim tweezer fingers (designed)", "pad_z": FINGER_BASE_Z + 0.0525,
             "tip_z": FINGER_BASE_Z + 0.060, "pad_hw": 0.002, "body_hw": 0.004, "finger_width": 0.004, "finger_thickness": 0.0015},
}
HUMAN_FINGERTIP_WIDTH = (0.0138, 0.0154)   # index finger DIP-joint width, women / men (published mean)


def load_holes():
    return {h["name"]: h for h in json.loads((PROJECT / "racket" / "hole_data.json").read_text())["holes"]}


HOLES = load_holes()
C10_X = HOLES["C10-y"]["local"]["exit"][0]
WALL_Y = HOLES["C10+y"]["local"]["exit"][1]          # inner frame surface on the C10 line (122 mm)
OUTER_Y = HOLES["C10+y"]["local"]["entry"][1]        # outer frame surface (131.2 mm)


def main_lines():
    """16 mains: (name, head exit, throat exit) in racket coordinates, sorted by y."""
    out = []
    for n in range(1, 17):
        a = np.array(HOLES[f"M{n:02d}-head"]["local"]["exit"])
        b = np.array(HOLES[f"M{n:02d}-throat"]["local"]["exit"])
        out.append((f"M{n:02d}", a, b))
    return sorted(out, key=lambda m: m[1][1])


def main_y_at(x):
    """y of every main where it crosses the line x = const (sorted)."""
    ys = []
    for _, a, b in main_lines():
        u = (x - a[0]) / (b[0] - a[0])
        ys.append(a[1] + u * (b[1] - a[1]))
    return ys


def cross_over(k, j):
    """Does cross k pass OVER main j (j = 1..16 counted from -y)? Alternates both ways."""
    return (k + j) % 2 == 0


def cross_polyline(k):
    """Woven cross Ck: hole exit -> over/under each main -> hole exit (racket coordinates)."""
    lo = np.array(HOLES[f"C{k:02d}-y"]["local"]["exit"])
    hi = np.array(HOLES[f"C{k:02d}+y"]["local"]["exit"])
    pts = [lo]
    for j, y in enumerate(main_y_at(lo[0]), start=1):
        if lo[1] < y < hi[1]:
            pts.append(np.array([lo[0], y, WEAVE_DZ if cross_over(k, j) else -WEAVE_DZ]))
    pts.append(hi)
    return pts


def c10_cells():
    """The open 'cells' along the C10 line between the frame walls and the mains (y ranges of
    free string line, already reduced by the string radius)."""
    ys = [y for y in main_y_at(C10_X) if -WALL_Y < y < WALL_Y]
    bounds = [-WALL_Y] + ys + [WALL_Y]
    cells = []
    for i in range(len(bounds) - 1):
        lo = bounds[i] + (STRING_R if i > 0 else 0.0)
        hi = bounds[i + 1] - (STRING_R if i + 1 < len(bounds) - 1 else 0.0)
        cells.append({"index": i, "lo": lo, "hi": hi, "clear_width": hi - lo,
                      "lo_wall": i == 0, "hi_wall": i + 1 == len(bounds) - 1})
    return cells


# ---------------------------------------------------------------------------------------------
# Scene building
# ---------------------------------------------------------------------------------------------
def _capsule(body, name, p0, p1, r, rgba, group=0):
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=list(p0) + list(p1), size=[r, 0, 0],
                  rgba=rgba, contype=3, conaffinity=3, group=group)


def add_strings(spec, state, shed=False):
    racket = spec.body("racket")
    main_rgba, cross_rgba = [0.95, 0.92, 0.75, 1], [0.95, 0.80, 0.45, 1]
    if state in ("mains", "mains_crosses"):
        for j, (name, a, b) in enumerate(main_lines(), start=1):
            if shed:
                # Main pushed by the comb: two straight pieces meeting at the comb pin.
                apex_x = C10_X + COMB_OFFSET
                u = (apex_x - a[0]) / (b[0] - a[0])
                apex = a + u * (b - a)
                apex[2] = -SHED_DZ if cross_over(10, j) else SHED_DZ   # C10 over -> main pushed down
                _capsule(racket, f"main_{name}_a", a, apex, STRING_R, main_rgba)
                _capsule(racket, f"main_{name}_b", apex, b, STRING_R, main_rgba)
                # comb pin on the other side of the main (from above if pushed down, from below if up)
                s = 1 if apex[2] < 0 else -1
                z0 = apex[2] + s * (STRING_R + COMB_PIN_R)
                _capsule(racket, f"comb_pin_{name}", [apex_x, apex[1], z0], [apex_x, apex[1], s * 0.040],
                         COMB_PIN_R, [0.2, 0.6, 0.9, 1])
            else:
                _capsule(racket, f"main_{name}", a, b, STRING_R, main_rgba)
        if shed:
            for s in (1, -1):      # comb bars that carry the pins (above and below the bed)
                racket.add_geom(name=f"comb_bar_{'top' if s > 0 else 'bottom'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[C10_X + COMB_OFFSET, 0, s * 0.043], size=[0.003, 0.105, 0.003],
                                rgba=[0.2, 0.6, 0.9, 1], contype=3, conaffinity=3)
    if state == "mains_crosses":
        for k in range(1, 10):
            pts = cross_polyline(k)
            for i in range(len(pts) - 1):
                _capsule(racket, f"cross_C{k:02d}_{i}", pts[i], pts[i + 1], STRING_R, cross_rgba)


def replace_fingers_with_slim(spec, prefix=""):
    """Swap the Panda finger shapes (visual + collision) for the designed slim tweezer fingers.
    Finger-local frame: the gripping face is at y = 0 when the gripper is fully closed."""
    for side in ("left_finger", "right_finger"):
        body = spec.body(prefix + side)
        for geom in list(body.geoms):
            spec.delete(geom)
        steel = [0.75, 0.76, 0.80, 1]
        body.add_geom(name=f"{prefix}{side}_blade", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, 0.002, 0.0225],
                      pos=[0, 0.002, 0.0225], rgba=steel, contype=1, conaffinity=1, group=2, mass=0.02)
        body.add_geom(name=f"{prefix}{side}_tip", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.002, 0.00075, 0.0075],
                      pos=[0, 0.00075, 0.0525], rgba=[0.85, 0.35, 0.15, 1], contype=1, conaffinity=1,
                      group=2, mass=0.005)


def add_held_geom(spec, prefix=""):
    """The rigid held string / needle: a capsule on the hand, moved and resized at run time."""
    hand = spec.body(prefix + "hand")
    hand.add_geom(name=prefix + "held", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[STRING_R, 0.01, 0],
                  pos=[0, 0, 0.3], rgba=[1.0, 0.25, 0.6, 1], contype=2, conaffinity=2, group=0, mass=0.001)


def add_pad_site(spec, gripper, prefix=""):
    spec.body(prefix + "hand").add_site(name=prefix + "pad", pos=[0, 0, GRIPPERS[gripper]["pad_z"]],
                                        size=[0.001, 0, 0], rgba=[0, 1, 1, 1])


def attach_second_arm(spec, base_xy, gripper):
    """Arm B: a second Panda from the Menagerie, standing at base_xy and facing the head center."""
    b = mujoco.MjSpec.from_file(str(PANDA_DIR / "panda.xml"))
    b.meshdir = str(PANDA_DIR / "assets")
    for body in b.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
    frame = spec.worldbody.add_frame(pos=[base_xy[0], base_xy[1], 0.0], quat=yaw_quat(base_yaw(*base_xy)))
    frame.attach_body(b.body("link0"), "B_", "")
    if gripper == "slim":
        replace_fingers_with_slim(spec, "B_")
    add_held_geom(spec, "B_")
    add_pad_site(spec, gripper, "B_")


def build_study_spec(state="empty", gripper="panda", shed=False, arm_b=None, gripper_b=None):
    spec = build_turntable_spec(0.0)
    spec.meshdir = str(PANDA_DIR / "assets")
    spec.delete(spec.geom("probe"))          # the 2 mm probe of the old studies is replaced by the 'held' string
    if gripper == "slim":
        replace_fingers_with_slim(spec)
    add_held_geom(spec)
    add_pad_site(spec, gripper)
    add_strings(spec, state, shed)
    if arm_b is not None:
        attach_second_arm(spec, arm_b, gripper_b or gripper)
    # cameras for the screenshots (close-ups of the C10 line)
    z = RACKET_HEIGHT
    spec.worldbody.add_camera(name="c10_close", pos=[C10_X + 0.17, -0.20, z + 0.14],
                              xyaxes=[0.76, 0.65, 0, -0.27, 0.32, 0.91])
    return spec


# ---------------------------------------------------------------------------------------------
# Arms: IK on the finger-pad point, held-string placement, collision check
# ---------------------------------------------------------------------------------------------
MAX_POS_ERR = 0.0005
MAX_ANG_ERR = math.radians(0.5)


class Arm:
    def __init__(self, model, prefix, gripper, name):
        self.model, self.prefix, self.gripper, self.name = model, prefix, gripper, name
        self.g = GRIPPERS[gripper]
        jids = [model.joint(f"{prefix}joint{i}").id for i in range(1, 8)]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.fadr = np.array([model.jnt_qposadr[model.joint(f"{prefix}finger_joint{i}").id] for i in (1, 2)])
        self.lower, self.upper = model.jnt_range[jids, 0].copy(), model.jnt_range[jids, 1].copy()
        self.site = model.site(prefix + "pad").id
        self.hand = model.body(prefix + "hand").id
        self.held = model.geom(prefix + "held").id
        model.geom_sameframe[self.held] = 0      # its pose is changed at run time, so MuJoCo must not skip geom_pos/quat
        self.act = np.array([model.actuator(f"{prefix}actuator{i}").id for i in range(1, 9)])
        self.home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
        rng = np.random.default_rng(1 if prefix else 0)
        self.seeds = [self.home] + [rng.uniform(self.lower, self.upper) for _ in range(14)]
        self.data = mujoco.MjData(model)
        root = model.body(prefix + "link0").id
        self.bodies = {b for b in range(model.nbody) if model.body_rootid[b] == root}
        self.base_body = root

    # --- held string -----------------------------------------------------------------------
    def set_held(self, spec):
        """spec = None (nothing held) or (mode, a, b, radius): the held piece runs from a to b
        (meters, a < b) along the hand z axis (mode 'pencil') or the hand x axis ('pinch'),
        measured from the finger-pad center."""
        m, gid = self.model, self.held
        if spec is None:
            m.geom_contype[gid] = m.geom_conaffinity[gid] = 0
            m.geom_rgba[gid][3] = 0.0
            return
        mode, a, b, r = spec
        half = (b - a) / 2
        mid = (a + b) / 2
        pad = np.array([0, 0, self.g["pad_z"]])
        if mode == "pencil":
            m.geom_pos[gid] = pad + [0, 0, mid]
            m.geom_quat[gid] = [1, 0, 0, 0]
        else:
            m.geom_pos[gid] = pad + [mid, 0, 0]
            m.geom_quat[gid] = [math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]
        m.geom_size[gid] = [r, half, 0]
        m.geom_rbound[gid] = half + r
        m.geom_aabb[gid] = [0, 0, 0, r, r, half + r]
        m.geom_contype[gid] = m.geom_conaffinity[gid] = 2
        m.geom_rgba[gid][3] = 1.0

    # --- kinematics ------------------------------------------------------------------------
    def fk(self, q):
        d = self.data
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, q0, pos, rot=None, axis=None, iters=250, damping=0.01):
        """Damped least squares IK of the pad point. rot = full 3x3 target orientation of the hand,
        or axis = required direction of the hand z axis (roll left free)."""
        m, d = self.model, self.data
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        q = q0.copy()
        for _ in range(iters):
            p, R = self.fk(q)
            ep = pos - p
            er = (0.5 * sum(np.cross(R[:, i], rot[:, i]) for i in range(3)) if rot is not None
                  else np.cross(R[:, 2], axis))
            if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(er) < 1e-4:
                break
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            Jp = J.T @ np.linalg.inv(J @ J.T + damping ** 2 * np.eye(6))
            dq = Jp @ np.concatenate([ep, er]) + (np.eye(7) - Jp @ J) @ (0.05 * (self.home - q))
            q = np.clip(q + dq, self.lower, self.upper)
        p, R = self.fk(q)
        perr = np.linalg.norm(pos - p)
        if rot is not None:
            c = np.clip((np.trace(R.T @ rot) - 1) / 2, -1, 1)
        else:
            c = np.clip(R[:, 2] @ axis, -1, 1)
        return q, perr, math.acos(c)

    @staticmethod
    def good(perr, aerr):
        return perr < MAX_POS_ERR and aerr < MAX_ANG_ERR


def pinch_rot(forward):
    """Hand pointing straight down, finger pads closing across the string, string along hand x."""
    x = np.asarray(forward, float) / np.linalg.norm(forward)
    z = np.array([0, 0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])


class World:
    """Model + the arms + a collision checker that names what touched what."""

    def __init__(self, state="empty", gripper="panda", shed=False, arm_b=None, gripper_b=None):
        self.state, self.gripper, self.shed = state, gripper, shed
        self.spec = build_study_spec(state, gripper, shed, arm_b, gripper_b)
        self.model = self.spec.compile()
        m = self.model
        self.arms = {"A": Arm(m, "", gripper, "A")}
        if arm_b is not None:
            self.arms["B"] = Arm(m, "B_", gripper_b or gripper, "B")
        for arm in self.arms.values():
            arm.set_held(None)
        self.cdata = mujoco.MjData(m)
        racket = m.body("racket").id
        self.obstacles = {g for g in range(m.ngeom) if m.geom_bodyid[g] == racket and m.geom_contype[g]}
        self.floor = m.geom("floor").id
        # current state of every arm (joint angles + finger opening per finger)
        self.q = {k: a.home.copy() for k, a in self.arms.items()}
        self.finger = {k: 0.0 for k in self.arms}

    def what(self, g):
        n = self.model.geom(g).name
        if n.startswith("racket_col_"):
            return "racket frame"
        if n.startswith("main_"):
            return f"main string {n.split('_')[1]}"
        if n.startswith("cross_"):
            return f"cross string {n.split('_')[1]}"
        if n.startswith("comb"):
            return "shed comb"
        return n

    def part(self, g):
        m = self.model
        n = m.geom(g).name
        if n.endswith("held"):
            return "held string/needle"
        body = m.body(m.geom_bodyid[g]).name
        return ("arm B " if body.startswith("B_") else "") + body.replace("B_", "").replace("_", " ")

    def collision(self, q=None, finger=None, only=None):
        """None if nothing touches; otherwise a sentence naming the two parts.
        only = an arm name: ignore contacts that do not involve that arm (used while the other
        arm has not been placed yet)."""
        m, d = self.model, self.cdata
        q = q or self.q
        finger = finger or self.finger
        d.qpos[:] = 0
        for k, arm in self.arms.items():
            d.qpos[arm.qadr] = q[k]
            d.qpos[arm.fadr] = finger[k]
        mujoco.mj_forward(m, d)
        robot_of = {}
        for k, arm in self.arms.items():
            for b in arm.bodies:
                robot_of[b] = k
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            r1, r2 = robot_of.get(b1), robot_of.get(b2)
            if only is not None and only not in (r1, r2):
                continue
            if g2 in self.obstacles and r1:
                g1, g2, r1, r2 = g2, g1, r2, r1
            if g1 in self.obstacles and r2:
                return f"{self.part(g2)} hits the {self.what(g1)}"
            if self.floor in (g1, g2) and (r1 or r2):
                if all(b not in (self.arms[r].base_body for r in self.arms) for b in (b1, b2)):
                    return "arm hits the table"
            if r1 and r2:
                return "the two arms collide" if r1 != r2 else f"robot hits itself ({self.part(g1)} / {self.part(g2)})"
        return None


def world_pt(y, z=0.0, x=None):
    """Point on the C10 line (racket coordinates in meters) -> world."""
    return np.array([C10_X if x is None else x, y, RACKET_HEIGHT + z])


if __name__ == "__main__":
    for c in c10_cells():
        print(f"cell {c['index']:2d}: y {c['lo']*1000:7.1f} .. {c['hi']*1000:7.1f} mm, clear {c['clear_width']*1000:5.1f} mm")
    w = World("mains_crosses", "slim", shed=False)
    print("model OK:", w.model.ngeom, "geoms; collision at home:", w.collision())
