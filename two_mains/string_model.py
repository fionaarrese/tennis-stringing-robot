"""
string_model.py - the simplified flexible string of milestone 1, with the piece length as a parameter.

Same model as main_string/scene_main.py (rigid capsule pieces joined by ball joints with a bending
spring E*I/l, 1.25 mm polyester, mass x MASS_SCALE with gravity compensation so the net weight is the
real weight). Only the piece length can now be chosen, and the string can start in any shape
(a polyline), so it can be tested bent around the frame.

To keep the grip contact exactly as in milestone 1, each piece keeps the same (scaled) mass as a
10 mm piece of milestone 1: MASS_SCALE = 100 * (10 mm / piece length). The net weight per metre is
still the real weight.
"""
import math

import mujoco
import numpy as np

STRING_R = 0.000625
STRING_DENSITY = 1380.0
STRING_E = 4.0e9
STRING_FRICTION = 0.25
STRING_ARMATURE = 2e-7
STRING_DAMPING = 2e-4
STRING_SOLREF = [0.002, 1.0]
STRING_SOLIMP = [0.99, 0.999, 0.0001, 0.5, 2]
M1_SEG = 0.010                       # milestone-1 piece length


def mass_scale(seg):
    return 100.0 * (M1_SEG / seg)


def frames_along(points):
    """Rotation matrices (z axis along each piece) with no twist from piece to piece."""
    d = np.diff(points, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    Rs = []
    z = np.array([0, 0, 1.0])
    for i, di in enumerate(d):
        if i == 0:
            R = _rot_between(z, di)
        else:
            R = _rot_between(d[i - 1], di) @ Rs[-1]
        Rs.append(R)
    return Rs


def _rot_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 deg: any axis perpendicular to a
        p = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def resample(points, seg):
    """Points along a polyline, `seg` apart (measured along the polyline)."""
    points = np.asarray(points, float)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    n = int(L[-1] // seg)
    out = []
    for s in np.arange(n + 1) * seg:
        k = min(np.searchsorted(L, s, side="right") - 1, len(points) - 2)
        u = (s - L[k]) / (L[k + 1] - L[k])
        out.append(points[k] + (points[k + 1] - points[k]) * u)
    return np.array(out)


CHAIN = 10                           # pieces per sub-chain (see add_string)
WELD_SOLREF = [0.002, 1.0]
WELD_SOLIMP = [0.99, 0.999, 0.0001, 0.5, 2]


def add_string(spec, seg, n_seg, start, direction, **kw):
    """A straight string of n_seg equal pieces (see add_string_pieces)."""
    add_string_pieces(spec, [seg] * n_seg, start, direction, **kw)


def add_string_pieces(spec, segs, start, direction, prefix="string", rgba_tip=(1.0, 0.25, 0.6, 1),
                      rgba=(0.98, 0.45, 0.70, 1), chain=CHAIN):
    """A straight string from `start` (tail) along `direction` (toward the tip), made of pieces with the
    lengths `segs` (tail first). Body i is piece i. Site '<prefix>_tip' is at the tip.

    Built as sub-chains of `chain` pieces. Inside a sub-chain the pieces are joined by ball joints with
    the bending spring E*I/l (l = mean length of the two pieces), as in milestone 1. Each sub-chain has
    its own free joint, and the end of one sub-chain is welded rigidly to the start of the next (an
    equality constraint): every `chain`-th joint is stiff instead of springy. This keeps the simulation
    fast: in one long chain every piece depends on all the joints before it, and MuJoCo's cost grows
    with the cube of the chain length (400 pieces in one chain took several seconds per time step).
    Each piece has the scaled mass of a 10 mm milestone-1 piece (mass_scale), so the grip contact
    behaves as in milestone 1; gravity compensation leaves exactly the real weight."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    EI = STRING_E * (math.pi * STRING_R ** 4 / 4)
    q0 = mat2quat(_rot_between(np.array([0, 0, 1.0]), d)).tolist()
    n_seg = len(segs)
    ends = np.concatenate([[0], np.cumsum(segs)])
    parent = None
    for i, seg in enumerate(segs):
        ms = mass_scale(seg)
        if i % chain == 0:
            body = spec.worldbody.add_body(name=f"{prefix}_{i}", pos=(np.asarray(start) + d * (ends[i] + seg / 2)).tolist(),
                                           quat=q0, gravcomp=1.0 - 1.0 / ms)
            fj = body.add_freejoint(name=f"{prefix}_free{i}")
            fj.armature = STRING_ARMATURE        # same small rotational inertia as the ball joints (stability)
            if i > 0:
                spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=f"{prefix}_weld{i}", name1=f"{prefix}_{i - 1}",
                                  name2=f"{prefix}_{i}", objtype=mujoco.mjtObj.mjOBJ_BODY,
                                  data=[0, 0, -seg / 2, 0, 0, 0, 0, 0, 0, 0, 1],
                                  solref=WELD_SOLREF, solimp=WELD_SOLIMP)
                # the rounded ends of neighbouring pieces overlap; inside a chain MuJoCo ignores
                # parent-child contacts, here the two welded pieces must be excluded explicitly
                spec.add_exclude(bodyname1=f"{prefix}_{i - 1}", bodyname2=f"{prefix}_{i}")
        else:
            body = parent.add_body(name=f"{prefix}_{i}", pos=[0, 0, (segs[i - 1] + seg) / 2], gravcomp=1.0 - 1.0 / ms)
            body.add_joint(name=f"{prefix}_j{i}", type=mujoco.mjtJoint.mjJNT_BALL, pos=[0, 0, -seg / 2],
                           stiffness=EI / ((segs[i - 1] + seg) / 2), damping=STRING_DAMPING, armature=STRING_ARMATURE)
        tip_seg = i == n_seg - 1
        body.add_geom(name=f"{prefix}_g{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[STRING_R, seg / 2, 0],
                      density=STRING_DENSITY * ms, rgba=list(rgba_tip if tip_seg else rgba),
                      contype=1, conaffinity=1, condim=4, friction=[STRING_FRICTION, 0.005, 0.0001],
                      solref=STRING_SOLREF, solimp=STRING_SOLIMP)
        if tip_seg:
            body.add_site(name=f"{prefix}_tip", pos=[0, 0, seg / 2], size=[0.0008, 0, 0], rgba=[1, 0, 0, 1])
        parent = body


def set_string_shape(model, data, points, prefix="string"):
    """Put the string into the shape of the polyline `points` (n_seg+1 points, seg apart, tail first)."""
    Rs = frames_along(points)
    for i in range(len(Rs)):
        try:
            a = model.jnt_qposadr[model.joint(f"{prefix}_free{i}").id]
            data.qpos[a:a + 3] = (points[i] + points[i + 1]) / 2
            data.qpos[a + 3:a + 7] = mat2quat(Rs[i])
        except KeyError:
            b = model.jnt_qposadr[model.joint(f"{prefix}_j{i}").id]
            data.qpos[b:b + 4] = mat2quat(Rs[i - 1].T @ Rs[i])
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
