r"""kpr_model.py - EXPERIMENTAL refined polyester-string model for knot physics (2026-11-27). Scoped to this folder only;
the baseline (two_mains/string_model.py, its defaults, every shared scene file) is NOT modified. Material constants are
taken from the verbatim copy kpr_string_base.py (= two_mains/string_model.py).

Same string as the baseline: capsule pieces r 0.625 mm, E 4 GPa (bending spring EI / l_mean per joint), friction 0.25,
solref/solimp, armature, per-piece mass rule (mass_scale(seg), gravity compensation -> real net weight), ball joints in
sub-chains joined by stiff welds. Refinements, each switchable for the ablation:

 A  PLASTIC BENDING (elastic - perfectly plastic hinge per joint). Elastic below the yield; the joint's spring reference
    (MuJoCo qpos_spring, the rest orientation) is moved after each step so that the elastic rotation never exceeds
    theta_p = M_p / k. M_p = (4/3) sigma_y r^3 (fully plastic moment of a solid round section). sigma_y = 110 MPa
    (polyester / PET monofilament yield ~2.5-3 % strain at E 4 GPa). Plastic rotation (= permanent curvature) and the
    dissipated energy M_p*|d theta_p| are tracked per joint.
 B  FINER PIECES: any piece lengths along the string (1.5 mm in the knot region). Per-joint stiffness EI / l_mean
    (consistent bending stiffness), per-joint damping c = TAU_KV * k (the same Kelvin-Voigt material time constant as the
    baseline's 2e-4 N m s/rad at 5 mm), sub-chains of 20 pieces in the fine region.
 C  DAMPING: TAU_KV unchanged by default (see the damping note in the results: the baseline already exceeds polyester's
    material loss at every mode above ~2 Hz; no increase is justified).

INITIAL STATE (assisted initialization, physics validation only): the string is BUILT in the placed knot shape. With A on,
this is the stress-free state of a hand-formed polyester knot after elastic springback (the bends are plastic set:
qpos_spring = the built shape). With A off (elastic ablations), the rest shape is reset to STRAIGHT after compiling, i.e.
the full elastic stress of the baseline. The sub-chain welds hold the built relative pose in both cases (they are stiff
joints in every variant; in the fine region they are 3 mm straight pairs).
"""
import math

import mujoco
import numpy as np

import kpr_string_base as SB

R = SB.STRING_R
EI = SB.STRING_E * math.pi * R ** 4 / 4
SIGMA_Y = 110e6                     # Pa
M_P = 4.0 / 3.0 * SIGMA_Y * R ** 3  # N m (fully plastic moment)
TAU_KV = SB.STRING_DAMPING / (EI / 0.005)   # s, baseline joint damping / baseline joint stiffness (5 mm)


def frames(points):
    return SB.frames_along(np.asarray(points, float))


def add_string(spec, points, prefix, chain_len, rgba=(0.98, 0.45, 0.70, 1), rgba_tip=(1.0, 0.2, 0.2, 1), damp_scale=1.0):
    """String through `points` (n+1). chain_len[i] = max pieces of the sub-chain that piece i belongs to (10 coarse,
    20 fine). Returns piece lengths."""
    P = np.asarray(points, float)
    segs = np.linalg.norm(np.diff(P, axis=0), axis=1)
    Rs = frames(P)
    n = len(segs)
    parent, cnt = None, 0
    for i in range(n):
        seg = segs[i]
        ms = SB.mass_scale(seg)
        new = i == 0 or cnt >= chain_len[i]
        if new:
            cnt = 0
            body = spec.worldbody.add_body(name=f"{prefix}_{i}", pos=((P[i] + P[i + 1]) / 2).tolist(),
                                           quat=SB.mat2quat(Rs[i]).tolist(), gravcomp=1.0 - 1.0 / ms)
            fj = body.add_freejoint(name=f"{prefix}_free{i}")
            fj.armature = SB.STRING_ARMATURE
            if i > 0:
                spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=f"{prefix}_weld{i}", name1=f"{prefix}_{i - 1}",
                                  name2=f"{prefix}_{i}", objtype=mujoco.mjtObj.mjOBJ_BODY,
                                  data=[0, 0, -seg / 2, 0, 0, 0, 0, 0, 0, 0, 1], solref=SB.WELD_SOLREF, solimp=SB.WELD_SOLIMP)
                spec.add_exclude(bodyname1=f"{prefix}_{i - 1}", bodyname2=f"{prefix}_{i}")
        else:
            Rr = Rs[i - 1].T @ Rs[i]
            pos = np.array([0, 0, segs[i - 1] / 2]) + Rr @ np.array([0, 0, seg / 2])
            body = parent.add_body(name=f"{prefix}_{i}", pos=pos.tolist(), quat=SB.mat2quat(Rr).tolist(), gravcomp=1.0 - 1.0 / ms)
            k = EI / ((segs[i - 1] + seg) / 2)
            body.add_joint(name=f"{prefix}_j{i}", type=mujoco.mjtJoint.mjJNT_BALL, pos=[0, 0, -seg / 2],
                           stiffness=k, damping=TAU_KV * k * damp_scale, armature=SB.STRING_ARMATURE)
        cnt += 1
        tip = i == n - 1
        body.add_geom(name=f"{prefix}_g{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[R, seg / 2, 0],
                      density=SB.STRING_DENSITY * ms, rgba=list(rgba_tip if tip else rgba),
                      contype=1, conaffinity=1, condim=4, friction=[SB.STRING_FRICTION, 0.005, 0.0001],
                      solref=SB.STRING_SOLREF, solimp=SB.STRING_SOLIMP)
        parent = body
    return segs


# ------------------------------------------------------------------------------------------------ quaternions
def qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.column_stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(a):
    return a * np.array([1, -1, -1, -1.0])


def qlog(q):
    q = q * np.sign(q[:, :1] + 1e-300)
    v = q[:, 1:]
    s = np.linalg.norm(v, axis=1)
    ang = 2 * np.arctan2(s, q[:, 0])
    out = np.zeros_like(v)
    nz = s > 1e-12
    out[nz] = v[nz] / s[nz, None] * ang[nz, None]
    return out


def qexp(e):
    a = np.linalg.norm(e, axis=1)
    out = np.zeros((len(e), 4))
    out[:, 0] = np.cos(a / 2)
    nz = a > 1e-12
    out[nz, 1:] = e[nz] / a[nz, None] * np.sin(a[nz, None] / 2)
    return out


class Joints:
    """The ball joints of the given string prefixes (addresses, stiffness, length)."""

    def __init__(self, m, prefixes):
        js = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL
              and any(m.joint(j).name.startswith(p + "_j") for p in prefixes)]
        self.ids = np.array(js)
        self.adr = np.array([m.jnt_qposadr[j] for j in js])
        self.idx = self.adr[:, None] + np.arange(4)
        self.k = np.array([m.jnt_stiffness[j] for j in js])
        self.lm = EI / self.k
        self.names = [m.joint(j).name for j in js]
        self.built = np.array([m.body_quat[m.jnt_bodyid[j]] for j in js])     # built relative rotation of each joint

    def elastic(self, m, d):
        return qlog(qmul(qconj(m.qpos_spring[self.idx]), d.qpos[self.idx]))

    def set_straight_rest(self, m):
        """Rest = STRAIGHT (the baseline material): the joint rotation that undoes the built bend."""
        m.qpos_spring[self.idx] = qconj(self.built)


class Plasticity:
    """Elastic - perfectly plastic hinge on every ball joint (A). Call after each mj_step."""

    def __init__(self, m, joints, m_p=M_P):
        self.J = joints
        self.th_p = m_p / joints.k
        self.m_p = m_p
        self.q_built = m.qpos_spring[joints.idx].copy()
        self.dissipated = 0.0
        self.max_elastic_moment = 0.0
        self.yield_events = 0

    def update(self, m, d):
        J = self.J
        q = d.qpos[J.idx]
        e = qlog(qmul(qconj(m.qpos_spring[J.idx]), q))
        a = np.linalg.norm(e, axis=1)
        mom = J.k * a
        self.max_elastic_moment = max(self.max_elastic_moment, float(mom.max()))
        y = a > self.th_p
        if np.any(y):
            ec = e[y] * (self.th_p[y] / a[y])[:, None]
            m.qpos_spring[J.idx[y]] = qmul(q[y], qexp(-ec))
            self.dissipated += float(np.sum(self.m_p * (a[y] - self.th_p[y])))
            self.yield_events += int(y.sum())

    def plastic_angle(self, m):
        """Permanent rotation of each joint relative to STRAIGHT (deg) and relative to the built shape."""
        J = self.J
        qs = m.qpos_spring[J.idx]
        straight = np.degrees(np.linalg.norm(qlog(qmul(J.built, qs)), axis=1))
        vs_built = np.degrees(np.linalg.norm(qlog(qmul(qconj(self.q_built), qs)), axis=1))
        return straight, vs_built
