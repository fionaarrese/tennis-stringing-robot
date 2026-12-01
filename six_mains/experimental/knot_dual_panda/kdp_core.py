r"""kdp_core.py - EXPERIMENTAL dual-Panda knot scene, planner and physics runner (2026-11-27). Isolated: shared and
earlier experimental files are only READ (four_mains/scene_fc, main_string/ms_core, knot_physics_refined, knot_anchor_pinch).

Scene = the unchanged machine + racket + Panda 1 (scene_fc.build_spec) + the validated experimental grommet on C15-y
+ the refined string model (tail through C15-y, anchor staple C16-y/C17-y welded in the bed, as knot_physics_refined)
+ PANDA 2: a robot-only copy of the same spec (same Panda, slim V-groove fingers, actuators, finger tendon/coupling),
attached with the prefix 'p2_' on its own floor pedestal (same pedestal size and height as Panda 1). Independent joints,
actuators, controllers and collision geometry; Setting A on both hands.
"""
import json
import math
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "knot_anchor_pinch"))
import kap_model as KP  # noqa: E402  (sets the C15-y site; tail_shape)
T, KS, KM, G, KG = KP.T, KP.KS, KP.KM, KP.G, KP.KG
import ms_core  # noqa: E402
from main_string_run import OPEN, CLOSED_PLAN  # noqa: E402
from slim_gripper import GRASP_CMD  # noqa: E402

SIX = HERE.parents[1]
CK = SIX / "checkpoints" / "knot_dual_panda"
RES = HERE / "results"
VID = SIX.parent / "research_videos" / "knot_dual_panda"
UA = KP.UA
PED_HALF = 0.15
LOOSE_N = 1.0
ANCHOR_N = 1.0
GRIP_SLIP = 0.001
MIN_GRIP_N = 2.0
SPEED = 0.010


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def yaw_quat(yaw):
    return [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


# ================================================================================================= scene
def robot_child_spec():
    """the Panda (slim gripper) alone, from the unchanged scene spec."""
    s = KS.scene_fc.build_spec(with_string=False)
    keep_act = {f"actuator{i}" for i in range(1, 9)}
    for a in list(s.actuators):
        if a.name not in keep_act:
            s.delete(a)
    for e in list(s.equalities):
        if e.name != "":
            s.delete(e)
    for k in list(s.keys):
        s.delete(k)
    for x in list(s.excludes):
        if "pedestal" in x.bodyname1 or "pedestal" in x.bodyname2 or x.bodyname1.startswith(("tf7000", "fc_")):
            s.delete(x)
    for c in list(s.cameras):
        s.delete(c)
    for b in list(s.worldbody.bodies):
        if b.name != "link0":
            s.delete(b)
    for g in list(s.worldbody.geoms):
        s.delete(g)
    for st in list(s.worldbody.sites):
        s.delete(st)
    for li in list(s.worldbody.lights):
        s.delete(li)
    for c in list(s.worldbody.cameras):
        s.delete(c)
    b = s.body("link0")
    b.pos, b.quat = [0, 0, 0], [1, 0, 0, 0]
    # flatten (the nested menagerie spec keeps its own 'home' keyframe, which would clash on attach) and drop keys
    import re
    s2 = mujoco.MjSpec.from_string(re.sub(r"<keyframe>.*?</keyframe>", "", s.to_xml(), flags=re.S))
    for k in list(s2.keys):
        s2.delete(k)
    return s2


_KEY = {}


def _base_key():
    if not _KEY:
        m = KS.scene_fc.build_spec(with_string=False).compile()
        _KEY.update(qpos=m.key_qpos[0].copy(), ctrl=m.key_ctrl[0].copy(), link0=m.body_pos[m.body("link0").id].copy())
    return _KEY


def build_dual(F, tail_pts, anchor_pts, base2, yaw2, strings=True, bz2=None):
    key = _base_key()
    spec = KS.scene_fc.build_spec(with_string=False)
    for k in list(spec.keys):
        spec.delete(k)
    m0 = KS.scene_fc.build_spec(with_string=False).compile()
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = m0.key_qpos[0]
    mujoco.mj_forward(m0, d0)
    b = m0.body("racket").id
    Rb, pb = d0.xmat[b].reshape(3, 3).copy(), d0.xpos[b].copy()
    if strings:
        KG.INFO = KG.add(spec, F.hole, F.w, Rb, pb)
    bz = float(key["link0"][2]) if bz2 is None else float(bz2)
    fr = spec.worldbody.add_frame(pos=[base2[0], base2[1], bz], quat=yaw_quat(yaw2))
    spec.attach(robot_child_spec(), frame=fr, prefix="p2_")
    ped = spec.worldbody.add_body(name="p2_pedestal", pos=[base2[0], base2[1], bz / 2])
    ped.add_geom(name="p2_pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PED_HALF, PED_HALF, bz / 2],
                 rgba=[0.35, 0.36, 0.4, 1], contype=3, conaffinity=3)
    spec.add_exclude(bodyname1="p2_pedestal", bodyname2="p2_link0")
    spec.option.timestep = KS.DT
    spec.option.noslip_iterations = KS.NOSLIP
    spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    if strings:
        KM.add_string(spec, tail_pts, "tail", KS.chain_lengths(tail_pts, 0.0015))
        KM.add_string(spec, anchor_pts, "anchor", [20] * (len(anchor_pts) - 1), rgba=(0.30, 0.75, 1.0, 1),
                      rgba_tip=(0.30, 0.75, 1.0, 1))
        na = len(anchor_pts) - 1
        for body, name in (("tail_0", "kpr_clamp"), ("anchor_0", "kpr_anchor0"), (f"anchor_{na - 1}", "kpr_anchor1")):
            spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=name, name1="world", name2=body, objtype=mujoco.mjtObj.mjOBJ_BODY,
                              data=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], solref=KM.SB.WELD_SOLREF, solimp=KM.SB.WELD_SOLIMP)
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[:KS.NQ_MACHINE] = key["qpos"][:KS.NQ_MACHINE]
    for i in range(m.nu):
        if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            d.ctrl[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
    for i in range(m.neq):
        d.eq_active[i] = m.eq_active0[i]
    mujoco.mj_forward(m, d)
    return m, d


def set_p2_base(m, base2, yaw2, bz=None):
    """move Panda 2 and its pedestal (bz: link0 height = pedestal top, m)."""
    b = m.body("p2_link0").id
    m.body_pos[b, :2] = base2
    m.body_quat[b] = yaw_quat(yaw2)
    p = m.body("p2_pedestal").id
    m.body_pos[p, :2] = base2
    if bz is not None:
        m.body_pos[b, 2] = bz
        m.body_pos[p, 2] = bz / 2
        g = m.geom("p2_pedestal").id
        m.geom_size[g, 2] = bz / 2
        m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))


# ================================================================================================= arms / planner
class Arm(ms_core.Arm):
    """ms_core.Arm (IK of the pad site) for the Panda with the given name prefix ('' = Panda 1, 'p2_' = Panda 2)."""

    def __init__(self, model, prefix=""):
        self.model = model
        self.prefix = prefix
        jids = [model.joint(f"{prefix}joint{i}").id for i in range(1, 8)]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.fadr = np.array([model.jnt_qposadr[model.joint(f"{prefix}finger_joint{i}").id] for i in (1, 2)])
        self.lower, self.upper = model.jnt_range[jids, 0].copy(), model.jnt_range[jids, 1].copy()
        self.site = model.site(f"{prefix}pad").id
        self.home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
        rng = np.random.default_rng(0 if not prefix else 7)
        self.seeds = [self.home] + [rng.uniform(self.lower, self.upper) for _ in range(16)]
        self.data = mujoco.MjData(model)


def rot(sdir, z):
    z = z - sdir * (z @ sdir)
    z /= np.linalg.norm(z)
    return np.column_stack([sdir, np.cross(z, sdir), z])


def slerp(Ra, Rb, s):
    Rr = Ra.T @ Rb
    ang = math.acos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return Ra.copy()
    ax = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
    if np.linalg.norm(ax) < 1e-9:
        w, v = np.linalg.eigh((Rr + Rr.T) / 2)
        ax = v[:, np.argmax(w)]
    ax /= np.linalg.norm(ax)
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    a = ang * s
    return Ra @ (np.eye(3) + math.sin(a) * Kx + (1 - math.cos(a)) * Kx @ Kx)


def held_R(sdir, R_prev):
    z = R_prev[:, 2]
    if np.linalg.norm(z - sdir * (z @ sdir)) < 0.2:
        z = R_prev[:, 1]
    return rot(sdir, z)


def ang_deg(Ra, Rb):
    return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


class Planner:
    """IK on the string-free dual model (light), collision checks in the full dual model on a given string state.
    Arms: 1 = Panda 1 (prefix ''), 2 = Panda 2 ('p2_')."""

    def __init__(self, m_full, d_ref, m_light):
        self.m, self.mL = m_full, m_light
        self.d_ref = d_ref
        self.dc = mujoco.MjData(m_full)
        self.arm = {1: Arm(m_light, ""), 2: Arm(m_light, "p2_")}
        self.full = {1: Arm(m_full, ""), 2: Arm(m_full, "p2_")}
        m = m_full
        self.root = {1: m.body("link0").id, 2: m.body("p2_link0").id}
        self.rbody = {k: {b for b in range(m.nbody) if m.body_rootid[b] == r} for k, r in self.root.items()}
        self.rgeom = {k: {g for g in range(m.ngeom) if m.geom_bodyid[g] in bs and (m.geom_contype[g] | m.geom_conaffinity[g])}
                      for k, bs in self.rbody.items()}
        self.fing = {k: {g for g in self.rgeom[k] if "finger" in m.body(m.geom_bodyid[g]).name} for k in (1, 2)}
        self.tail = {g for g in range(m.ngeom) if m.geom(g).name.startswith("tail_g")}
        self.anchor = {g for g in range(m.ngeom) if m.geom(g).name.startswith("anchor_g")}
        self.solids = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and g not in self.rgeom[1]
                       and g not in self.rgeom[2] and g not in self.tail and g not in self.anchor and m.geom(g).name != "floor"]
        self.floor = m.geom("floor").id
        self.ft = np.zeros(6)
        rng = np.random.default_rng(3)
        self.rand = {k: [rng.uniform(self.arm[k].lower, self.arm[k].upper) for _ in range(8)] for k in (1, 2)}
        self.cfg = {1: (self.arm[1].home.copy(), OPEN), 2: (self.arm[2].home.copy(), OPEN)}   # the other arm's pose

    # ---- state -----------------------------------------------------------------------------------------
    def set_cfg(self, cfg):
        dc = self.dc
        dc.qpos[:] = self.d_ref.qpos
        for k, (q, f) in cfg.items():
            dc.qpos[self.full[k].qadr] = q
            dc.qpos[self.full[k].fadr] = f
        try:
            mujoco.mj_forward(self.m, dc)
            return True
        except mujoco.FatalError:
            self.dc = mujoco.MjData(self.m)
            return False

    def collide(self, k, q, finger, tail_ok=False, other=None):
        """reason or None for arm k at (q, finger) with the other arm at self.cfg (or `other`). tail_ok: arm k's
        fingers may touch the tail (grasp); every other robot-tail contact counts (live string state)."""
        cfg = dict(self.cfg)
        if other is not None:
            cfg.update(other)
        cfg[k] = (q, finger)
        if not self.set_cfg(cfg):
            return "arm deep in solids"
        m, dc = self.m, self.dc
        for c in dc.contact[:dc.ncon]:
            g1, g2 = c.geom1, c.geom2
            a1 = 1 if g1 in self.rgeom[1] else (2 if g1 in self.rgeom[2] else 0)
            a2 = 1 if g2 in self.rgeom[1] else (2 if g2 in self.rgeom[2] else 0)
            if not (a1 or a2):
                continue
            if a1 and a2:
                if a1 != a2:
                    return f"Panda 1 - Panda 2 ({m.body(m.geom_bodyid[g1]).name} / {m.body(m.geom_bodyid[g2]).name})"
                if a1 == k:
                    return "self"
                continue
            r, o, a = (g1, g2, a1) if a1 else (g2, g1, a2)
            if m.geom_bodyid[r] == self.root[a]:
                continue
            if o in self.tail:
                if self.tail_check == "ignore" or (r in self.fing[a] and (tail_ok and a == k or a in self.holding)):
                    continue
                return f"{'P1' if a == 1 else 'P2'} {m.body(m.geom_bodyid[r]).name} touches the tail"
            if o in self.anchor:
                return f"{'P1' if a == 1 else 'P2'} {m.body(m.geom_bodyid[r]).name} on the anchor"
            return f"{'P1' if a == 1 else 'P2'} {m.body(m.geom_bodyid[r]).name} on {m.geom(o).name}"
        return None

    tail_check = "live"           # 'ignore' for the pre-physics placement search
    holding = set()               # arms whose fingers hold the tail (their finger-tail contacts are fine)

    def clearance(self, cfg, rad=0.05):
        """min distances: robot - frame/machine/grommet, robot - anchor, Panda 1 - Panda 2 (mm)."""
        self.set_cfg(cfg)
        m, dc = self.m, self.dc
        out = {}

        def mind(A, B):
            best, who = rad, None
            for r in A:
                for g in B:
                    if np.linalg.norm(dc.geom_xpos[g] - dc.geom_xpos[r]) - m.geom_rbound[g] - m.geom_rbound[r] > rad:
                        continue
                    x = mujoco.mj_geomDistance(m, dc, r, g, rad, self.ft)
                    if x < best:
                        best, who = x, (m.geom(r).name or m.body(m.geom_bodyid[r]).name, m.geom(g).name or m.body(m.geom_bodyid[g]).name)
            return round(best * 1000, 1), who
        rob = [g for k in (1, 2) for g in self.rgeom[k] if m.geom_bodyid[g] != self.root[k]]
        out["robot_frame_machine"] = mind(rob, self.solids)
        out["robot_anchor"] = mind(rob, sorted(self.anchor))
        out["panda1_panda2"] = mind([g for g in self.rgeom[1] if m.geom_bodyid[g] != self.root[1]],
                                    [g for g in self.rgeom[2] if m.geom_bodyid[g] != self.root[2]])
        return out

    # ---- IK --------------------------------------------------------------------------------------------
    def ik(self, k, pad, R, seeds, iters=300):
        a = self.arm[k]
        for s in seeds:
            q, pe, ae = a.solve(s, pad, R, iters=iters)
            if a.good(pe, ae):
                return q
        return None

    def ik_cont(self, k, pad, R, q0, jump=0.35):
        q = self.ik(k, pad, R, [q0])
        if q is None or np.max(np.abs(q - q0)) > jump:
            return None
        return q

    def poses(self, k, pad, sdir, finger, step=15, nmax=6, extra_seeds=(), tail_ok=False, zs=None):
        e1 = np.cross(sdir, [0.0, 0.0, 1.0]) if abs(sdir[2]) < 0.9 else np.cross(sdir, [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(sdir, e1)
        if zs is None:
            zs = [math.cos(math.radians(a_)) * e1 + math.sin(math.radians(a_)) * e2 for a_ in np.arange(0, 360, step)]
        out, why = [], {}
        for z in zs:
            R = rot(sdir, z)
            for s in list(extra_seeds) + self.arm[k].seeds[:3] + self.rand[k]:
                q, pe, ae = self.arm[k].solve(s, pad, R, iters=300)
                if not self.arm[k].good(pe, ae):
                    continue
                h = self.collide(k, q, finger, tail_ok=tail_ok)
                if h is None:
                    out.append((R[:, 2], R, q))
                    break
                why[h[:60]] = why.get(h[:60], 0) + 1
            if len(out) >= nmax:
                break
        return out, why

    def move(self, k, q, pad0, pad1, R0, R1, finger, step_mm=3.0, tail_ok=False):
        ang = ang_deg(R0, R1)
        n = max(2, int(math.ceil(np.linalg.norm(pad1 - pad0) * 1000 / step_mm)), int(ang / 3))
        qs = [q]
        for i in range(1, n + 1):
            s = i / n
            q2 = self.ik_cont(k, pad0 + (pad1 - pad0) * s, slerp(R0, R1, s), q)
            if q2 is None:
                return q, qs, f"no continuous IK at {i}/{n}"
            h = self.collide(k, q2, finger, tail_ok=tail_ok)
            if h:
                return q, qs, h
            q = q2
            qs.append(q)
        return q, qs, None

    def path(self, k, q0, q1, finger, n=16):
        for i in range(1, n + 1):
            h = self.collide(k, q0 + (q1 - q0) * i / n, finger)
            if h:
                return f"joint path: {h}"
        return None


# ================================================================================================= physics runner
class ArmState:
    def __init__(self, m, k, prefix):
        self.k, self.prefix = k, prefix
        self.name = "Panda 1" if k == 1 else "Panda 2"
        self.qadr = np.array([m.jnt_qposadr[m.joint(f"{prefix}joint{i}").id] for i in range(1, 8)])
        self.fadr = np.array([m.jnt_qposadr[m.joint(f"{prefix}finger_joint{i}").id] for i in (1, 2)])
        self.act = np.array([m.actuator(f"{prefix}actuator{i}").id for i in range(1, 9)])
        self.pad_site = m.site(f"{prefix}pad").id
        root = m.body(f"{prefix}link0").id
        bodies = {b for b in range(m.nbody) if m.body_rootid[b] == root}
        self.geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies}
        self.base_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == root}
        self.fingers_g = {s: {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"{prefix}{s}_finger").id}
                          for s in ("left", "right")}
        self.fset = self.fingers_g["left"] | self.fingers_g["right"]
        self.q_cmd = None
        self.f_cmd = OPEN
        self.closing = False
        self.holding = False
        self.R = None


class DualRun(T.Test):
    """two Pandas + refined string + grommet; per-physics-step monitor (kpr/ktr limits) + Panda-Panda contact stop."""

    def __init__(self, tail_pts, tag, base2, yaw2, variant="dual", bz2=None):
        self.variant, self.tag = variant, tag
        F = self.F = KS.Frame()
        self.knot, self.expect = "parnell", None
        self.pts0 = tail_pts
        self.apts0 = KS.chords_var(KS.anchor_curve(F), lambda a: KS.ANCHOR_SEG)
        m, d = self.m, self.d = build_dual(F, tail_pts, self.apts0, base2, yaw2, bz2=bz2)
        self.base2, self.yaw2, self.bz2 = base2, yaw2, bz2
        self.J = KM.Joints(m, ["tail", "anchor"])
        self.plast = KM.Plasticity(m, self.J)
        self.tg, self.ag = self._geoms("tail"), self._geoms("anchor")
        self.n = len(self.tg)
        segs = np.linalg.norm(np.diff(tail_pts, axis=0), axis=1)
        self.arc_c = {g: a for g, a in zip(self.tg, np.cumsum(segs) - segs / 2)}
        asegs = np.linalg.norm(np.diff(self.apts0, axis=0), axis=1)
        self.arc_c.update({g: 10 + a for g, a in zip(self.ag, np.cumsum(asegs) - asegs / 2)})
        self.str = set(self.tg) | set(self.ag)
        self.tset, self.aset = set(self.tg), set(self.ag)
        self.racket = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col")}
        self.gromm = {g for g in range(m.ngeom) if m.geom(g).name.startswith("grommet_")}
        self.A = {1: ArmState(m, 1, ""), 2: ArmState(m, 2, "p2_")}
        self.robot = self.A[1].geoms | self.A[2].geoms
        for a in self.A.values():
            for g in a.fset:                                     # Setting A on both hands
                m.geom_priority[g] = 1
                m.geom_solref[g] = (0.002, 2.0)
            a.q_cmd = d.qpos[a.qadr].copy()
        self.floor = m.geom("floor").id
        self.tip_body = m.body(f"tail_{self.n - 1}").id
        self.in_body = m.body("tail_0").id
        self.eq_clamp = m.equality("kpr_clamp").id
        self.dir_tip = KS.unit(tail_pts[-1] - tail_pts[-2])
        self.din = KS.unit(F.hole["dir"])
        self.mon = {"max_ss_overlap_mm": 0.0, "max_ss_where": None, "max_racket_overlap_mm": 0.0, "max_machine_overlap_mm": 0.0,
                    "max_ss_force_N": 0.0, "max_racket_force_N": 0.0, "max_speed_mm_s": 0.0,
                    "max_grommet_overlap_mm": 0.0, "max_grommet_force_N": 0.0, "max_racket_where": None,
                    "max_open_hand_on_tail_N": 0.0, "max_robot_on_anchor_N": 0.0, "max_grip_N": 0.0,
                    "max_finger_tail_overlap_mm": 0.0, "panda_panda_contacts": 0, "max_slip_mm": 0.0}
        self.log, self.f6, self._v = [], np.zeros(6), 0.0
        self.rec = None
        self._k = 0
        mL = build_dual(F, None, None, base2, yaw2, strings=False, bz2=bz2)[0]
        self.P = Planner(m, d, mL)

    # ---- monitor -------------------------------------------------------------------------------------------
    def step(self, label):
        m, d = self.m, self.d
        for a in self.A.values():
            d.ctrl[a.act[:7]] = a.q_cmd
            d.ctrl[a.act[7]] = a.f_cmd
        mujoco.mj_step(m, d)
        self.plast.update(m, d)
        if not np.all(np.isfinite(d.qpos)):
            raise T.Stop(f"NaN during '{label}'")
        mo = self.mon
        for i in range(d.ncon):
            c = d.contact[i]
            a_, b_ = c.geom1, c.geom2
            ka = 1 if a_ in self.A[1].geoms else (2 if a_ in self.A[2].geoms else 0)
            kb = 1 if b_ in self.A[1].geoms else (2 if b_ in self.A[2].geoms else 0)
            ov = -c.dist
            if ka or kb:
                if ka and kb:
                    if ka != kb:
                        mo["panda_panda_contacts"] += 1
                        raise T.Stop(f"PANDA-PANDA contact {m.body(m.geom_bodyid[a_]).name} / {m.body(m.geom_bodyid[b_]).name} during '{label}'")
                    continue
                r_, o, k = (a_, b_, ka) if ka else (b_, a_, kb)
                A = self.A[k]
                if r_ in A.base_geoms:
                    continue
                if o in self.str:
                    mujoco.mj_contactForce(m, d, i, self.f6)
                    f = float(self.f6[0])
                    if o in self.aset:
                        mo["max_robot_on_anchor_N"] = max(mo["max_robot_on_anchor_N"], round(f, 3))
                        if f > ANCHOR_N:
                            raise T.Stop(f"{A.name} ({m.body(m.geom_bodyid[r_]).name}) presses on the anchor {f:.2f} N during '{label}'")
                    elif r_ in A.fset:
                        mo["max_finger_tail_overlap_mm"] = max(mo["max_finger_tail_overlap_mm"], round(ov * 1000, 3))
                        if ov > T.OVERLAP:
                            raise T.Stop(f"{A.name} finger-string overlap {ov * 1000:.3f} mm during '{label}'")
                        if A.f_cmd >= OPEN - 1e-9 and not A.closing:
                            mo["max_open_hand_on_tail_N"] = max(mo["max_open_hand_on_tail_N"], round(f, 3))
                            if f > LOOSE_N:
                                raise T.Stop(f"{A.name} open hand presses on the tail {f:.2f} N during '{label}'")
                    else:
                        mo["max_open_hand_on_tail_N"] = max(mo["max_open_hand_on_tail_N"], round(f, 3))
                        if f > LOOSE_N:
                            raise T.Stop(f"{A.name} link {m.body(m.geom_bodyid[r_]).name} presses on the tail {f:.2f} N during '{label}'")
                    continue
                if o == self.floor:
                    continue
                raise T.Stop(f"{A.name} contact: {m.body(m.geom_bodyid[r_]).name} on {m.geom(o).name or m.body(m.geom_bodyid[o]).name} during '{label}'")
            sa, sb = a_ in self.str, b_ in self.str
            if not (sa or sb):
                continue
            if sa and sb:
                same = (a_ in self.tset) == (b_ in self.tset)
                if same and abs(self.arc_c[a_] - self.arc_c[b_]) < 0.004:
                    continue
                mujoco.mj_contactForce(m, d, i, self.f6)
                mo["max_ss_force_N"] = max(mo["max_ss_force_N"], round(float(self.f6[0]), 3))
                if ov * 1000 > mo["max_ss_overlap_mm"]:
                    mo["max_ss_overlap_mm"] = round(ov * 1000, 3)
                    mo["max_ss_where"] = [m.geom(a_).name, m.geom(b_).name, label, round(float(d.time), 4)]
                if ov > T.OVERLAP:
                    raise T.Stop(f"string-string overlap {ov * 1000:.3f} mm ({m.geom(a_).name}/{m.geom(b_).name}) during '{label}'")
            else:
                o, s_ = (b_, a_) if sa else (a_, b_)
                if o == self.floor:
                    continue
                if o in self.racket or o in self.gromm:
                    mujoco.mj_contactForce(m, d, i, self.f6)
                    fk = "max_racket_force_N" if o in self.racket else "max_grommet_force_N"
                    mo[fk] = max(mo[fk], round(float(self.f6[0]), 3))
                key = "max_racket_overlap_mm" if o in self.racket else ("max_grommet_overlap_mm" if o in self.gromm else "max_machine_overlap_mm")
                if key == "max_racket_overlap_mm" and ov * 1000 > mo[key]:
                    mo["max_racket_where"] = [m.geom(o).name, m.geom(s_).name, np.round(self.F.local(c.pos)[0] * 1000, 1).tolist(), label]
                mo[key] = max(mo[key], round(ov * 1000, 3))
                if ov > T.OVERLAP:
                    raise T.Stop(f"string-{key.split('_')[1]} overlap {ov * 1000:.3f} mm on {m.geom(o).name} by {m.geom(s_).name} during '{label}'")
        if self.rec is not None and self._k % 100 == 0:
            self.frame(label)
        self._k += 1

    # ---- primitives ---------------------------------------------------------------------------------------
    def sync_planner(self):
        P = self.P
        P.d_ref = self.d
        P.cfg = {k: (a.q_cmd.copy(), CLOSED_PLAN if a.holding else a.f_cmd) for k, a in self.A.items()}
        P.holding = {k for k, a in self.A.items() if a.holding} | getattr(self, "allow_tail", set())

    def pad(self, k):
        return self.d.site_xpos[self.A[k].pad_site].copy()

    def K_pad(self, k):
        return self.P.arm[k].fk(self.A[k].q_cmd)

    def wait(self, t_, label):
        for _ in range(int(round(t_ / KS.DT))):
            self.step(label)

    def joint_move(self, k, q1, label, vmax=0.4, settle=0.1):
        A = self.A[k]
        q0 = A.q_cmd.copy()
        self.sync_planner()
        h = self.P.path(k, q0, q1, CLOSED_PLAN if A.holding else A.f_cmd)
        if h:
            raise T.Stop(f"planner: {h} during '{label}'")
        dur = max(0.4, float(np.max(np.abs(q1 - q0))) / vmax)
        n = int(round(dur / KS.DT))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            A.q_cmd = q0 + (q1 - q0) * s
            self.step(label)
        self.wait(settle, label)

    def fingers(self, k, target, label, ramp=0.3, wait=0.1):
        A = self.A[k]
        f0 = A.f_cmd
        n = int(round(ramp / KS.DT))
        for i in range(1, n + 1):
            A.f_cmd = f0 + (target - f0) * i / n
            self.step(label)
        A.f_cmd = target
        self.wait(wait, label)

    def finger_forces(self, k):
        m, d = self.m, self.d
        A = self.A[k]
        out = {"left": 0.0, "right": 0.0}
        net = np.zeros(3)
        for i in range(d.ncon):
            c = d.contact[i]
            for s, gs in A.fingers_g.items():
                if (c.geom1 in gs and c.geom2 in self.tset) or (c.geom2 in gs and c.geom1 in self.tset):
                    mujoco.mj_contactForce(m, d, i, self.f6)
                    out[s] += float(self.f6[0])
                    fw = c.frame.reshape(3, 3).T @ self.f6[:3]
                    net += fw if c.geom2 in gs else -fw
        return out, net

    def grasp(self, k, label):
        A = self.A[k]
        A.closing = True
        try:
            self.fingers(k, GRASP_CMD, label, ramp=0.5, wait=0.2)
        finally:
            A.closing = False
        f, _ = self.finger_forces(k)
        self.mon["max_grip_N"] = max(self.mon["max_grip_N"], round(min(f.values()), 2))
        if min(f.values()) < MIN_GRIP_N:
            raise T.Stop(f"{label}: {A.name} did not grip the string ({f})")
        A.holding = True
        A.grip_arc = self.arc_at_pad(k)
        return {kk: round(v, 2) for kk, v in f.items()}

    def release(self, k, label):
        A = self.A[k]
        A.closing = True
        try:
            self.fingers(k, CLOSED_PLAN, label + ": ease", ramp=0.3, wait=0.1)
            A.holding = False
            self.fingers(k, OPEN, label + ": open", ramp=0.4, wait=0.2)
        finally:
            A.closing = False

    def check_slip(self, label):
        for k, A in self.A.items():
            if A.holding:
                s = abs(self.arc_at_pad(k) - A.grip_arc)
                self.mon["max_slip_mm"] = max(self.mon["max_slip_mm"], round(s * 1000, 3))
                if s > GRIP_SLIP:
                    raise T.Stop(f"{A.name} grip slip {s * 1000:.2f} mm during '{label}'")

    def carts(self, k, p1, R1, label, speed=SPEED, step_mm=2.0, stop_force=None, stop_fn=None):
        """pad of arm k straight to p1, orientation slerped to R1; IK continuous on the light model; every pose
        collision-checked against the live string state and the other arm (re-planned at the call)."""
        A = self.A[k]
        P = self.P
        self.sync_planner()
        q = A.q_cmd.copy()
        p0, R0 = P.arm[k].fk(q)
        dist = float(np.linalg.norm(p1 - p0))
        n = max(1, int(math.ceil(dist * 1000 / step_mm)), int(ang_deg(R0, R1) / 2))
        steps = max(1, int(round(max(dist / n / speed, 0.02) / KS.DT)))
        fin = CLOSED_PLAN if A.holding else A.f_cmd
        stopped, i = None, 0
        for i in range(1, n + 1):
            s = i / n
            q2 = P.ik_cont(k, p0 + (p1 - p0) * s, slerp(R0, R1, s), q)
            if q2 is None:
                for seed in [q] + P.rand[k]:
                    qq, pe, ae = P.arm[k].solve(seed, p0 + (p1 - p0) * s, slerp(R0, R1, s), iters=400)
                    if P.arm[k].good(pe, ae) and np.max(np.abs(qq - q)) < 0.6 and not P.path(k, q, qq, fin, n=8):
                        q2 = qq
                        break
            if q2 is None:
                raise T.Stop(f"planner: no continuous IK for {A.name} during '{label}' at {i}/{n}")
            if i % 2 == 0 or i == n:
                P.d_ref = self.d
                h = P.collide(k, q2, fin)
                if h:
                    raise T.Stop(f"planner: {h} during '{label}' at {i}/{n}")
            q0 = q
            for j in range(1, steps + 1):
                A.q_cmd = q0 + (q2 - q0) * j / steps
                self.step(label)
            q = q2
            if i % 3 == 0:
                self.check_slip(label)
            if stop_force is not None:
                f = float(np.linalg.norm(self.finger_forces(k)[1]))
                self.max_pull = max(getattr(self, "max_pull", 0.0), f)
                if f > stop_force:
                    stopped = {"at_step": i, "of": n, "pull_N": round(f, 2), "why": "force"}
                    break
            if stop_fn is not None and i % 2 == 0 and stop_fn():
                stopped = {"at_step": i, "of": n, "why": "condition"}
                break
        A.R = slerp(R0, R1, i / n)
        self.check_slip(label)
        return stopped

    def carts2(self, moves, label, speed=SPEED, step_mm=2.0):
        """SYNCHRONIZED Cartesian move of both arms: moves = {k: (p1, R1)}; both pads move along straight lines
        (orientation slerped) in the same number of steps; IK continuous per arm; every step collision-checked for each
        arm against the other arm's NEW pose and the live string; grip slip checked for every holding arm."""
        P = self.P
        self.sync_planner()
        st = {}
        for k, (p1, R1) in moves.items():
            q = self.A[k].q_cmd.copy()
            p0, R0 = P.arm[k].fk(q)
            st[k] = [q, p0, R0, p1, R1]
        dist = max(float(np.linalg.norm(v[3] - v[1])) for v in st.values())
        ang = max(ang_deg(v[2], v[4]) for v in st.values())
        n = max(1, int(math.ceil(dist * 1000 / step_mm)), int(ang / 2))
        steps = max(1, int(round(max(dist / n / speed, 0.02) / KS.DT)))
        for i in range(1, n + 1):
            s_ = i / n
            new = {}
            for k, (q, p0, R0, p1, R1) in st.items():
                q2 = P.ik_cont(k, p0 + (p1 - p0) * s_, slerp(R0, R1, s_), q)
                if q2 is None:
                    raise T.Stop(f"planner: no continuous IK for {self.A[k].name} during '{label}' at {i}/{n}")
                new[k] = q2
            if i % 2 == 0 or i == n:
                P.d_ref = self.d
                cfg = {k: (new.get(k, a.q_cmd), CLOSED_PLAN if a.holding else a.f_cmd) for k, a in self.A.items()}
                for k in new:
                    h = P.collide(k, new[k], cfg[k][1], other={kk: v for kk, v in cfg.items() if kk != k})
                    if h:
                        raise T.Stop(f"planner: {h} during '{label}' at {i}/{n}")
            q0 = {k: st[k][0] for k in new}
            for j in range(1, steps + 1):
                for k in new:
                    self.A[k].q_cmd = q0[k] + (new[k] - q0[k]) * j / steps
                self.step(label)
            for k in new:
                st[k][0] = new[k]
            if i % 3 == 0:
                self.check_slip(label)
        for k, v in st.items():
            self.A[k].R = v[4]
        self.check_slip(label)

    # ---- string geometry ----------------------------------------------------------------------------------
    def tail(self):
        return self.pts("tail")

    def arc_at_point(self, p):
        P = self.tail()
        seg = np.diff(P, axis=0)
        L2 = (seg ** 2).sum(1)
        u = np.clip(((p - P[:-1]) * seg).sum(1) / L2, 0, 1)
        dist = np.linalg.norm(P[:-1] + seg * u[:, None] - p, axis=1)
        i = int(np.argmin(dist))
        arc = np.concatenate([[0], np.cumsum(np.sqrt(L2))])
        return float(arc[i] + u[i] * math.sqrt(L2[i]))

    def arc_at_pad(self, k):
        return self.arc_at_point(self.pad(k))

    def total_arc(self):
        return float(np.sum(np.linalg.norm(np.diff(self.tail(), axis=0), axis=1)))

    def point_at_arc(self, s):
        P = self.tail()
        acc = 0.0
        for a, b in zip(P[:-1], P[1:]):
            L_ = np.linalg.norm(b - a)
            if acc + L_ >= s:
                return a + (b - a) * (s - acc) / L_, unit(b - a)
            acc += L_
        return P[-1], unit(P[-1] - P[-2])

    def point_from_tip(self, s):
        p, t = self.point_at_arc(self.total_arc() - s)
        return p, t                                        # t points toward the tip

    def tip_local(self):
        return np.round(self.F.local(self.tail()[-1])[0] * 1000, 1).tolist()

    def L(self, u, v, w):
        return self.F.world(np.array([[u, v, w]]) * 1e-3)[0]

    def loc(self, x):
        return np.round(self.F.local(x)[0] * 1000, 1).tolist()

    def status(self, label, quiet=False):
        r = self.metrics(label)
        r["monitor"] = dict(self.mon)
        for k in (1, 2):
            f, net = self.finger_forces(k)
            r[f"P{k}"] = {"pad_local_mm": self.loc(self.pad(k)), "finger_N": {kk: round(v, 2) for kk, v in f.items()},
                          "string_on_hand_N": round(float(np.linalg.norm(net)), 3), "holding": self.A[k].holding}
        self.log.append(r)
        if not quiet:
            print(json.dumps({kk: r.get(kk) for kk in ("label", "t", "signature", "tip_local_mm", "P1", "P2", "speed_mm_s",
                                                         "arc_inner_to_mouth_mm")}, default=str),
                  "| rk", self.mon["max_racket_overlap_mm"], "gr", self.mon["max_grommet_overlap_mm"], "ss", self.mon["max_ss_overlap_mm"],
                  "slip", self.mon["max_slip_mm"], flush=True)
        return r

    # ---- io / images ----------------------------------------------------------------------------------------
    def save(self, name):
        CK.mkdir(parents=True, exist_ok=True)
        d, m = self.d, self.m
        with open(CK / f"{self.variant}{self.tag}_{name}.pkl", "wb") as f:
            pickle.dump({"qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "time": d.time, "eq_active": d.eq_active.copy(),
                         "qpos_spring": m.qpos_spring.copy(), "ctrl": d.ctrl.copy(), "act": d.act.copy(),
                         "arms": {k: {"q_cmd": a.q_cmd, "f_cmd": a.f_cmd, "holding": a.holding, "R": a.R,
                                      "grip_arc": getattr(a, "grip_arc", None)} for k, a in self.A.items()},
                         "pts0": self.pts0, "apts0": self.apts0, "base2": self.base2, "yaw2": self.yaw2,
                         "plastic_dissipated": self.plast.dissipated, "mon": dict(self.mon),
                         "allow_tail": sorted(getattr(self, "allow_tail", set()))}, f)
        self.shot2(name)

    def load(self, name, tag=None):
        with open(CK / f"{self.variant}{tag or self.tag}_{name}.pkl", "rb") as f:
            s = pickle.load(f)
        d, m = self.d, self.m
        d.qpos[:], d.qvel[:], d.time = s["qpos"], s["qvel"], s["time"]
        d.eq_active[:] = s["eq_active"]
        m.qpos_spring[:] = s["qpos_spring"]
        d.ctrl[:] = s["ctrl"]
        if d.act.size:
            d.act[:] = s["act"]
        for k, a in self.A.items():
            st = s["arms"][k]
            a.q_cmd, a.f_cmd, a.holding, a.R = np.array(st["q_cmd"]), st["f_cmd"], st["holding"], st["R"]
            a.grip_arc = st["grip_arc"]
        self.plast.dissipated = s["plastic_dissipated"]
        self.allow_tail = set(s.get("allow_tail", []))
        if "allow_tail" not in s and self.A[2].f_cmd < OPEN - 1e-6 and not self.A[2].holding:
            self.allow_tail = {2}                               # older checkpoints: Panda 2 in guide mode
        mujoco.mj_forward(m, d)

    def shot2(self, name, out=False):
        try:
            import imageio.v2 as iio
            m, d = self.m, self.d
            if not hasattr(self, "_ren"):
                self._ren = mujoco.Renderer(m, 480, 640)
            imgs = []
            w = self.F.w
            az = float(np.degrees(np.arctan2(-w[1], -w[0])))
            for el, dist, look, dz in ((-12, 0.20, self.F.O + self.F.v * -0.03, 0), (-30, 1.6, self.F.O + self.F.v * -0.1, 35)):
                cam = mujoco.MjvCamera()
                cam.lookat[:] = look
                cam.azimuth = az + dz
                cam.elevation, cam.distance = el, dist
                self._ren.update_scene(d, cam)
                imgs.append(self._ren.render().copy())
            img = np.concatenate(imgs, axis=1)
            if out:
                return img
            RES.mkdir(parents=True, exist_ok=True)
            iio.imwrite(RES / f"{self.variant}{self.tag}_{name}.png", img)
        except Exception as e:
            print("screenshot skipped:", repr(e)[:160])

    def frame(self, label):
        from PIL import Image, ImageDraw
        img = Image.fromarray(self.shot2("", out=True))
        dr = ImageDraw.Draw(img)
        txt = ["TWO PANDAS, EXISTING SLIM FINGERS - refined string model + experimental grommet (research simulation)",
               "ASSISTED INITIALIZATION: tail pre-formed above the passage between Panda 1's open fingers; all later motion is the robots",
               f"t = {self.d.time:6.2f} s   {label}"]
        for i, t_ in enumerate(txt):
            dr.rectangle([0, 18 * i, 1280, 18 * i + 17], fill=(0, 0, 0))
            dr.text((6, 18 * i + 2), t_, fill=(255, 255, 255))
        self.rec.append(np.asarray(img))


def wp_plain(ua, uu, a, b, top_v, w_pass):
    return [a, b, (uu, 6.0, b[2] + 1.0), (uu, 16.0, 1.5), (uu, 40.0, 2.0), (uu, top_v - 14, 2.0),
            (uu + (ua - uu) * 0.15, top_v - 3, 1.5), ((uu + ua) / 2, top_v, 0.5), (ua - (ua - uu) * 0.15, top_v - 3, -0.6),
            (ua, top_v - 14, w_pass), (ua, top_v - 30, w_pass)]


def tail_shape(F, ua, tip_v, top_v, w_pass=-1.65, lean=0.0):
    """knot_tip_recovery assisted shape (KP.tail_shape) with the loop leaning `lean` mm OUT of the frame at its top
    (only the grommet-side leg and the loop top lean; the descending leg stays vertical at w_pass; with lean 0 the loop stands 2-5 mm outside the wall, right above
    the frame's outer top edge, and drapes over it when it shortens). Hole exit and the hanging part unchanged."""
    h = F.hole
    din = unit(h["dir"])
    H = F.local(h["entry"])[0] * 1000
    od = F.local(F.O - din)[0]
    a, b = H + od * 2.5, H + od * 6.0
    uu = b[0]
    L_ = lean
    wp = [a, b, (uu, 6.0, b[2] + 1.0), (uu, 16.0, 1.5 + 0.3 * L_), (uu, 40.0, 2.0 + 0.8 * L_), (uu, top_v - 14, 2.0 + L_),
          (uu + (ua - uu) * 0.15, top_v - 3, 1.5 + 0.8 * L_), ((uu + ua) / 2, top_v, 0.5 + 0.45 * L_),
          (ua - (ua - uu) * 0.15, top_v - 3, -0.6 + 0.1 * L_), (ua, top_v - 14, w_pass), (ua, top_v - 30, w_pass)]
    n = int(round((top_v - 30 - tip_v) / 5))
    wp += [(ua, top_v - 30 - (top_v - 30 - tip_v) * k / n, w_pass) for k in range(1, n + 1)]
    wout = F.world(np.array(wp, float) * 1e-3)
    return KS.catmull(np.vstack([h["exit"] + din * KS.INNER, h["exit"], wout]), n=80)


def tail_points(F, lead=90.0, extra=0.0, tip_v=15.0, fine_len=0.32, lean=0.0):
    """assisted initial tail (see tail_shape); 1.5 mm pieces over fine_len from the mouth, 5 mm beyond."""
    c = tail_shape(F, UA, tip_v, tip_v + lead + 40.0 + extra, -1.65, lean)
    cd, s = KS.densify(c)
    s_mouth = s[int(np.argmin(np.linalg.norm(cd - F.hole["entry"], axis=1)))]
    return KS.chords_var(c, lambda a: 0.0015 if s_mouth - 0.003 <= a < s_mouth + fine_len else 0.005)
