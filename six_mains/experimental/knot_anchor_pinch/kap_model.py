r"""kap_model.py - EXPERIMENTAL tensioned-anchor pinch test (2026-11-27). Isolated: every shared / earlier file is only
READ (knot_physics_refined: kpr_scene, kpr_model, kpr_grommet, kpr_test; knot_tip_recovery: ktr_run.tail_shape).

Site: robot side, tail through C15-y, anchor = the outside span C16-y -> C17-y (15.6 mm), knot frame as before
(U along the anchor, V = world z, W out of the frame; O = 3.5 mm proud of the mid point of the two hole mouths).

Changes against knot_physics_refined (scene-only, in memory, this folder):
  * the same ESTIMATED experimental grommet (kpr_grommet.add, unchanged parameters) also on the anchor holes C16-y and
    C17-y (a real racket has grommets on every hole; without them the tensioned anchor bends over the bare sharp mesh edge)
  * the anchor's two inner ends are NOT welded: each is pulled into the bed along its hole axis by a constant force
    T_BED (the tension of the two bed strings that continue the anchor), ramped from 0. The anchor slides and seats
    itself on the grommets / frame under that tension.
  * a DIAGNOSTIC test actuator (NOT a robot): a mocap body that can be welded to any one tail piece (weld = a rigid
    grasp, the stand-in for the gripper) and moved; its weld force is the push / pull force. Off = released.
String material, contact, friction, plasticity, time step, monitor and its 0.625 mm limit: unchanged.
The free tail is never welded or locked except by the actuator while it acts as the grasp.
"""
import os
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "knot_physics_refined"))
sys.path.insert(0, str(EXP / "knot_tip_recovery"))
import kpr_test as T  # noqa: E402
KS, KM, G = T.KS, T.KM, T.G
KS.HOLE_T, KS.HOLE_A0, KS.HOLE_A1 = "C15-y", "C16-y", "C17-y"
import kpr_grommet as KG  # noqa: E402

SIX = HERE.parents[1]
CK = SIX / "checkpoints" / "knot_anchor_pinch"
RES = HERE / "results"
OVERLAP = T.OVERLAP
UA = -0.6                 # passage at the anchor's mid span (local mm), as knot_tip_recovery
PARK = KS.HOME.copy()
PARK[0] = 1.6           # Panda parked away from the tie-off (>= 50 mm from strings / racket); the robot takes no part
# ESTIMATED grommet strip between the anchor holes (a real grommet strip carries the anchor between its barrels; no
# measurement of the Blade 98 strip): a flat nylon band on the frame's outer wall under the anchor span, top surface at
# STRIP_TOP (local W), i.e. at the seated anchor's underside measured in A1 (_T245h: anchor axis W -1.08 at mid span,
# frame wall W -3.39) -> the tensioned anchor rests on it (flush, no gap). Same contact parameters as the grommet.
W_FRAME = -3.39
STRIP_TOP = -1.65
STRIP_HALF_U = 4.5
STRIP_HALF_V = 3.0
N_ACT = 140               # tail pieces (from the tip) that the actuator can grasp


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def tail_shape(F, ua, tip_v, top_v, w_pass):
    """knot_tip_recovery assisted shape (stress-free loop from the grommet, last part hanging straight down at U = ua)
    with the hanging part in the plane W = w_pass."""
    h = F.hole
    din = unit(h["dir"])
    H = F.local(h["entry"])[0] * 1000
    od = F.local(F.O - din)[0]
    a, b = H + od * 2.5, H + od * 6.0
    uu = b[0]
    wp = [a, b, (uu, 6.0, b[2] + 1.0), (uu, 16.0, 1.5), (uu, 40.0, 2.0), (uu, top_v - 14, 2.0),
          (uu + (ua - uu) * 0.15, top_v - 3, 1.5), ((uu + ua) / 2, top_v, 0.5), (ua - (ua - uu) * 0.15, top_v - 3, -0.6),
          (ua, top_v - 14, w_pass), (ua, top_v - 30, w_pass)]
    n = int(round((top_v - 30 - tip_v) / 5))
    wp += [(ua, top_v - 30 - (top_v - 30 - tip_v) * k / n, w_pass) for k in range(1, n + 1)]
    wout = F.world(np.array(wp, float) * 1e-3)
    return KS.catmull(np.vstack([h["exit"] + din * KS.INNER, h["exit"], wout]), n=80)


def tail_points(F, w_pass, tip_v=15.0, lead=100.0, fine_seg=0.0015, fine_len=0.200):
    c = tail_shape(F, UA, tip_v, tip_v + lead + 40.0, w_pass)
    cd, s = KS.densify(c)
    s_mouth = s[int(np.argmin(np.linalg.norm(cd - F.hole["entry"], axis=1)))]
    return KS.chords_var(c, lambda a: fine_seg if s_mouth - 0.003 <= a < s_mouth + fine_len else 0.005)


def build(F, tail_pts, anchor_pts, strip=False):
    spec = KS.scene_fc.build_spec(with_string=False)
    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = m0.key_qpos[0]
    mujoco.mj_forward(m0, d0)
    b = m0.body("racket").id
    Rb, pb = d0.xmat[b].reshape(3, 3).copy(), d0.xpos[b].copy()
    info = {"tail_hole": KG.add(spec, F.hole, F.w, Rb, pb, prefix="grommet"),
            "anchor_hole0": KG.add(spec, F.h0, F.w, Rb, pb, prefix="grommet_a0"),
            "anchor_hole1": KG.add(spec, F.h1, F.w, Rb, pb, prefix="grommet_a1")}
    if strip:
        Rl = np.column_stack([F.u, F.v, np.cross(F.u, F.v)])   # box axes (right-handed; the box is symmetric in W)
        c = F.world(np.array([[0.0, 0.0, (W_FRAME + STRIP_TOP) / 2 * 1e-3]]))[0]
        qb = np.zeros(4)
        mujoco.mju_mat2Quat(qb, (Rb.T @ Rl).flatten())
        spec.body("racket").add_geom(name="grommet_strip", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(Rb.T @ (c - pb)).tolist(),
                                     quat=qb.tolist(), size=[STRIP_HALF_U * 1e-3, STRIP_HALF_V * 1e-3, (STRIP_TOP - W_FRAME) / 2 * 1e-3],
                                     rgba=[0.95, 0.95, 0.92, 1], contype=1, conaffinity=1, condim=4, priority=1,
                                     friction=[KG.FRICTION, 0.005, 0.0001], solref=KM.SB.STRING_SOLREF, solimp=KM.SB.STRING_SOLIMP,
                                     density=0)
        info["strip"] = {"top_W_mm": STRIP_TOP, "frame_W_mm": W_FRAME, "half_U_mm": STRIP_HALF_U, "half_V_mm": STRIP_HALF_V}
    spec.option.timestep = KS.DT
    spec.option.noslip_iterations = KS.NOSLIP
    spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    KM.add_string(spec, tail_pts, "tail", KS.chain_lengths(tail_pts, 0.0015))
    KM.add_string(spec, anchor_pts, "anchor", [20] * (len(anchor_pts) - 1), rgba=(0.30, 0.75, 1.0, 1),
                  rgba_tip=(0.30, 0.75, 1.0, 1))
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name="kpr_clamp", name1="world", name2="tail_0",
                      objtype=mujoco.mjtObj.mjOBJ_BODY, data=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                      solref=KM.SB.WELD_SOLREF, solimp=KM.SB.WELD_SOLIMP)
    act = spec.worldbody.add_body(name="kap_actuator", mocap=True, pos=[0, 0, 0.5])
    act.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.0008, 0, 0], contype=0, conaffinity=0, rgba=[1, 0.8, 0, 0.6])
    nt = len(tail_pts) - 1
    for i in range(nt - N_ACT, nt):
        spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=f"kap_grasp{i}", name1="kap_actuator", name2=f"tail_{i}",
                          objtype=mujoco.mjtObj.mjOBJ_BODY, data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1], active=False,
                          solref=KM.SB.WELD_SOLREF, solimp=KM.SB.WELD_SOLIMP)
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[:KS.NQ_MACHINE] = m.key_qpos[0, :KS.NQ_MACHINE]
    d.qpos[:7] = PARK
    for i in range(m.nu):
        if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            d.ctrl[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
    d.ctrl[:7] = PARK
    for i in range(m.neq):
        d.eq_active[i] = m.eq_active0[i]
    J = KM.Joints(m, ["tail", "anchor"])
    mujoco.mj_forward(m, d)
    return m, d, J, info


class Pinch(T.Test):
    """String-only pinch test. Monitor = kpr_test.Test.step (unchanged: overlaps 0.625 mm, robot contact, NaN)."""

    def __init__(self, w_pass, tag, t_bed, strip=False):
        self.variant, self.tag, self.t_bed = "pinch", tag, t_bed
        F = self.F = KS.Frame()
        self.knot, self.expect = "none", None
        self.pts0 = tail_points(F, w_pass)
        self.apts0 = KS.chords_var(KS.anchor_curve(F), lambda a: KS.ANCHOR_SEG)
        m, d, J, self.gromm_info = build(F, self.pts0, self.apts0, strip)
        self.m, self.d, self.J = m, d, J
        self.plast = KM.Plasticity(m, J)
        self.tg, self.ag = self._geoms("tail"), self._geoms("anchor")
        self.n = len(self.tg)
        segs = np.linalg.norm(np.diff(self.pts0, axis=0), axis=1)
        self.arc_c = {g: a for g, a in zip(self.tg, np.cumsum(segs) - segs / 2)}
        asegs = np.linalg.norm(np.diff(self.apts0, axis=0), axis=1)
        self.arc_c.update({g: 10 + a for g, a in zip(self.ag, np.cumsum(asegs) - asegs / 2)})
        self.str = set(self.tg) | set(self.ag)
        self.tset, self.aset = set(self.tg), set(self.ag)
        self.racket = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col")}
        self.gromm = {g for g in range(m.ngeom) if m.geom(g).name.startswith("grommet_")}
        link0 = m.body("link0").id
        rb = {b for b in range(m.nbody) if m.body_rootid[b] == link0}
        self.robot = {g for g in range(m.ngeom) if m.geom_bodyid[g] in rb}
        self.tip_body = m.body(f"tail_{self.n - 1}").id
        self.in_body = m.body("tail_0").id
        self.eq_clamp = m.equality("kpr_clamp").id
        self.dir_tip = KS.unit(self.pts0[-1] - self.pts0[-2])
        self.din = KS.unit(F.hole["dir"])
        na = len(self.ag)
        self.a_end = [m.body("anchor_0").id, m.body(f"anchor_{na - 1}").id]
        self.a_dir = [unit(F.h0["dir"]), unit(F.h1["dir"])]
        self.mocap = m.body("kap_actuator").mocapid[0]
        self.grasp_eq = None
        self.mon = {"max_ss_overlap_mm": 0.0, "max_ss_where": None, "max_racket_overlap_mm": 0.0, "max_machine_overlap_mm": 0.0,
                    "max_ss_force_N": 0.0, "max_racket_force_N": 0.0, "max_speed_mm_s": 0.0,
                    "max_grommet_overlap_mm": 0.0, "max_grommet_force_N": 0.0, "max_racket_where": None}
        self.log, self.f6, self._v = [], np.zeros(6), 0.0
        self.tension = 0.0
        self.extra = None             # (body, force vector) test load
        self.rec = None
        self.max_act = 0.0

    # ------------------------------------------------------------------------------------------------ stepping
    def advance(self, label, mocap_v=None):
        d = self.d
        for k, (b, u) in enumerate(zip(self.a_end, self.a_dir)):
            d.xfrc_applied[b, :3] = u * self.tension
        if self.extra is not None:
            d.xfrc_applied[self.extra[0], :3] = self.extra[1]
        if mocap_v is not None:
            d.mocap_pos[self.mocap] += mocap_v * KS.DT
        self.step(label)
        if self.rec is not None and int(round(d.time / KS.DT)) % 100 == 0:
            self.frame_rec(label)

    def wait(self, t_, label):
        for _ in range(int(round(t_ / KS.DT))):
            self.advance(label)

    def ramp_tension(self, T1, t_, label):
        T0 = self.tension
        n = int(round(t_ / KS.DT))
        for k in range(n):
            self.tension = T0 + (T1 - T0) * (k + 1) / n
            self.advance(label)

    # ------------------------------------------------------------------------------------------------ actuator
    def piece_at(self, s_from_tip):
        """tail piece index whose centre is s_from_tip (m) of arc from the tip."""
        P = self.pts("tail")
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        from_tip = np.cumsum(seg[::-1])[::-1] - seg / 2
        return int(np.argmin(np.abs(from_tip - s_from_tip)))

    def grasp(self, i):
        m, d = self.m, self.d
        b = m.body(f"tail_{i}").id
        d.mocap_pos[self.mocap] = d.xpos[b]
        d.mocap_quat[self.mocap] = d.xquat[b]
        e = m.equality(f"kap_grasp{i}").id
        d.eq_active[e] = 1
        self.grasp_eq, self.grasp_i = e, i

    def release(self):
        if self.grasp_eq is not None:
            self.d.eq_active[self.grasp_eq] = 0
        self.grasp_eq = None

    def act_force(self):
        """force the actuator applies to the grasped piece (world, N): minus the weld's constraint force on body1."""
        m, d = self.m, self.d
        if self.grasp_eq is None:
            return np.zeros(3)
        rows = np.nonzero((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == self.grasp_eq))[0]
        if len(rows) < 3:
            return np.zeros(3)
        return d.efc_force[rows[:3]].copy()

    def move(self, dp, speed, label, f_stop=None, buckle_fn=None, trace=None):
        """move the actuator by dp (m) at speed (m/s). Returns the stop reason or None."""
        n = max(1, int(round(np.linalg.norm(dp) / speed / KS.DT)))
        v = dp / (n * KS.DT)
        for k in range(n):
            self.advance(label, mocap_v=v)
            if k % 20 == 0:
                f = self.act_force()
                fa = float(abs(f @ unit(dp)))
                self.max_act = max(self.max_act, fa)
                if trace is not None:
                    trace.append([round(float(self.d.time), 3), round(fa, 3), round(float(np.linalg.norm(f)), 3)] +
                                 self.tip_local())
                if f_stop is not None and fa > f_stop:
                    return f"actuator force {fa:.2f} N > {f_stop} N"
                if buckle_fn is not None:
                    b = buckle_fn()
                    if b:
                        return b
        return None

    # ------------------------------------------------------------------------------------------------ measures
    def tip_local(self):
        return np.round(self.F.local(self.pts("tail")[-1])[0] * 1000, 2).tolist()

    def anchor_state(self):
        m, d, F = self.m, self.d, self.F
        A = self.pts("anchor")
        LA = F.local(A) * 1000
        span = np.nonzero((LA[:, 2] > -4.5) & (np.abs(LA[:, 0]) < 9.5))[0]
        mujoco.mj_rnePostConstraint(m, d)
        ten = []
        for g in self.ag:
            b = m.geom_bodyid[g]
            if m.body_parentid[b] == 0:
                continue
            z = d.geom_xmat[g].reshape(3, 3)[:, 2]
            ten.append((g, float(d.cfrc_int[b, 3:] @ z)))
        tmid = [abs(t) for g, t in ten if abs(F.local(d.geom_xpos[g])[0, 0] * 1000) < 4 and F.local(d.geom_xpos[g])[0, 2] > -0.0045]
        gaps = []
        for g in self.ag:
            c = F.local(d.geom_xpos[g])[0] * 1000
            if abs(c[0]) < 6.5 and c[2] > -4.5:
                gr = G.frame_gap(m, d, [g], cut=0.004)
                gg = G.frame_gap(m, d, [g], solids=sorted(self.gromm), cut=0.004)
                gaps.append([round(c[0], 2), round(c[2], 3), round(gr[0] * 1000, 3), round(gg[0] * 1000, 3)])
        fr = fg = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom1, c.geom2
            if a in self.aset or b in self.aset:
                o = b if a in self.aset else a
                if o in self.racket or o in self.gromm:
                    mujoco.mj_contactForce(m, d, i, self.f6)
                    if o in self.racket:
                        fr += self.f6[0]
                    else:
                        fg += self.f6[0]
        st, vb = self.plast.plastic_angle(m)
        return {"T_bed_N": self.tension, "span_tension_N": round(float(np.mean(tmid)), 1) if tmid else None,
                "span_profile_U_W_gapframe_gapgrommet_mm": gaps,
                "min_span_gap_to_frame_mm": min(g[2] for g in gaps) if gaps else None,
                "anchor_on_frame_N": round(fr, 2), "anchor_on_grommets_N": round(fg, 2),
                "leg_pull_in_mm": [round(float((d.xpos[b] - self.x_end0[k]) @ u) * 1000, 2)
                                   for k, (b, u) in enumerate(zip(self.a_end, self.a_dir))] if hasattr(self, "x_end0") else None,
                "anchor_max_plastic_rotation_deg": round(float(vb[[i for i, nme in enumerate(self.J.names) if nme.startswith("anchor")]].max()), 1)}

    def tail_contacts(self):
        """normal force of the tail on the anchor, the frame and the grommets (N)."""
        m, d = self.m, self.d
        out = {"anchor": 0.0, "frame": 0.0, "grommet": 0.0}
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom1, c.geom2
            if (a in self.tset) == (b in self.tset):
                continue
            o = b if a in self.tset else a
            key = "anchor" if o in self.aset else ("frame" if o in self.racket else ("grommet" if o in self.gromm else None))
            if key:
                mujoco.mj_contactForce(m, d, i, self.f6)
                out[key] += float(self.f6[0])
        return {k: round(v, 2) for k, v in out.items()}

    def frame_rec(self, label):
        from PIL import Image, ImageDraw
        img = Image.fromarray(self.shot("", out=True))
        dr = ImageDraw.Draw(img)
        txt = ["DIAGNOSTIC (string only, NO robot): tensioned-anchor pinch test, yellow dot = test actuator (grasp stand-in)",
               f"t = {self.d.time:5.2f} s   {label}   bed tension {self.tension:5.0f} N   actuator "
               f"{'ON' if self.grasp_eq is not None else 'off'}   tip V {self.tip_local()[1]:6.1f} mm"]
        for i, t_ in enumerate(txt):
            dr.rectangle([0, 18 * i, 1280, 18 * i + 17], fill=(0, 0, 0))
            dr.text((6, 18 * i + 2), t_, fill=(255, 255, 255))
        self.rec.append(np.asarray(img))

    # ------------------------------------------------------------------------------------------------ io
    def save(self, name):
        CK.mkdir(parents=True, exist_ok=True)
        d, m = self.d, self.m
        with open(CK / f"{self.variant}{self.tag}_{name}.pkl", "wb") as f:
            pickle.dump({"qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "time": d.time, "eq_active": d.eq_active.copy(),
                         "qpos_spring": m.qpos_spring.copy(), "mocap_pos": d.mocap_pos.copy(), "mocap_quat": d.mocap_quat.copy(),
                         "tension": self.tension, "grasp_eq": self.grasp_eq, "x_end0": getattr(self, "x_end0", None),
                         "pts0": self.pts0, "apts0": self.apts0, "plast_dissipated": self.plast.dissipated}, f)
        self.shot(name)

    def load(self, name, tag=None):
        with open(CK / f"{self.variant}{tag or self.tag}_{name}.pkl", "rb") as f:
            s = pickle.load(f)
        d, m = self.d, self.m
        d.qpos[:], d.qvel[:], d.time = s["qpos"], s["qvel"], s["time"]
        d.eq_active[:] = s["eq_active"]
        m.qpos_spring[:] = s["qpos_spring"]
        d.mocap_pos[:], d.mocap_quat[:] = s["mocap_pos"], s["mocap_quat"]
        self.tension, self.grasp_eq = s["tension"], s["grasp_eq"]
        if s.get("x_end0") is not None:
            self.x_end0 = s["x_end0"]
        self.plast.dissipated = s["plast_dissipated"]
        mujoco.mj_forward(m, d)

    def shot(self, name, out=None):
        try:
            import imageio.v2 as iio
            m, d = self.m, self.d
            if not hasattr(self, "_ren"):
                self._ren = mujoco.Renderer(m, 480, 640)
            imgs = []
            w = self.F.w
            for el, dist, az_off, look in ((-8, 0.07, 0, self.F.O + self.F.v * -0.015),
                                           (-10, 0.035, 70, self.F.O + self.F.v * -0.002)):
                cam = mujoco.MjvCamera()
                cam.lookat[:] = look
                cam.azimuth = float(np.degrees(np.arctan2(-w[1], -w[0]))) + az_off
                cam.elevation, cam.distance = el, dist
                self._ren.update_scene(d, cam)
                imgs.append(self._ren.render().copy())
            img = np.concatenate(imgs, axis=1)
            if out is not None:
                return img
            RES.mkdir(parents=True, exist_ok=True)
            iio.imwrite(RES / f"{self.variant}{self.tag}_{name}.png", img)
        except Exception as e:
            print("screenshot skipped:", repr(e)[:160])
