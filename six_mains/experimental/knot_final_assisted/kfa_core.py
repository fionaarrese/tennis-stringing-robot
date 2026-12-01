r"""kfa_core.py - EXPERIMENTAL final assisted Parnell at the official 5H right tie-off (M13-head), 2026-11-30.
Isolated: imports knot_dual_panda_official (kdo_core / kdo_run) and knot_dual_panda (kdp_core) unchanged; every change
is made on imported module objects or on the MjSpec in memory. No shared or earlier experimental file is modified.

CORRECTED EXPERIMENTAL RACKET VARIANT (all ESTIMATED geometry, no measurement of a real Blade 98 v9 grommet strip):
  1. M12-head grommet: the project's existing estimated single-string grommet (kpr_grommet: bore 2.2 mm, wall 0.9 mm,
     head torus tube 0.7 mm, exit torus 0.45 mm), as already used at the tie-off hole. Real v9 has a bumper/grommet set
     (Wilson WR8441200), so the hole is not bare on the real racket.
  2. Exterior grommet strip between the M12 and M13 grommet heads: a 0.9 mm thick plastic plate (thickness = the
     grommet wall estimate) on the outer wall, U +-3.0 mm (up to the heads), V +-4.5 mm. Smooth exterior path only:
     it lies BELOW the old passage (top 0.9 mm above the wall), so the passage is not enlarged or narrowed beyond it.
  3. Rounded frame edge: the collision pieces within 45 mm of the site get the 3.0 mm edge radius of the project's own
     visual mesh (racket_v3 EDGE_RADIUS, an estimate) on the outer-wall / beam-face edges (convex pieces stay convex).
  4. The anchor runs through the centre of the M12 grommet bore (kdo_core lowered the whole anchor 0.7 mm for the shared
     M13 bore; here only the M13 leg is lowered, the M12 leg stays on the hole axis).
Same contact convention as the existing grommet (string solref/solimp via priority 1, friction 0.25).
"""
import math
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("KDO_LEAD", "130")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "knot_dual_panda_official"))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import kdo_core as O  # noqa: E402
C = O.C
import kdo_run as R  # noqa: E402

T, KS, KG = C.T, C.KS, C.KG
SIX = HERE.parents[1]
CK = SIX / "checkpoints" / "knot_final_assisted"
CK.mkdir(parents=True, exist_ok=True)
C.CK = CK
C.RES = HERE / "results"
C.RES.mkdir(exist_ok=True)
OFF_RES = HERE.parent / "knot_dual_panda_official" / "results"

EDGE_R = 0.003
ROUND_WITHIN = 0.045
STRIP_T = 0.0009
STRIP_U, STRIP_V = 0.0030, 0.0045
GEOM_INFO = {}

_F0 = O.Frame


class Frame(_F0):
    """kdo_core frame (shared M13 bore) but the M12 leg on its true hole axis (centred in the new M12 grommet)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.h1 = KS.scene_fc.hole_world(KS.HOLE_A1)
        self.mid = (self.h0["entry"] + self.h1["entry"]) / 2
        self.O = self.mid + self.w * self.standoff


KS.Frame = Frame
_bs0 = KS.scene_fc.build_spec
_POSE = {}


def racket_pose():
    if not _POSE:
        m = _bs0(with_string=False).compile()
        d = mujoco.MjData(m)
        d.qpos[:] = m.key_qpos[0]
        mujoco.mj_forward(m, d)
        b = m.body("racket").id
        _POSE.update(R=d.xmat[b].reshape(3, 3).copy(), p=d.xpos[b].copy())
    return _POSE["R"], _POSE["p"]


def _round_pieces(spec, F, Rb, pb):
    w_l = Rb.T @ F.w                                 # outward normal in the racket frame
    site = Rb.T @ (F.O - pb)
    n_done = 0
    for g in spec.geoms:
        if not g.name.startswith("racket_col_") or not (g.name.endswith("_top") or g.name.endswith("_bottom")):
            continue
        me = spec.mesh(g.meshname)
        V = np.array(me.uservert, float).reshape(-1, 3)
        if len(V) != 8 or np.linalg.norm(V.mean(0)[:2] - site[:2]) > ROUND_WITHIN:
            continue
        zt = V[:, 2].max() if g.name.endswith("_top") else V[:, 2].min()
        sz = 1.0 if g.name.endswith("_top") else -1.0
        if abs(abs(zt) - 0.0103) > 1e-4:
            continue
        xy = np.unique(np.round(V[:, :2], 9), axis=0)
        if len(xy) != 4:
            continue
        o = np.argsort(xy @ w_l[:2])[-2:]             # two outer corners
        a, b = xy[o[0]], xy[o[1]]
        e = (b - a) / np.linalg.norm(b - a)
        n = np.array([e[1], -e[0]])
        if n @ w_l[:2] < 0:
            n = -n
        keep = [v for v in V if not (np.min(np.linalg.norm(xy[o] - v[:2], axis=1)) < 1e-7 and abs(v[2] - zt) < 1e-7)]
        new = list(keep)
        for c in (a, b):
            for th in np.linspace(0, math.pi / 2, 7):
                p2 = c - EDGE_R * n + EDGE_R * math.cos(th) * n
                new.append([p2[0], p2[1], zt - sz * EDGE_R + sz * EDGE_R * math.sin(th)])
        me.uservert = np.array(new).ravel().tolist()
        n_done += 1
    return n_done


def _build_spec(*a, **kw):
    s = _bs0(*a, **kw)
    F = Frame()
    Rb, pb = racket_pose()
    GEOM_INFO["rounded_pieces"] = _round_pieces(s, F, Rb, pb)
    saved = (KG.BORE_R, KG.WALL)
    KG.BORE_R, KG.WALL = 0.0011, 0.0009              # the existing single-string estimate
    try:
        GEOM_INFO["m12_grommet"] = KG.add(s, F.h1, F.w, Rb, pb, prefix="grommet_m12")
    finally:
        KG.BORE_R, KG.WALL = saved
    # exterior strip: plate on the outer wall between the two grommet heads
    wall_w = F.local(F.h1["entry"])[0][2]            # mouth = wall (local W, m)
    c_w = wall_w + STRIP_T / 2 - 0.0002              # 0.2 mm into the frame material (same body, no contact)
    centre = F.world(np.array([[0.0, 0.0, c_w]]))[0]
    Rl = np.column_stack([F.u, F.v, -F.w])           # box axes = U, V, -W (the knot frame is left-handed; box symmetric)
    Rr = Rb.T @ Rl
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rr.ravel())
    s.body("racket").add_geom(name="grommet_strip", type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=[STRIP_U, STRIP_V, STRIP_T / 2 + 0.0001], pos=(Rb.T @ (centre - pb)).tolist(), quat=q.tolist(),
                              rgba=[0.95, 0.95, 0.92, 1], contype=1, conaffinity=1, condim=4, priority=1,
                              friction=[KG.FRICTION, 0.005, 0.0001], solref=C.KM.SB.STRING_SOLREF, solimp=C.KM.SB.STRING_SOLIMP, density=0)
    GEOM_INFO["strip_top_local_W_mm"] = round((c_w + STRIP_T / 2 + 0.0001) * 1000, 3)
    GEOM_INFO["wall_local_W_mm"] = round(wall_w * 1000, 3)
    return s


KS.scene_fc.build_spec = _build_spec


def placement():
    res, C.RES = C.RES, OFF_RES
    try:
        return R.placement()
    finally:
        C.RES = res


def parnell_points(F, ua, ua2, fine_len=0.150):
    return KS.tail_points(F, fine_seg=0.0015, fine_len=fine_len, knot="parnell", ua=ua, ua2=ua2)


def make_run(tag, ua=1.6, ua2=-1.8):
    pl = placement()
    F = Frame()
    pts = parnell_points(F, ua, ua2)
    run = C.DualRun(pts, tag, tuple(pl["base"]), math.radians(pl["yaw_deg"]), bz2=pl["base_z_m"])
    run.knot = "parnell"
    return run, pl


def penetrations(run):
    """min signed distance (mm) string-string (non-neighbours), string-racket, string-grommet in the current state."""
    m, d = run.m, run.d
    mujoco.mj_forward(m, d)
    out = {"ss": 9.0, "racket": 9.0, "grommet": 9.0, "robot": 9.0, "where": {}}
    for i in range(d.ncon):
        c = d.contact[i]
        a, b = c.geom1, c.geom2
        sa, sb = a in run.str, b in run.str
        if not (sa or sb):
            continue
        if sa and sb:
            if ((a in run.tset) == (b in run.tset)) and abs(run.arc_c[a] - run.arc_c[b]) < 0.004:
                continue
            k = "ss"
        else:
            o = b if sa else a
            k = "racket" if o in run.racket else ("grommet" if o in run.gromm else ("robot" if o in run.robot else None))
            if k is None:
                continue
        dd = c.dist * 1000
        if dd < out[k]:
            out[k] = round(dd, 3)
            out["where"][k] = [m.geom(a).name, m.geom(b).name, np.round(run.F.local(c.pos)[0] * 1000, 2).tolist()]
    return out


def save(run, name, extra=None):
    d, m = run.d, run.m
    s = {"qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "time": d.time, "eq_active": d.eq_active.copy(),
         "qpos_spring": m.qpos_spring.copy(), "ctrl": d.ctrl.copy(), "act": d.act.copy(),
         "arms": {k: dict(q_cmd=a.q_cmd.copy(), f_cmd=a.f_cmd, holding=a.holding, grip_arc=getattr(a, "grip_arc", None), R=getattr(a, "R", None))
                  for k, a in run.A.items()}, "mon": dict(run.mon), "geom": dict(GEOM_INFO), "extra": extra or {}}
    p = CK / f"{name}.pkl"
    with open(p, "wb") as f:
        pickle.dump(s, f)
    return p


def load(run, path):
    with open(path, "rb") as f:
        s = pickle.load(f)
    d, m = run.d, run.m
    d.qpos[:], d.qvel[:], d.time = s["qpos"], s["qvel"], s["time"]
    d.eq_active[:] = s["eq_active"]
    m.qpos_spring[:] = s["qpos_spring"]
    d.ctrl[:] = s["ctrl"]
    if d.act.size:
        d.act[:] = s["act"]
    for k, a in run.A.items():
        st = s["arms"][k]
        a.q_cmd, a.f_cmd, a.holding = st["q_cmd"].copy(), st["f_cmd"], st["holding"]
        a.grip_arc = st["grip_arc"]
        if st["R"] is not None:
            a.R = st["R"]
    run.mon.update(s["mon"])
    mujoco.mj_forward(m, d)
    return s


class Rec:
    """(t, qpos, label) every 1/30 s of sim time; rendered later from recorded states only."""

    def __init__(self, run):
        self.run, self.rows, self.every = run, [], int(round(1 / 30 / KS.DT))
        self._k = 0
        st = run.step

        def step(label):
            st(label)
            if self._k % self.every == 0:
                self.rows.append((float(run.d.time), run.d.qpos.copy(), label, {k: a.holding for k, a in run.A.items()}))
            self._k += 1
        run.step = step

    def dump(self, name):
        with open(CK / f"states_{name}.pkl", "wb") as f:
            pickle.dump(self.rows, f)


PARK_Q = {1: np.array([0.0, -1.2, 0.0, -2.8, 0.0, 1.7, 0.78]), 2: np.array([0.0, -0.6, 0.0, -2.6, 0.0, 2.0, 0.78])}   # planner-checked folded poses


def park_arms(run):
    """initial state: both Pandas folded and open (set before the first physics step, like every earlier init)."""
    m, d = run.m, run.d
    for k, A in run.A.items():
        d.qpos[A.qadr] = PARK_Q[k]
        d.qpos[A.fadr] = C.OPEN
        A.q_cmd, A.f_cmd, A.holding = PARK_Q[k].copy(), C.OPEN, False
    mujoco.mj_forward(m, d)
    for k, A in run.A.items():
        A.R = run.P.arm[k].fk(A.q_cmd)[1]
    run.sync_planner()
    return {k: run.P.collide(k, run.A[k].q_cmd, C.OPEN) for k in run.A}
