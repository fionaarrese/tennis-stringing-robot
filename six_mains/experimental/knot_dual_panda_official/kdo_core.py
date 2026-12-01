r"""kdo_core.py - EXPERIMENTAL dual-Panda knot at an OFFICIAL Wilson tie-off hole (2026-11-28). Isolated: every shared
and earlier experimental file is only READ (kdp_core and what it reads). Changes are made on the compiled model in memory.

Official holes (Wilson Blade 98 16x19 2019 sheet, racket_v3/reference/wilson_blade98_16x19_2019.pdf):
  "Mains skip 8T and 8H. Tie off mains at 5H."  5H = M04-head (left) / M13-head (right)    (racket_v3/validation/summary.md)
  "One-piece: start X's at top at 8H. Tie off X's at 6T."  6T = M03-throat / M14-throat
Site 5H right: the tail leaves the frame through M13-head; the anchor is the outside head loop M12-head -> M13-head
(centre-out routing, start at the head: M12 throat->head, outside loop to M13-head, M13 head->throat), i.e. the string
that enters the tie-off hole. Frame: U from M13-head toward M12-head (-x), V = +z, W out of the frame (-y).

Panda 1 can be moved: link0 + its pedestal box are moved on the compiled model (scene file untouched).
"""
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "knot_dual_panda"))
import kdp_core as C  # noqa: E402

SITES = {"5H_right": ("M13-head", "M13-head", "M12-head"),
         "5H_left": ("M04-head", "M04-head", "M05-head"),
         "6T_right": ("M14-throat", "M14-throat", "M13-throat")}
SITE = os.environ.get("KDO_SITE", "5H_right")
C.KS.HOLE_T, C.KS.HOLE_A0, C.KS.HOLE_A1 = SITES[SITE]

SIX = HERE.parents[1]
C.CK = SIX / "checkpoints" / "knot_dual_panda_official"
C.RES = HERE / "results"
C.VID = SIX.parent / "research_videos" / "knot_dual_panda_official"
C.RES.mkdir(exist_ok=True)

P1_PED_HALF = 0.15

# crossing position: the push / passage U (local mm) can be shifted toward M13 (negative) for this experiment only
UA_SHIFT = float(os.environ.get("KDO_UA_SHIFT", "0"))
UA_BASE = C.UA
C.UA = UA_BASE + UA_SHIFT
PLACE_TAG = f"_ua{C.UA:+.1f}" if UA_SHIFT else ""


def set_p1_base(m, base, yaw, bz=0.495):
    """move Panda 1 (link0) and its pedestal box (geom 'robot_pedestal', body at the origin)."""
    b = m.body("link0").id
    m.body_pos[b] = [base[0], base[1], bz]
    m.body_quat[b] = C.yaw_quat(yaw)
    g = m.geom("robot_pedestal").id
    m.geom_pos[g] = [base[0], base[1], bz / 2]
    m.geom_size[g, 2] = bz / 2
    m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))


def set_bases(models, b1, y1, z1, b2, y2, z2):
    for mm in models:
        set_p1_base(mm, b1, y1, z1)
        C.set_p2_base(mm, b2, y2, z2)


# ================================================================================================= shared tie-off hole
# At 5H the tail and the anchor (M12->M13 head loop) pass through the SAME hole, as on the real racket. The experimental
# grommet (knot_physics_refined, 1.1 mm bore radius, one string) gets a two-string tie-off bore here (radius 1.45 mm,
# wall 0.5 mm: same 1.95 mm outer radius inside the 2.0 mm frame hole); the tail runs in the upper half of the bore
# (+DV), the anchor leg in the lower half (-DV). Values are set on the imported module objects only (files unchanged).
DV = 0.0007
SHARED = C.KS.HOLE_T in (C.KS.HOLE_A0, C.KS.HOLE_A1)
P1_BASE = {"base": (-0.30, 0.10), "yaw": math.radians(-18.44), "bz": 0.495}
_Frame0 = C.KS.Frame


class Frame(_Frame0):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hole_true = self.hole
        if SHARED:
            sh = lambda h, dz: {**h, "entry": np.asarray(h["entry"]) + [0, 0, dz], "exit": np.asarray(h["exit"]) + [0, 0, dz]}  # noqa: E731
            self.hole = sh(self.hole, DV)
            # the whole anchor loop runs DV lower (its other hole has no grommet: 2.0 mm frame hole)
            self.h0, self.h1 = sh(self.h0, -DV), sh(self.h1, -DV)
            self.mid = (self.h0["entry"] + self.h1["entry"]) / 2
            self.O = self.mid + self.w * self.standoff


C.KS.Frame = Frame
_build0 = C.build_dual


def build_dual(F, tail_pts, anchor_pts, base2, yaw2, strings=True, bz2=None):
    KG = C.KG
    saved = (KG.BORE_R, KG.WALL)
    hole = F.hole
    if SHARED:
        KG.BORE_R, KG.WALL = 0.00145, 0.0005
        F.hole = F.hole_true
    try:
        m, d = _build0(F, tail_pts, anchor_pts, base2, yaw2, strings=strings, bz2=bz2)
    finally:
        KG.BORE_R, KG.WALL = saved
        F.hole = hole
    set_p1_base(m, P1_BASE["base"], P1_BASE["yaw"], P1_BASE["bz"])
    mujoco.mj_forward(m, d)
    return m, d


C.build_dual = build_dual
