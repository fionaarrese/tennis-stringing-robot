r"""kbo_core.py - EXPERIMENTAL bimanual overhand (2026-12-02), built on ksho_core (only patched in this process).
Geometry (local frame G at the 5H mouth: U = +x toward Panda 1, V up, W out of the frame):
  standing part along +W to the loop bottom (W = WC), loop of radius R in the V-W plane (centre V = R, W = WC),
  strand crosses UNDER the standing part heading -U, hook at U = HOOK_U, then the tail runs +U along the loop axis
  (V = R, W = WC), tip at U = TIP_U (NOT through the loop). ASSISTED open-loop initialization; tip NOT threaded.
"""
import math

import numpy as np

import ksho_core as S

GEO = {"R": 0.040, "WC": 0.052, "DU": 0.007, "HOOK_U": -0.095, "TIP_U": -0.020, "CROSS_V": -0.0016}


def curve():
    R, WC, DU, HU, TU, CV = (GEO[k] for k in ("R", "WC", "DU", "HOOK_U", "TIP_U", "CROSS_V"))
    VC = R
    pts = [(0, 0, 0.0005), (0, 0, 0.010), (0, 0, WC - 0.012)]
    th = np.linspace(0, 2 * math.pi - 0.85, 48)
    for t in th:
        pts.append((DU * t / (2 * math.pi), VC - R * math.cos(t), WC + R * math.sin(t)))
    wx = WC - R * math.sin(0.85)            # loop end (-W side, low)
    wcr = wx + 0.0045                       # crossing with the standing part
    pts += [(0.006, 0.006, wcr - 0.004), (0.0025, CV + 0.0006, wcr - 0.001), (0.0, CV, wcr), (-0.010, CV - 0.0002, wcr + 0.002),
            (-0.035, 0.002, wcr + 0.006), (-0.060, 0.004, wcr + 0.010), (HU + 0.008, 0.008, WC - 0.004)]
    pts += [(HU - 0.006, 0.018, WC - 0.001), (HU - 0.002, VC * 0.6, WC), (HU + 0.006, VC - 0.002, WC), (HU + 0.022, VC, WC),
            (0.5 * (HU + 0.022 + TU), VC, WC), (TU, VC, WC)]
    return np.array(pts, float)


def install(**kw):
    GEO.update(kw)
    S.outside_curve = curve
    return dict(GEO)
