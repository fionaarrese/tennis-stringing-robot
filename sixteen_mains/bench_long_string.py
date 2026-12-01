r"""
bench_long_string.py - speed and memory of the TF7000 + Panda scene with a long string (planning only).

    .venv\Scripts\python.exe sixteen_mains\bench_long_string.py <length_m> <timestep_ms> <noslip> [sleep]

The string (5 mm pieces, as four_mains) lies in a flat zig-zag on an enlarged tray beyond the head,
both ends 20 mm in front of M08-head / M09-head. Measures compile time, memory and computing time per
simulated second over 1.5 s (after 0.3 s of settling).
"""
import ctypes
import ctypes.wintypes
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "four_mains"))
import scene_fc  # noqa: E402
from string_model import resample, set_string_shape  # noqa: E402


def rss_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD)] + \
                   [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                   "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PMC), ctypes.wintypes.DWORD]
    k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 2 ** 20, c.PeakWorkingSetSize / 2 ** 20


def zigzag_points(L, row_w=0.24, gap=0.040, leg=0.10):
    """tip B ... tip A: each end goes 20+leg mm straight out, then zig-zags outward over its own half of the
    tray (rows across, U-turns of radius gap/2), the two halves join at the far end (the middle of the string)."""
    hA, hB = scene_fc.hole_world("M08-head"), scene_fc.hole_world("M09-head")
    out = -hA["dir"]
    side = np.cross([0, 0, 1.0], out)
    c0 = (hA["entry"] + hB["entry"]) / 2
    xA = float((hA["entry"] - c0) @ side)
    sA = np.sign(xA)

    def half(n_rows):
        pts = [(xA, -scene_fc.TIP_OUT), (xA, -(scene_fc.TIP_OUT + leg))]
        v = -(scene_fc.TIP_OUT + leg)
        inner, outer = sA * 0.015, sA * (0.015 + row_w)
        x = xA
        for r in range(n_rows):
            tgt = outer if r % 2 == 0 else inner
            pts.append((tgt, v))
            # U-turn outward (v more negative)
            cx = tgt
            for a in np.linspace(0, math.pi, 12)[1:]:
                pts.append((cx + sA * (1 if r % 2 == 0 else -1) * (gap / 2) * math.sin(a), v - gap / 2 * (1 - math.cos(a))))
            v -= gap
            pts[-1] = (tgt, v)
        pts.append((0.0, v))                       # to the centre line (the middle of the string)
        return np.array(pts)

    for n_rows in range(1, 200):
        h = half(n_rows)
        if 2 * np.linalg.norm(np.diff(h, axis=0), axis=1).sum() >= L:
            break
    other = h[::-1] * [-1, 1]
    p2 = np.vstack([h, other[1:]])                 # tip A ... middle ... tip B
    path = np.array([c0 + side * u + (-out) * w for u, w in p2])
    path[:, 2] = scene_fc.ZR
    pts = resample(path[::-1], scene_fc.SEG)       # from tip B
    n = scene_fc.n_seg()
    return pts[:n + 1], float(-p2[:, 1].min())


def main():
    L, dt, noslip = float(sys.argv[1]), float(sys.argv[2]) / 1000, int(sys.argv[3])
    sleep = len(sys.argv) > 4 and sys.argv[4] == "sleep"
    scene_fc.L_TOT = L
    scene_fc.TRAY_LEN, scene_fc.TRAY_HALF_W = 2.0, 0.32
    r0 = rss_mb()[0]
    t0 = time.time()
    m = scene_fc.build_spec().compile()
    t_comp = time.time() - t0
    m.opt.timestep, m.opt.noslip_iterations = dt, noslip
    if sleep:
        m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    d = mujoco.MjData(m)
    scene_fc.machine_state(m, d)
    pts, depth = zigzag_points(L)
    set_string_shape(m, d, pts)
    r1 = rss_mb()[0]
    n0 = int(0.3 / dt)
    for _ in range(n0):
        mujoco.mj_step(m, d)
    n1 = int(1.5 / dt)
    t0 = time.time()
    ncon = 0
    for _ in range(n1):
        mujoco.mj_step(m, d)
        ncon += d.ncon
    w = time.time() - t0
    bad = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
    print(f"L={L} m pieces={scene_fc.n_seg()} nv={m.nv} dt={dt*1000:.0f}ms noslip={noslip} sleep={sleep}: "
          f"{w/1.5:5.1f} s per simulated s, contacts/step {ncon/n1:5.0f}, compile {t_comp:4.1f} s, "
          f"RAM model+data {r1-r0:5.0f} MB (process {rss_mb()[0]:.0f} MB, peak {rss_mb()[1]:.0f}), zig-zag {depth:.2f} m deep, "
          f"unstable={bad>0}", flush=True)


if __name__ == "__main__":
    main()
