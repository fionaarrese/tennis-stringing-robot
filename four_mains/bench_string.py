"""
bench_string.py - how to simulate the longer (1.82 m) string efficiently, on ONE core, with little RAM.

    .venv\\Scripts\\python.exe four_mains\\bench_string.py

Each variant is built and run on its own, one after the other (never in parallel). For each: model size,
physics speed (simulated seconds per wall second) while the start loop relaxes on the tray (the string
moves and touches the tray everywhere: the busy case), the process memory, and the size of one recorded
frame. Writes results/bench_string.json.

Variants (one thing changed at a time from the baseline):
  baseline     364 pieces of 5 mm, sub-chains of 10 pieces joined by welds, tray contact with friction
  chain5/20    sub-chains of 5 / 20 pieces
  tray_nofric  frictionless tray contact (1 constraint row per contact instead of 3)
  cg_solver    conjugate-gradient solver instead of Newton
  pgs_solver   projected Gauss-Seidel (dual) solver instead of Newton
  sleep        MuJoCo's sleeping of bodies at rest (mjENBL_SLEEP)
  mixed_5_10   10 mm pieces in the two straight 0.30 m stretches that never bend (fewer pieces)
  m2_string    reference: the 1.0 m milestone-2 string (155 pieces) in the same scene
"""
import gc
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_fc  # noqa: E402
import string_model  # noqa: E402

RESULTS = HERE / "results"
SIM_SECONDS = 1.0


def build(variant):
    chain = {"chain3": 3, "chain4": 4, "chain5": 5, "chain7": 7, "chain20": 20, "mixed_5_10": 5}.get(variant, 10)
    old_chain = string_model.CHAIN
    string_model.CHAIN = chain
    old_add = string_model.add_string_pieces

    def add(spec, segs, start, direction, **kw):
        if variant == "mixed_5_10":            # 10 mm in [0.65, 0.95] and [0.95+..]: same total length
            segs = [0.005] * 110 + [0.010] * 30 + [0.005] * 34 + [0.010] * 30 + [0.005] * 100
        if variant == "m2_string":
            segs = [0.010] * 45 + [0.005] * 110
        kw["chain"] = chain
        return old_add(spec, segs, start, direction, **kw)

    scene_fc.add_string_pieces = add
    try:
        spec = scene_fc.build_spec()
        if variant == "cg_solver":
            spec.option.solver = mujoco.mjtSolver.mjSOL_CG
        if variant == "pgs_solver":
            spec.option.solver = mujoco.mjtSolver.mjSOL_PGS
        if variant == "sleep":
            spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        if variant == "tray_nofric":
            spec.geom("fc_tray_top").condim = 1
        m = spec.compile()
    finally:
        string_model.CHAIN = old_chain
        scene_fc.add_string_pieces = old_add
    return m


def start(m, d):
    scene_fc.machine_state(m, d)
    nb = sum(1 for b in range(m.nbody) if m.body(b).name.startswith("string_"))
    segs = [float(m.geom_size[m.geom(f"string_g{i}").id][1] * 2) for i in range(nb)]
    pts = scene_fc.start_shape_points()
    from string_model import resample
    # re-sample the start path for this variant's piece lengths (tail first)
    cum = np.concatenate([[0], np.cumsum(segs)])
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    P = np.array([np.array([np.interp(s, L, pts[:, k]) for k in range(3)]) for s in cum])
    string_model.set_string_shape(m, d, P)
    return nb


def main():
    variants = ["baseline", "chain5", "chain20", "tray_nofric", "cg_solver", "sleep", "mixed_5_10", "m2_string"]
    if len(sys.argv) > 1:
        variants = sys.argv[1:]
    proc = psutil.Process()
    out = {}
    for v in variants:
        gc.collect()
        rss0 = proc.memory_info().rss
        t0 = time.time()
        try:
            m = build(v)
            d = mujoco.MjData(m)
            nb = start(m, d)
        except mujoco.FatalError as e:
            out[v] = {"failed": str(e).splitlines()[0]}
            print(v, out[v], flush=True)
            continue
        t_build = time.time() - t0
        ctrl_arm = [m.actuator(f"actuator{i}").id for i in range(1, 8)]
        d.ctrl[ctrl_arm] = d.qpos[[m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)]]
        n = int(SIM_SECONDS / m.opt.timestep)
        ncon, t1 = [], time.time()
        for k in range(n):
            mujoco.mj_step(m, d)
            if k % 50 == 0:
                ncon.append(d.ncon)
        dt = time.time() - t1
        rss = proc.memory_info().rss
        out[v] = {"string_pieces": nb, "nq": m.nq, "nv": m.nv, "build_s": round(t_build, 1),
                  "sim_s_per_wall_s": round(SIM_SECONDS / dt, 3), "wall_s_per_sim_s": round(dt / SIM_SECONDS, 2),
                  "mean_contacts": int(np.mean(ncon)), "process_MB": round(rss / 2**20), "model_and_data_MB": round((rss - rss0) / 2**20),
                  "frame_bytes_float32": int(m.nq * 4),
                  "recording_MB_for_600s_at_30fps": round(m.nq * 4 * 30 * 600 / 2**20, 1),
                  "unstable": bool(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)}
        print(v, out[v], flush=True)
        del m, d
        save(out)


def save(out):
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / "bench_string.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(out)
    f.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
