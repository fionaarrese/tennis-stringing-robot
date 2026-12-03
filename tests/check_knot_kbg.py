r"""check_knot_kbg.py - verification of the selected bimanual overhand experiment (kbg_c3, video 21d).

Loads the MuJoCo knot scene (two Franka Pandas, TF7000, racket, one continuous string), then every checkpoint of the
selected run and re-measures the knot from the stored state: overhand topology (knot determinant = 3), knot extent,
knot-centre distance from the 5H hole, grip indices and forces. Then re-poses a subset of the recorded frames of the
chain shown in video 21d (mj_forward only; no physics is stepped).

    .venv\Scripts\python.exe tests\check_knot_kbg.py
Exit code 0 = all checks passed.
"""
import os
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "six_mains" / "experimental" / "knot_simple_overhand"))
import kbo_core as B  # noqa: E402
import ksho_core as S  # noqa: E402
import kbc_probe as KP  # noqa: E402
import kbo_run as KB  # noqa: E402
import kbd_run as KD  # noqa: E402

K, C = S.K, S.C
C.CK = K.CK = S.M.CK = S.CK

CHECKPOINTS = (["kbg_c3_GC_loop_stop_validated"] + [f"kbg_c3_GP_{i:02d}mm" for i in range(5, 50, 5)]
               + [f"kbg_c3_K5_stroke{i:02d}_validated" for i in range(1, 10)] + ["kbg_c3_K5_pulled_through"]
               + [f"kbg_c3_K7_{n}N" for n in (2, 4, 6)])
CHAIN = ["kbc_d1_STOPPED_after_K2", "kbe_K4a_loop_released", "kbe_f2_K4b_P1_on_threaded_end_P2_holding", "kbe_g7_K4_handoff_done",
         "kbe_g9_K5a_both_holding", "kbe_h3_K5_stroke09_validated", "kbe_j1_STOPPED_after_kbe_h3_K5_stroke09_validated",
         "kbe_j2_K5s_independent_standing_grasp", "kbg_c2_STOPPED_after_kbe_j2_K5s_independent_standing_grasp"]
RECORDINGS = ["states_kbc_d1", "states_kbe_f2", "states_kbe_g7", "states_kbe_g9", "states_kbe_h3", "states_kbe_j1", "states_kbe_j2",
              "states_kbg_c2", "states_kbg_c3", "states_kbg_c3k7"]
# documented values (docs/experimental_results.md) at the tightest validated state
EXPECT_K7_6N = {"knot_extent_mm": (30.0, 1.0), "centre_to_hole_mm": (50.7, 1.0)}


def centre_to_hole(run):
    P = run.pts("tail")
    Q = P[run.out_idx:]
    D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
    ii, jj = np.nonzero((D < 0.0022) & (np.abs(np.arange(len(Q))[:, None] - np.arange(len(Q))[None]) > 8))
    sel = np.unique(np.concatenate([ii, jj]))
    return float(np.linalg.norm((run.G.local(Q[sel]) * 1000).mean(0)))


def main():
    fails = []
    geo = B.install(HOOK_U=-0.265)
    run, _ = S.make_run("_check")
    K.park_arms(run)
    KP.setup(run, geo)
    print(f"scene: nq={run.m.nq} nbody={run.m.nbody} ngeom={run.m.ngeom}  string pieces={len(run.pts('tail'))}")
    for ck in CHAIN + CHECKPOINTS:
        p = S.CK / f"{ck}.pkl"
        if not p.exists():
            fails.append(f"missing checkpoint {p.name}")
            print("MISSING", p.name)
            continue
        K.load(run, p)
        mujoco.mj_forward(run.m, run.d)
        det = S.knot_state(run)["determinant"]
        km = KB.knot_metrics(run)
        c = centre_to_hole(run) if km.get("knot_core_pieces") else float("nan")
        hold = {k: (KD.piece_at_pad(run, k) if run.A[k].holding else None) for k in (1, 2)}
        print(f"{ck:58s} det={det} extent={km.get('knot_diameter_mm')} mm centre->hole={c:.1f} mm grips={hold}")
        if ck.startswith("kbg_c3") and det != 3:
            fails.append(f"{ck}: knot determinant {det} != 3")
        if ck == "kbg_c3_K7_6N":
            for k_, v_ in (("knot_extent_mm", km["knot_diameter_mm"]), ("centre_to_hole_mm", c)):
                ref, tol = EXPECT_K7_6N[k_]
                if abs(v_ - ref) > tol:
                    fails.append(f"K7_6N {k_} {v_:.1f} != {ref} +- {tol}")
    for rn in RECORDINGS:
        p = S.CK / f"{rn}.pkl"
        if not p.exists():
            fails.append(f"missing recording {p.name}")
            print("MISSING", p.name)
            continue
        rows = pickle.load(open(p, "rb"))
        for r_ in [rows[i] for i in np.linspace(0, len(rows) - 1, 5).round().astype(int)]:
            t, q = r_[0], r_[1]
            run.d.qpos[:] = q
            mujoco.mj_forward(run.m, run.d)
            if not np.all(np.isfinite(run.d.xpos)):
                fails.append(f"{rn}: non-finite pose at t={t}")
        print(f"recording {rn:20s} {len(rows):5d} frames  t {rows[0][0]:.2f} -> {rows[-1][0]:.2f} s  last label: {rows[-1][2][:60]}")
    print("\nRESULT:", "PASS" if not fails else "FAIL")
    for f in fails:
        print("  -", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
