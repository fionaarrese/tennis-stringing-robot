"""smoke_knot_checkpoint.py - lightweight knot smoke test, NO physics is stepped.

Builds the dual-Panda 5H knot scene with the corrected experimental geometry (knot_final_assisted/kfa_core) and restores
the robot-tightened, released Parnell (HUMAN-INITIALIZED, robot-tightened) and the latest autonomous-knot resume point.
Reports the knot-core crossing signature of the restored Parnell. Needs knot-data.zip (docs/DATA.md).

    .venv\\Scripts\\python.exe tests\\smoke_knot_checkpoint.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KFA = ROOT / "six_mains" / "experimental" / "knot_final_assisted"
sys.path.insert(0, str(KFA))


def main():
    t0 = time.time()
    import kfa_core as K
    import kfa_run as KR
    run, _ = K.make_run("_smoke")                         # builds the dual-Panda scene; nothing is stepped
    print(f"knot scene built: nq {run.m.nq}, ngeom {run.m.ngeom}, {time.time() - t0:.1f} s", flush=True)
    ck = K.CK / "final_robot_tightened_parnell_released_stable.pkl"
    if not ck.exists():
        sys.exit(f"MISSING {ck.relative_to(ROOT)} (download knot-data.zip, docs/DATA.md)")
    s = K.load(run, ck)
    sig, info = KR.core_sig(run)
    print(f"OK      {ck.relative_to(ROOT)}  sim time {float(run.d.time):.3f} s  core crossings {len(sig)}  {sig}")
    design = (s.get("extra") or {}).get("design_core_signature") if isinstance(s, dict) else None
    if design is not None:
        print("        matches the Parnell design:", sig == design)
    auto = ROOT / "six_mains" / "checkpoints" / "knot_autonomous_final" / "dual_t3_after_F1.pkl"
    print(("OK      " if auto.exists() else "MISSING ") + str(auto.relative_to(ROOT)), "(autonomous-knot resume point)")
    sys.exit(0 if auto.exists() else 1)


if __name__ == "__main__":
    main()
