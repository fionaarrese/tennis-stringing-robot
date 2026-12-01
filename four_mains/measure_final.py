"""
measure_final.py - loop measurements re-computed from the saved physics states (no simulation).

    .venv\\Scripts\\python.exe four_mains\\measure_final.py      -> results/fc_final_measurements.json

Why: during the run, the "reaches out" and "height" numbers of the head link and of the second throat
loop were computed on the wrong stretch of string (a direction mix-up in FCRun._outside_loop, fixed
after the run; the loop LENGTHS were correct, and end A's loop used milestone 2's own function). This
script loads the saved states and measures all three loops with the corrected function.
"""
import json
import pickle
import sys
from pathlib import Path

import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fc_run  # noqa: E402

CKPT, RESULTS = HERE / "checkpoints", HERE / "results"


def main():
    run = fc_run.FCRun()
    S = run.S
    out = {}
    for step in ("A16", "B7", "B14", "B15", "B16"):
        with open(CKPT / f"after_{step}.pkl", "rb") as f:
            c = pickle.load(f)
        S.model.eq_data[:] = c["keep"]["eq_data"]
        mujoco.mj_setState(S.model, S.data, c["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(S.model, S.data)
        out[f"after_{step}"] = {"t_s": round(S.data.time, 1), "loops": run.all_loops(),
                                "hole_positions_from_end_A_mm": run.hole_order()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "fc_final_measurements.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
