"""knot_wall_grasp: path setup + the tray-lowered, corrected-geometry scene (kaf_tray + kaf_run), checkpoints in a NEW folder."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in ("knot_autonomous_final", "knot_final_assisted", "knot_dual_panda_official", "knot_dual_panda", "knot_physics_refined"):
    sys.path.insert(0, str(EXP / p))
import kaf_tray  # noqa: E402,F401
import kaf_run  # noqa: E402
import kdo_run as R  # noqa: E402
K = kaf_run.K
C = K.C
SRC_CK = K.SIX / "checkpoints" / "knot_autonomous_final"
NEW_CK = K.SIX / "checkpoints" / "knot_wall_grasp"
NEW_CK.mkdir(parents=True, exist_ok=True)
RES = HERE / "results"
RES.mkdir(exist_ok=True)
