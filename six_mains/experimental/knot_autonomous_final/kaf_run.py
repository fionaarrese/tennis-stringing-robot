r"""kaf_run.py - AUTONOMOUS dual-Panda knot attempt at official 5H with the corrected EXPERIMENTAL geometry
(knot_final_assisted/kfa_core: estimated M12 grommet, 0.9 mm strip, 3 mm rounded edge; M12 anchor leg on axis).
Runs the validated knot_dual_panda_official stage functions (kdo_run / kdp_run, unchanged) with the official placement
(P1 (0.55,-0.20) z 0.495, P2 (-0.55,0.05) z 0.85). Initial tail: the documented UNKNOTTED routed tail of kdp_core.tail_shape
(no crossing, wrap or tuck; tip 8 mm above the passage, Panda 2's open fingers placed around it = documented init).
Only the geometry differs from the old _o8/_o10 runs. Checkpoints: six_mains/checkpoints/knot_autonomous_final/.
    set KDO_LEAD=130 & .venv\Scripts\python.exe ...\kaf_run.py --tag _a1 --order R --to H6 --record
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KDO_LEAD", "130")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "knot_final_assisted"))
import kfa_core as K  # noqa: E402  (geometry patches + Frame)
import kdo_run as R  # noqa: E402

C = K.C
C.CK = K.SIX / "checkpoints" / "knot_autonomous_final"
C.CK.mkdir(parents=True, exist_ok=True)
C.RES = HERE / "results"
C.RES.mkdir(exist_ok=True)
C.VID = K.SIX.parent / "research_videos" / "knot_autonomous_final"
_PL0 = R.placement


def placement():
    res, C.RES = C.RES, K.OFF_RES
    try:
        return _PL0()
    finally:
        C.RES = res


R.placement = placement
if __name__ == "__main__":
    sys.argv[0] = __file__
    R.main()
