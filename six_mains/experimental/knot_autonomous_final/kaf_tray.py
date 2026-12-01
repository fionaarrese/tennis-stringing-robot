r"""kaf_tray.py - EXPERIMENTAL knot-scene change (approved 2026-12-01): the four-mains string tray (body fc_tray: a free
worldbody body, no joint, its 4 legs visual only, no equality / exclude with the TF7000 or the racket supports) and the start
guide that sits on it (fc_start_guide) are LOWERED by KAF_TRAY_DROP metres (default 0.35) or REMOVED (KAF_TRAY=remove:
collisions off, hidden). Nothing else changes (TF7000, supports, clamps, racket, corrected kfa_core geometry, string).
Import BEFORE kaf_run / kfa_core users build a scene; it wraps the (already kfa_core-patched) scene_fc.build_spec."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "knot_final_assisted"))
import kfa_core as K  # noqa: E402

MODE = os.environ.get("KAF_TRAY", "lower")
DROP = float(os.environ.get("KAF_TRAY_DROP", "0.35"))
INFO = {"mode": MODE, "drop_m": DROP if MODE == "lower" else None, "bodies": ["fc_tray", "fc_start_guide"]}
_bs1 = K.KS.scene_fc.build_spec


def _build_spec(*a, **kw):
    s = _bs1(*a, **kw)
    for bn in ("fc_tray", "fc_start_guide"):
        b = s.body(bn)
        if MODE == "remove":
            for g in b.geoms:
                g.contype, g.conaffinity = 0, 0
                g.rgba[3] = 0.0
        else:
            b.pos[2] = b.pos[2] - DROP
            if bn == "fc_tray":
                for g in b.geoms:
                    if g.name.startswith("fc_tray_leg"):        # visual legs: shorten so they still end at the floor
                        g.size[2] = g.size[2] - DROP / 2
                        g.pos[2] = g.pos[2] + DROP / 2
    K.GEOM_INFO["tray"] = INFO
    return s


K.KS.scene_fc.build_spec = _build_spec
