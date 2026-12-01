r"""kfa_init.py - HUMAN-ASSISTED INITIALISATION check (no physics stepping): builds the corrected 5H variant with the
refined Parnell (loose, kpr_scene.parnell_wp at ua/ua2) and reports overlaps vs the new geometry + topology."""
import json, sys
import kfa_core as K
ua, ua2 = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (1.6, -1.8)
run, pl = K.make_run("_init", ua, ua2)
park = K.park_arms(run)
info = run.check()
pen = K.penetrations(run)
r = {"park_collisions": park, "ua": ua, "ua2": ua2, "geometry": K.GEOM_INFO, "penetration_min_dist_mm": pen, "topology": info["topology"],
     "tail_tail_gap_mm": info["tail_tail_gap_mm"], "tail_anchor_gap_mm": info["tail_anchor_gap_mm"], "frame_gap_mm": info["frame_gap_mm"],
     "frame_gap_geom": info["frame_gap_geom"], "overlaps_t0": info["overlaps_at_t0"][:10], "tip_local_mm": run.tip_local()}
print(json.dumps(r, indent=1, default=str))
(K.C.RES / f"init_{ua:+.1f}_{ua2:+.1f}.json").write_text(json.dumps(r, indent=1, default=str))
