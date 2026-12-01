r"""kaf_feed_cont.py - runs knot_dual_panda_official/kdo_feed_cont.py (unchanged) with the corrected experimental geometry and the
knot_autonomous_final folders (imports kaf_run first)."""
import sys
import kaf_run  # noqa: F401  (geometry patches, folders, placement)
import kdo_feed_cont as M
if __name__ == "__main__":
    M.main()
