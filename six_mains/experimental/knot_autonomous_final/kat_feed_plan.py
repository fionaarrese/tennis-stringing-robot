r"""kat_feed_plan.py - kdo_feed_plan (unchanged) with the tray change (kaf_tray) + the corrected experimental geometry and folders (kaf_run)."""
import sys
import kaf_tray  # noqa: F401
import kaf_run  # noqa: F401
import kdo_feed_plan as M
if __name__ == "__main__":
    sys.argv[0] = __file__
    M.main()
