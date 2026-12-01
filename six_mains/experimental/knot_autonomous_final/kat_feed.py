r"""kat_feed.py - kdo_feed (unchanged) with the tray change (kaf_tray) + the corrected experimental geometry and folders (kaf_run)."""
import sys
import kaf_tray  # noqa: F401
import kaf_run  # noqa: F401
import kdo_feed as M
if __name__ == "__main__":
    sys.argv[0] = __file__
    M.main()
