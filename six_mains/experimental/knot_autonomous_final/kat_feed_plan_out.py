r"""kat_feed_plan_out.py - kdo_feed_plan (unchanged logic) with the tray lowered (kaf_tray) and Panda 1's take-up directions
tried OUTWARD first (+W, i.e. away from the frame, the workspace the tray used to block), then the old downward set."""
import sys
import kaf_tray  # noqa: F401
import kaf_run  # noqa: F401
import kdo_feed_plan as M
M.TAKE_DIRS[:] = [(0, 1), (0.27, 1), (-0.27, 1), (0.58, 1), (-0.58, 1)] + list(M.TAKE_DIRS)
if __name__ == "__main__":
    sys.argv[0] = __file__
    M.main()
