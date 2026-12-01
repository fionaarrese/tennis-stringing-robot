#!/usr/bin/env bash
# One part per Python process (memory freed between parts), then a lossless join and the screenshots.
# Do not run at the same time as a physics simulation.
set -e
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
for p in $($PY make_final_demo.py parts 2>/dev/null | tail -1); do
  if [ ! -s "_parts/$p.mp4" ] || [ "$1" == "force" ]; then $PY make_final_demo.py part "$p" 2>&1 | grep -v -i "warn"; fi
done
$PY make_final_demo.py join 2>&1 | grep -v -i "warn" | tail -2
$PY make_final_demo.py shots 2>&1 | grep -v -i "warn"
echo RENDER_DONE
