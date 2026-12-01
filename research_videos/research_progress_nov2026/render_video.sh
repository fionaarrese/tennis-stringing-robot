#!/usr/bin/env bash
# Memory-efficient render: one part per Python process (memory freed between parts), then lossless join, then shots.
# Re-running skips finished parts. Do not run at the same time as a physics simulation.
set -e
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
for p in $($PY make_progress_video.py parts 2>/dev/null | tail -1); do
  $PY make_progress_video.py part "$p" 2>&1 | grep -v -i "warn"
done
$PY make_progress_video.py join 2>&1 | grep -v -i "warn"
$PY make_progress_video.py shots 2>&1 | grep -v -i "warn"
echo RENDER_DONE
