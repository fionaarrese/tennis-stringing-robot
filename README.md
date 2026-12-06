# Robotic Tennis Racket Stringing in MuJoCo

Stringing a tennis racket by hand is slow and repetitive, so I wanted to see how far robot arms could get with it in
simulation. In this project, Franka Panda arms in MuJoCo work with a stringing machine's clamps to thread one long,
flexible string through a racket frame. Two Pandas then try to tie a simple knot in it. Everything here is simulation
only, with no real hardware.

## Demos

<p align="center">
  <img src="docs/media/09_final_four_mains.png" width="49%" alt="Four main strings threaded">
  <img src="docs/media/22d_bimanual_overhand_near_frame_progress.png" width="49%" alt="Two robots tightening an overhand knot">
</p>

Videos (from the [v2.0-final release](https://github.com/fionaarrese/tennis-stringing-robot/releases/tag/v2.0-final)):
- [Stringing the four centre mains, short version (0:49)](https://github.com/fionaarrese/tennis-stringing-robot/releases/download/v2.0-final/08_main_stringing_presentation.mp4)
- [Stringing the four centre mains, full run (3:05)](https://github.com/fionaarrese/tennis-stringing-robot/releases/download/v2.0-final/final_mains_demo.mp4)
- [Two robots tying an overhand knot (0:37)](https://github.com/fionaarrese/tennis-stringing-robot/releases/download/v2.0-final/21d_bimanual_overhand_near_frame_progress.mp4)

<p align="center">
  <img src="docs/media/01_racket_model.png" width="32%" alt="Racket model">
  <img src="docs/media/02_franka_panda_custom_gripper.png" width="32%" alt="Panda with modified fingers">
  <img src="docs/media/03_tecnifibre_machine.png" width="32%" alt="Stringing machine model">
</p>

## Main contributions
- **Racket model:** a SolidWorks model based on the Wilson Blade 98 16x19, with all 70 string holes modelled as real
  through-holes. It's an unofficial reconstruction from public sources ([CAD files and notes](solidworks/v3/README.md)).
- **Stringing machine:** a simplified Tecnifibre TF7000 with a turntable and two clamps that move on their own rails.
- **Gripper fingers:** slim, tapered fingertips with V-groove pads for the Panda, so it can hold a 1.25 mm string close
  to the frame.
- **String model:** one continuous 3.3 m string made of small capsule segments with bending stiffness. For the knot I
  added a version that can bend permanently.
- **Clamp-assisted stringing:** one Panda threads and pulls the string while the machine's two clamps hold it in place.
- **Bimanual knot tying:** two Pandas pass the string end through a loop, hand it over, pull it through and tighten it.

## Results
What worked:
- The robot threaded the string, split it at its midpoint and strung the four centre mains (M08, M07, M06 and M09). The
  clamps took turns holding the string.
- In the knot experiment, the two robots pushed the end through a loop, handed it over with the correct grasp, pulled it
  through and tightened it to a knot about 30 mm wide, about 51 mm from the hole.

What is still incomplete:
- M07 is only partly seated, and one step (preparing the second string end) used a small virtual "helping hand".
- No string is tensioned, and the other 12 mains and all the crosses are not done.
- For the knot, the starting loop was placed by hand. The knot is still loose, not pulled tight against the frame, and
  releasing it was not tested.

More detail: [results](docs/experimental_results.md) and [limitations](docs/limitations.md).

## Getting started
Tested on Windows 11 with Python 3.13.
```powershell
git clone https://github.com/fionaarrese/tennis-stringing-robot.git
cd tennis-stringing-robot
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
The saved simulation states are too big for git. Download and unzip them first ([instructions](docs/DATA.md)). Then:
```powershell
.venv\Scripts\python.exe demo.py replay         # replay the four-main stringing
.venv\Scripts\python.exe demo.py replay-knot    # replay the knot experiment
.venv\Scripts\python.exe demo.py check          # quick checks (no physics)
```

## Documentation
[Methodology](docs/methodology.md) · [reproducibility](docs/reproducibility.md) ·
[racket CAD](solidworks/v3/README.md) · [third-party notices](THIRD_PARTY_NOTICES.md). The Panda model comes from
MuJoCo Menagerie (Apache-2.0). Wilson, Blade, Tecnifibre and TF7000 are trademarks of their owners; this project is not
affiliated with them.

## AI-use disclosure
I used Claude Code (Anthropic's AI coding assistant) throughout this project. It helped write and debug the code and
build the simulation, and it helped run and analyse the experiments. I set the goals, made the design decisions and
reviewed the results.
