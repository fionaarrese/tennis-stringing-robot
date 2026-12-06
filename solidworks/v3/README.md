# Racket CAD model (v3): unofficial research reconstruction of a Wilson Blade 98 16×19

> **Unofficial research model.** This is a project-made reconstruction built from public specifications, a public
> stringing diagram and product photos. It is **not** a manufacturer CAD file and does not reproduce Wilson's internal
> frame geometry. "Wilson" and "Blade" are trademarks of their owner; this project is not affiliated with or endorsed by
> Wilson.

<p align="center"><img src="racket_v3_cad_preview.png" width="70%" alt="SolidWorks racket model, front and isometric views"></p>

## Files

| File | Format | Size | What it is |
|---|---|---|---|
| [`racket_v3_solidworks.SLDPRT`](racket_v3_solidworks.SLDPRT) | SolidWorks part (saved with SolidWorks 2025) | 2.0 MB | **Original editable model.** One solid body, 70 hole-cut features, document units mm (MMGS). |
| [`racket_v3_solidworks.STEP`](racket_v3_solidworks.STEP) | STEP AP203, mm | 4.5 MB | Neutral B-rep export of the same part, for other CAD tools. Exported from the `.SLDPRT` with SolidWorks (no remodelling). |
| [`racket_v3_solidworks_mm.STL`](racket_v3_solidworks_mm.STL) | binary STL, mm | 1.0 MB | Triangulated export of the same part, written by SolidWorks when the part was built. |
| [`racket_v3_cad_preview.png`](racket_v3_cad_preview.png) | PNG | 0.1 MB | SolidWorks front and isometric views of the part. |

### MuJoCo implementation of the same geometry
The simulation does not load the CAD files directly. It loads three files generated from the same parameters by
[`racket_v3/generate_racket_v3.py`](../../racket_v3/generate_racket_v3.py) and copied into [`racket/`](../../racket/):

| File | Units | Content |
|---|---|---|
| [`racket/racket_visual.stl`](../../racket/racket_visual.stl) | m | Visual mesh (watertight, 3 mm rounded frame edges) |
| [`racket/racket_collision.json`](../../racket/racket_collision.json) | m | Collision model: 844 convex pieces that leave every hole open |
| [`racket/hole_data.json`](../../racket/hole_data.json) | m | The 70 holes: entry, exit, centre, axis direction, length, Wilson label and the source of each value |

These are loaded by [`build_scene.py`](../../build_scene.py) and
[`stringing_machine/scene_tf7000.py`](../../stringing_machine/scene_tf7000.py). The files in `racket_v3/` are byte-identical
copies, together with the reference numbers ([`reference/reference_data.json`](../../racket_v3/reference/reference_data.json)),
citations ([`reference/SOURCES.txt`](../../racket_v3/reference/SOURCES.txt)) and the validation report
([`validation/summary.md`](../../racket_v3/validation/summary.md)).

## Which model was used in the simulation
**`racket_v3_solidworks.SLDPRT` (v3) is the CAD counterpart of the racket used in every validated simulation in this
repository** (four-main stringing and the bimanual knot experiment). Checks on 2026-12-05:
- The SolidWorks STL shows an open 4.0 mm bore at each of the 70 hole positions and axes that the simulation reads from
  `racket/hole_data.json`, with material around every bore (70/70). This is the same test as
  `racket_v3/validate_v3.py` (section D2).
- Overall size: SolidWorks 685.0 × 262.5 × 39.5 mm, MuJoCo mesh 685.8 × 262.5 × 39.5 mm. The difference is edge rounding
  at the butt cap.
- The part and the MuJoCo files were generated from the same, unchanged `generate_racket_v3.py` on 2026-10-29.

Earlier racket versions (v1 simple oval, v2 first Blade-like outline) were superseded before the stringing experiments.
They are not published.

## Why a custom CAD model was necessary
Robotic threading depends on the exact position and axis of each grommet hole. Typical holes are 9–16 mm long and 4 mm in
diameter, and the robot's planner and the string-contact model need them to about a millimetre. No manufacturer CAD is
publicly available. Generic racket meshes have the right outline but no through-holes, or holes placed without regard to
the real 16×19 pattern. The project therefore rebuilt the frame from public sources, with every hole on its real string
line, so that a string can physically pass through the frame in simulation.

## How the geometry was built
Sources (full citations in `racket_v3/reference/SOURCES.txt`; the reference PDF and photos themselves are not
redistributed):
- **Specification** (Wilson Blade 98 16×19 v9): length 685.8 mm (27 in), head 98 sq in, beam 20.6 mm, 16×19 pattern,
  "Parallel Drilling".
- **Wilson stringing diagram** (Blade 98 16×19, 2019, vector drawing): string-bed outline and the 16 main and 19 cross
  string lines. Scaled so that the string bed is 98 sq in.
- **Product photos** (v9 front and throat views, scaled from the 685.8 mm length): outer head outline, throat arms and
  opening, shaft, grip and butt cap.

Construction of the SolidWorks part (by a generated SolidWorks macro, `make_racket_v3.swb`, run through the SolidWorks API
by `racket_v3/run_solidworks_v3.py`):
1. The footprint (outer outline, string bed, throat opening) is sketched in the string plane and extruded 20.6 mm
   symmetrically about it (the beam).
2. The handle and butt cap are octagonal prisms following the photo widths.
3. **Through-holes:** each of the 70 holes is a separate cut feature. A reference plane is placed perpendicular to the
   hole axis through the hole centre. A circle of 4.0 mm diameter is sketched on it and cut symmetrically through the frame
   over the hole length plus 6 mm. This gives a straight, round bore from the outside of the frame into the string bed.
   - Each hole lies where its string line meets the string bed.
   - 52 holes are drilled exactly parallel to their string, as in Wilson's parallel drilling.
   - At the tight curves of the head and throat a parallel bore would leave the frame or break into a neighbouring hole.
     There, the axis is tilted by a limited angle (18 holes; 6–56° from the string direction).
   - 8 holes are also moved apart by 1.25–1.5 mm along the frame.
   - `hole_data.json` records, for every hole, whether its position and direction come from the diagram or are such an
     estimate.

## Coordinates, units and main dimensions
- **CAD files (SLDPRT, STEP, STL): millimetres.** MuJoCo files: metres.
- Racket frame used by all files: origin at the centre of the string bed; +x along the racket toward the tip of the head;
  y across the head; z perpendicular to the string plane.
- In the simulation the racket sits at world position (0.45, 0, 0.25) m with quaternion (0, 0, 0.7071, 0.7071) (w, x, y, z)
  (`hole_data.json`, `racket_pose_in_world`).

| Quantity | Value | Source |
|---|---|---|
| Overall length | 685.8 mm (SolidWorks part 685.0 mm) | specification |
| Head width | 262.5 mm | photo |
| Beam (frame thickness normal to the string plane) | 20.6 mm | specification |
| Grip / butt cap thickness | up to 39.5 mm | photo + estimate |
| String bed | 327.4 × 244.0 mm, 98.4 sq in | diagram |
| Frame width in the string plane | 9.24 mm (sides), 13.4 mm (tip, with bumper), 12.3 mm (throat bridge) | photo |
| Holes | 70 (32 main + 38 cross), Ø 4.0 mm, 9.2–16.3 mm long | diagram; diameter estimated |

## How to open and use it
- **SolidWorks:** open `racket_v3_solidworks.SLDPRT` (SolidWorks 2025 or newer). The feature tree contains the base
  extrusion, the grip prisms and one cut per hole, so holes can be edited one at a time.
- **Other CAD tools** (FreeCAD, Fusion, Onshape, CATIA, …): import `racket_v3_solidworks.STEP` and set units to mm.
- **Mesh tools, 3D printing, quick viewing:** `racket_v3_solidworks_mm.STL` (mm).
- **MuJoCo:** use the generated files in `racket/` as `build_scene.py` does. The `.SLDPRT` and STEP files are not read by the
  simulation.
- To rebuild the part, run `racket_v3/run_solidworks_v3.py`. It needs SolidWorks and `pywin32` (Windows only). It also needs
  the macro `solidworks/v3/make_racket_v3.swb`, which `racket_v3/generate_racket_v3.py` writes. That generated macro is not
  committed because it contains absolute local paths. Regenerating it also needs the earlier helper macro
  `solidworks/make_racket.swb` (v2), which is not part of this repository. **Rebuilding is not needed to use the model.**
  - Running `generate_racket_v3.py` overwrites the files in `racket_v3/`, but not the files the simulation loads in
    `racket/`.

## Known geometric approximations
- Outline accuracy is about ±1–2 mm (diagram drawing accuracy, photo measurement). The diagram is for the 2019 model; the
  outline was cross-checked against v9 photos.
- **Estimates** (not visible in any source):
  - hole diameter 4.0 mm;
  - bumper extent ±50° around the tip;
  - grip depth and octagon bevel (assumed grip size);
  - shape of the throat bridge across its width;
  - the tilted and moved holes listed above.
- The frame is a **solid prismatic body**. It has no hollow composite tube, no beam taper, no grommet strip, bumper guard
  or grommet sleeves, and no shaped grommet entry or exit.
  - The CAD part has sharp edges. The MuJoCo mesh has 3 mm rounded edges.
  - The knot experiments add a simplified grommet strip in the simulation scene (`six_mains/experimental/knot_*`); it is not part of this CAD part.
- There is no handle taper, grip wrap, bumper or paint detail. Mass and balance are not modelled.
- Holes are straight cylinders. Real grommet holes are often slightly countersunk or oval.
- 3 of the 19 cross-string pairs cannot be passed by a perfectly straight 1.3 mm string without bending
  (`validation/summary.md`).

## Citing
Suggested wording:

> Racket geometry: unofficial CAD reconstruction of a Wilson Blade 98 16×19 (v9) tennis racket, created for this study
> in SolidWorks from public specifications, the 2019 Wilson stringing diagram and product photographs. It has 70
> individually modelled 4.0 mm through-holes on the 16×19 string lines and is available as SLDPRT, STEP and STL, with the
> corresponding MuJoCo model, at https://github.com/fionaarrese/tennis-stringing-robot/tree/main/solidworks/v3.
