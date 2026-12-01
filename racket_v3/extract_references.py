"""
extract_references.py - turn the Wilson Blade 98 16x19 references into numbers for racket v3.

    .venv\\Scripts\\python.exe racket_v3\\extract_references.py

Reads (racket_v3/reference/, see SOURCES.txt):
  wilson_blade98_16x19_2019.pdf   official Wilson stringing diagram (vector drawing, 2019 model)
  v9_front_photo.jpg              front product photo of the v9

Writes racket_v3/reference/reference_data.json with, for every value, where it comes from:
  diagram  string-bed (inside of the frame) outline, the 16 main and 19 cross string lines and
           where each line meets the frame. Scaled so the string bed is 98 sq in (v9 spec).
  photo    outer outline of the whole racket (head, throat, shaft, grip, butt cap) and the throat
           opening, scaled from the 685.8 mm length (v9 spec).
Both are made left/right symmetric (the drawing and the photo differ by ~1-2 mm side to side).

Racket coordinates (same convention as v1/v2): x along the racket toward the tip of the head,
y across, origin = center of the string bed. All lengths in millimeters in this file.
"""
import json
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
HEAD_SIZE_MM2 = 98 * 645.16          # 98 sq in (v9 spec)
LENGTH_MM = 685.8                    # 27 in (v9 spec)


# ---------------------------------------------------------------------------- diagram
def diagram():
    page = pymupdf.open(REF / "wilson_blade98_16x19_2019.pdf")[0]
    draws = page.get_drawings()

    def color(g, key):
        return tuple(round(c, 2) for c in (g.get(key) or ()))

    # Frame = black filled slices; rasterize them (10 px per pt) in the head area.
    X0, Y0, S = 140.0, 80.0, 10.0
    img = Image.new("L", (int(350 * S), int(500 * S)), 0)
    dr = ImageDraw.Draw(img)
    for g in draws:
        if color(g, "fill") != (0.0, 0.0, 0.0) or g.get("color"):
            continue
        pts = [(p.x, p.y) for it in g["items"] for p in it[1:] if isinstance(p, pymupdf.Point)]
        if pts and all(X0 < x < X0 + 350 and Y0 < y < Y0 + 500 for x, y in pts):
            dr.polygon([((x - X0) * S, (y - Y0) * S) for x, y in pts], fill=255)
    frame = np.array(img) > 0

    # String bed = background region inside the head (flood fill from the middle).
    from collections import deque
    h, w = frame.shape
    bed = np.zeros_like(frame)
    seed = (int((285 - Y0) * S), int((313 - X0) * S))
    queue = deque([seed])
    bed[seed] = True
    while queue:
        r, c = queue.popleft()
        for r2, c2 in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= r2 < h and 0 <= c2 < w and not frame[r2, c2] and not bed[r2, c2]:
                bed[r2, c2] = True
                queue.append((r2, c2))
    area_pt2 = bed.sum() / S ** 2
    k = float(np.sqrt(HEAD_SIZE_MM2 / area_pt2))            # mm per pt
    rows, cols = np.nonzero(bed)
    xc = (cols.min() + cols.max()) / 2 / S + X0              # bed center (pt)
    yc = (rows.min() + rows.max()) / 2 / S + Y0

    def to_local(xp, yp):
        """diagram (pt, y down, tip up) -> racket mm (x toward the tip, y across)."""
        return np.array([-(yp - yc) * k, (xp - xc) * k])

    # Bed outline in polar form around the center: farthest bed pixel per angle, made symmetric.
    lx = -((rows / S + Y0) - yc) * k
    ly = ((cols / S + X0) - xc) * k
    ang = np.arctan2(ly, lx)
    rad = np.hypot(lx, ly)
    nb = 720
    bins = ((ang + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    rmax = np.zeros(nb)
    np.maximum.at(rmax, bins, rad)
    rmax = np.where(rmax > 0, rmax, np.nan)
    theta = (np.arange(nb) + 0.5) / nb * 2 * np.pi - np.pi
    mirror = (nb - 1 - np.arange(nb))                         # theta -> -theta
    r_sym = np.nanmean(np.stack([rmax, rmax[mirror]]), axis=0)
    r_sym = np.convolve(np.concatenate([r_sym[-3:], r_sym, r_sym[:3]]), np.ones(7) / 7, mode="valid")
    bed_outline = np.stack([r_sym * np.cos(theta), r_sym * np.sin(theta)], 1)

    # String lines: thin (1.68 pt) red = crosses, black = mains.
    thin = [g for g in draws if g.get("width") and abs(g["width"] - 1.68) < 0.01]
    crosses = sorted([g["rect"] for g in thin if color(g, "color") == (1.0, 0.0, 0.0)], key=lambda r: r.y0)
    mains = sorted([g["rect"] for g in thin if color(g, "color") == (0.0, 0.0, 0.0) and g["rect"].height > 100],
                   key=lambda r: r.x0)
    assert len(crosses) == 19 and len(mains) == 16, (len(crosses), len(mains))
    main_y = np.array([((r.x0 + r.x1) / 2 - xc) * k for r in mains])            # across (mm), left -> right
    main_y_sym = (np.abs(main_y[8:]) + np.abs(main_y[:8][::-1])) / 2            # 8 values, center -> out
    cross_x = np.array([-((r.y0 + r.y1) / 2 - yc) * k for r in crosses])        # along (mm), tip -> throat
    # Where each line meets the inside of the frame (its two ends), local mm.
    main_ends = [[to_local((r.x0 + r.x1) / 2, r.y0).tolist(), to_local((r.x0 + r.x1) / 2, r.y1).tolist()] for r in mains]
    cross_ends = [[to_local(r.x0, (r.y0 + r.y1) / 2).tolist(), to_local(r.x1, (r.y0 + r.y1) / 2).tolist()] for r in crosses]
    return {
        "scale_mm_per_pt": k, "string_bed_area_pt2": area_pt2, "bed_center_pt": [float(xc), float(yc)],
        "string_bed_size_mm": [float(np.nanmax(lx) - np.nanmin(lx)), float(np.nanmax(ly) - np.nanmin(ly))],
        "bed_outline_mm": bed_outline.round(3).tolist(),
        "main_y_mm_raw": main_y.round(3).tolist(), "main_y_mm_symmetric": main_y_sym.round(3).tolist(),
        "main_left_right_difference_mm": (np.abs(main_y[8:]) - np.abs(main_y[:8][::-1])).round(2).tolist(),
        "cross_x_mm": cross_x.round(3).tolist(),
        "main_line_ends_mm": main_ends, "cross_line_ends_mm": cross_ends,
        "rules": {"mains_skip": ["8T", "8H"], "mains_tie_off": ["5H"], "crosses_start": "8H (top)",
                  "crosses_tie_off_one_piece": ["6T"], "crosses_tie_off_two_piece": ["9H", "6T"],
                  "string_length": "one piece 11.0 m, or 6.1 m mains + 5.2 m crosses; start mains at head"},
    }


# ---------------------------------------------------------------------------- photo
def photo():
    im = np.asarray(Image.open(REF / "v9_front_photo.jpg").convert("RGB")).astype(float)
    mn, mx = im.min(-1), im.max(-1)
    racket = (mn < 215) | ((mx - mn) / np.maximum(mx, 1) > 0.15)
    rows = np.flatnonzero(racket.sum(1) > 3)
    top, bottom = rows.min(), rows.max()
    mmpx = LENGTH_MM / (bottom - top)

    def runs(row):
        r = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(int), [0]])))
        return [(a, b - 1) for a, b in zip(r[::2], r[1::2]) if b - a > 2]

    # center line: straight line fitted through the middle of the racket on every row
    ys, centers = [], []
    for y in range(top, bottom + 1):
        rr = runs(racket[y])
        if rr:
            ys.append(y)
            centers.append((rr[0][0] + rr[-1][1]) / 2)
    fit = np.polyfit(ys, centers, 1)
    profile = []
    for y in range(top, bottom + 1):
        rr = runs(racket[y])
        if not rr:
            continue
        c = np.polyval(fit, y)
        half = ((c - rr[0][0]) + (rr[-1][1] - c)) / 2 * mmpx              # symmetric outer half-width
        # throat opening: background run that contains the center line, between two racket runs
        gap = None
        for (a0, a1), (b0, b1) in zip(rr, rr[1:]):
            if a1 < c < b0 and (b0 - a1) * mmpx > 1.0:
                gap = ((c - a1) + (b0 - c)) / 2 * mmpx
        profile.append([round((y - top) * mmpx, 3), round(half, 3), None if gap is None else round(gap, 3)])
    prof = np.array([[p[0], p[1], np.nan if p[2] is None else p[2]] for p in profile])
    # ALL background gaps between racket parts from 325 mm to the throat apex (not only the one at the
    # center line): the throat opening also has two upper corners beside the ends of the bridge.
    gaps = []
    for y in range(top, bottom + 1):
        dist = (y - top) * mmpx
        if not 325 <= dist <= 490:
            continue
        rr = runs(racket[y])
        c = np.polyval(fit, y)
        for (a0, a1), (b0, b1) in zip(rr, rr[1:]):
            g0, g1 = (a1 - c) * mmpx, (b0 - c) * mmpx
            if g1 - g0 < 1.0:
                continue                                          # highlights / grommet edges, not a gap
            for lo, hi in ((g0, g1), (-g1, -g0)):                 # right side, and left side mirrored
                if hi > 0:
                    gaps.append([round(dist, 3), round(max(lo, 0.0), 3), round(hi, 3)])
    # Throat opening = the gap BELOW the throat bridge. (The white strings in the string bed also look
    # like a gap, so first find the bridge: the rows between 300 and 420 mm with no gap at the center.)
    has_gap = ~np.isnan(prof[:, 2])
    zone = (prof[:, 0] > 300) & (prof[:, 0] < 420)
    bridge_rows = np.flatnonzero(zone & ~has_gap)
    last_bridge = bridge_rows.max()
    i = last_bridge + 1
    while i < len(prof) and has_gap[i]:
        i += 1
    opening = prof[last_bridge + 1:i]
    bridge_span_mm = [float(prof[bridge_rows.min(), 0]), float(prof[last_bridge, 0])]
    return {
        "mm_per_px": mmpx, "tilt_px_per_row": float(fit[0]),
        "outer_half_width_mm": prof[:, :2].round(3).tolist(),                  # [distance from tip, half width]
        "throat_opening_half_width_mm": opening[:, [0, 2]].round(3).tolist(),  # [distance from tip, half width]
        "head_max_outer_width_mm": float(2 * prof[prof[:, 0] < 300, 1].max()),
        "head_max_outer_width_at_mm": float(prof[prof[:, 0] < 300][np.argmax(prof[prof[:, 0] < 300, 1]), 0]),
        "throat_opening_top_mm": float(opening[0, 0]), "throat_opening_apex_mm": float(opening[-1, 0]),
        "bridge_rows_mm_from_tip": bridge_span_mm,
        "throat_gaps_mm": gaps,          # [distance from tip, |y| from, |y| to] (both sides folded onto +y)
        "grip_size_label": "3 | 4 3/8 (printed on the throat, v9_throat_photo.jpg)",
    }


def main():
    data = {"diagram": diagram(), "photo": photo(),
            "sources": (REF / "SOURCES.txt").read_text(encoding="utf-8")}
    d, p = data["diagram"], data["photo"]
    # Frame width in the string plane from the two references together: (photo outer width - diagram bed width) / 2
    data["derived"] = {"frame_width_sides_mm": (p["head_max_outer_width_mm"] - d["string_bed_size_mm"][1]) / 2}
    (REF / "reference_data.json").write_text(json.dumps(data, indent=1))
    print(f"diagram: {d['scale_mm_per_pt']:.4f} mm/pt; string bed {d['string_bed_size_mm'][0]:.1f} long x "
          f"{d['string_bed_size_mm'][1]:.1f} wide (98 sq in)")
    print("  mains (mm from the center, symmetric):", [round(v, 1) for v in d["main_y_mm_symmetric"]])
    print("  main left/right drawing difference (mm):", d["main_left_right_difference_mm"])
    print("  crosses (mm along the racket):", [round(v, 1) for v in d["cross_x_mm"]])
    print(f"photo: {p['mm_per_px']:.4f} mm/px, tilt {p['tilt_px_per_row']:.4f} px/row; head max outer width "
          f"{p['head_max_outer_width_mm']:.1f} mm at {p['head_max_outer_width_at_mm']:.0f} mm from the tip")
    print(f"  throat bridge (no gap at the center) from {p['bridge_rows_mm_from_tip'][0]:.1f} to "
          f"{p['bridge_rows_mm_from_tip'][1]:.1f} mm; throat opening from {p['throat_opening_top_mm']:.1f} to "
          f"{p['throat_opening_apex_mm']:.1f} mm from the tip")
    print("  outer half-width (mm) at:", {int(d_): round(h_, 1) for d_, h_ in p["outer_half_width_mm"][::150]})
    print("  opening half-width (mm) at:", {int(d_): round(h_, 1) for d_, h_ in p["throat_opening_half_width_mm"][::40]})
    print(f"derived frame width (sides): {data['derived']['frame_width_sides_mm']:.2f} mm")


if __name__ == "__main__":
    main()
