"""A quick look at the fortune teller sheet with pictures in its square regions (triangles left blank).

Every square region's drawn up runs along one of its diagonals. To show each picture whole, its edges go along the
square's edges instead, so its up is the drawn arrow turned 45 degrees clockwise, the same in every square.

Order: going around counterclockwise, so that turning the sheet clockwise a quarter turn at a time brings the
pictures to the top in order (top-left, then bottom-left, bottom-right, top-right for the outside squares; top,
left, bottom, right for the inside squares).

The triangles carry the eightfold path in Khmer (words/1.png .. 8.png, from words.py), on silk sampled from the
paintings, in the same order as the pictures: counterclockwise from the top-left triangle. STYLE "ink" writes all
eight in the paintings' dark teal ink; "groups" colors them by the three trainings: wisdom (1-2) vermilion,
ethics (3-5) green, concentration (6-8) teal, all three taken from the paintings. "fill" (the default) puts the
words in white on those three colors instead of on silk.

With --print it makes the sheet to print and fold instead: no region outlines or creases over the pictures, only
the cut line with short ticks outside it where the creases meet the edge, and the pictures at full resolution.

usage: python preview.py SIGHTS_DIR TRUTHS_DIR OUT.pdf [OUT.png] [fill|ink|groups] [--print]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.transforms import Affine2D
from PIL import Image

import label_sheet as ls
from regions import REGIONS, LINE, inside

SIGHTS = {"outside top-left": "pick_old_man", "outside bottom-left": "pick_sick_man",
          "outside bottom-right": "pick_dead_man", "outside top-right": "pick_ascetic"}
TRUTHS = {"inside top": "suffering", "inside left": "cause", "inside bottom": "end", "inside right": "path"}
WORDS = ["triangle top-left", "triangle left-top", "triangle left-bottom", "triangle bottom-left",
         "triangle bottom-right", "triangle right-bottom", "triangle right-top", "triangle top-right"]
SILK = "#c7a88b"        # sampled from the eight paintings (light background tones)
INK = "#2d4c52"         # their darkest outlines
GROUPS = ["#b54f35"] * 2 + ["#4e6952"] * 3 + ["#1f495c"] * 3      # vermilion, green, teal, also sampled
WORD_DIR = Path(__file__).parent / "words"


def box_fit(poly, up, aspect, h=None):
    """With h None: the tallest word box (length aspect * h along the reading direction) that fits in the region.
    With h given: the center of that box, placed in the middle of where it fits. Sheet cells."""
    p = np.array(poly, float); u = np.array(up, float); r = np.array([-u[1], u[0]])
    corners = lambda c, hh: c + np.array([sx * aspect * hh / 2 * r + sy * hh / 2 * u for sx in (-1, 1) for sy in (-1, 1)])
    grid = [np.array([x, y]) for x in np.linspace(p[:, 0].min(), p[:, 0].max(), 61)
            for y in np.linspace(p[:, 1].min(), p[:, 1].max(), 61)]
    if h is not None:
        ok = [c for c in grid if inside(corners(c, h), poly)]
        return np.mean(ok, axis=0)
    best = 0
    for c in grid:
        lo, hi = best, 4.0
        if not inside(corners(c, lo + 1e-9), poly):
            continue
        for _ in range(25):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if inside(corners(c, mid), poly) else (lo, mid)
        best = lo
    return best


def find(folder, stem):
    hits = sorted(Path(folder).glob("*" + stem + "*.png"))
    assert len(hits) == 1, f"want one *{stem}*.png in {folder}, found {len(hits)}"
    return hits[0]


def place(ax, to_page, img, c, w, h, u):
    """Draw img (rows top to bottom) as a w x h box centered at c with its up along u, in sheet cells."""
    u = np.asarray(u, float); r = np.array([-u[1], u[0]])
    pts = [np.array(to_page(*(c + (x - 0.5) * w * r + (y - 0.5) * h * u))) for x, y in ((0, 0), (1, 0), (0, 1))]
    ex, ey, o = pts[1] - pts[0], pts[2] - pts[0], pts[0]
    T = Affine2D(np.array([[ex[0], ey[0], o[0]], [ex[1], ey[1], o[1]], [0, 0, 1]]))
    return ax.imshow(img, extent=(0, 1, 0, 1), transform=T + ax.transData, interpolation="bilinear")


def draw_words(ax, to_page, style):
    from matplotlib.colors import to_rgb
    masks = [np.asarray(Image.open(WORD_DIR / f"{i}.png"))[..., 3] / 255 for i in range(1, 9)]
    aspects = [m.shape[1] / m.shape[0] for m in masks]
    h = 0.9 * min(box_fit(REGIONS[n][1], REGIONS[n][2], a) for n, a in zip(WORDS, aspects))   # one size for all
    for i, (name, m, a) in enumerate(zip(WORDS, masks, aspects)):
        _, poly, up = REGIONS[name]
        bg = GROUPS[i] if style == "fill" else SILK
        ax.add_patch(Polygon([to_page(*q) for q in poly], closed=True, fc=bg, ec="none"))
        color = {"fill": "white", "ink": INK}.get(style, GROUPS[i])
        img = np.dstack([np.broadcast_to(to_rgb(color), m.shape + (3,)), m])
        place(ax, to_page, img, box_fit(poly, up, a, h), a * h, h, up).set_zorder(2)   # above the silk patch


def crease_ticks(ax, length=5):
    """Short lines outside the square where each crease meets its edge, to line the folds up with."""
    ends = set()
    for (x1, y1, x2, y2) in ls.creases():
        for x, y in ((x1, y1), (x2, y2)):
            if x in (0, 1) or y in (0, 1):
                ends.add((x, y))
    for x, y in ends:
        dx = -1 if x == 0 else 1 if x == 1 else 0
        dy = -1 if y == 0 else 1 if y == 1 else 0
        px, py = ls.X0 + x * ls.SIDE, ls.Y0 + y * ls.SIDE
        for ex, ey in ((dx, 0), (0, dy)):          # at a corner, one tick along each edge's outward direction
            if ex or ey:
                ax.plot([px + ex * 1.5, px + ex * (1.5 + length)], [py + ey * 1.5, py + ey * (1.5 + length)],
                        color="black", lw=0.4)


def main(sights_dir, truths_dir, out_pdf, out_png=None, style="fill", printing=False):
    fig = plt.figure(figsize=(ls.PAGE[0] * ls.MM, ls.PAGE[1] * ls.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, ls.PAGE[0]); ax.set_ylim(0, ls.PAGE[1]); ax.set_aspect("equal"); ax.axis("off")
    to_page = lambda x, y: (ls.X0 + x * ls.CELL, ls.Y0 + ls.SIDE - y * ls.CELL)
    files = {r: find(sights_dir, s) for r, s in SIGHTS.items()} | {r: find(truths_dir, t) for r, t in TRUTHS.items()}
    for name, (kind, poly, up) in REGIONS.items():
        outline = Polygon([to_page(*q) for q in poly], closed=True, fill=False, ec=LINE, lw=1.0, visible=not printing)
        if name in files:
            p = np.array(poly, float); c = p.mean(0)
            u = np.array(up, float)
            # Fit the whole picture: its edges along the square's edges, so up turns 45 degrees clockwise from the
            # drawn arrow (the same way in every square, so the clockwise order still holds).
            u = np.array([u[0] - u[1], u[0] + u[1]]) / np.sqrt(2)
            side = np.linalg.norm(p[1] - p[0])                                # the square's side
            r = np.array([-u[1], u[0]])
            # unit picture square (x right, y up) -> sheet cells -> page mm
            pts = [np.array(to_page(*(c + (x - 0.5) * side * r + (y - 0.5) * side * u))) for x, y in ((0, 0), (1, 0), (0, 1))]
            ex, ey, o = pts[1] - pts[0], pts[2] - pts[0], pts[0]
            T = Affine2D(np.array([[ex[0], ey[0], o[0]], [ex[1], ey[1], o[1]], [0, 0, 1]]))
            img = Image.open(files[name]).convert("RGB")
            im = ax.imshow(np.asarray(img), extent=(0, 1, 0, 1), transform=T + ax.transData, interpolation="bilinear")
            clip = Polygon([to_page(*q) for q in poly], closed=True, transform=ax.transData)
            im.set_clip_path(clip)
        ax.add_patch(outline)
    draw_words(ax, to_page, style)
    if printing:
        crease_ticks(ax)
        ax.add_patch(Rectangle((ls.X0, ls.Y0), ls.SIDE, ls.SIDE, fill=False, ec="black", lw=0.3))
        ax.text(ls.X0, ls.Y0 + ls.SIDE + 12, "Fortune teller: four sights, four noble truths, the eightfold path",
                fontsize=9, weight="bold")
        ax.text(ls.X0, ls.Y0 - 12, "Print at 100% (actual size) on A4, one side only. Cut along the black line; "
                "the ticks outside it show where the creases go. The square is 190 mm.", fontsize=6.5, color="#333")
        fig.savefig(out_pdf, dpi=400)
        if out_png:
            fig.savefig(out_png, dpi=110)
        return
    for (x1, y1, x2, y2) in ls.creases():                                        # creases, faint
        ax.plot([ls.X0 + x1 * ls.SIDE, ls.X0 + x2 * ls.SIDE], [ls.Y0 + y1 * ls.SIDE, ls.Y0 + y2 * ls.SIDE],
                color=ls.CREASE, lw=0.4, alpha=0.35)
    ax.add_patch(Rectangle((ls.X0, ls.Y0), ls.SIDE, ls.SIDE, fill=False, ec="black", lw=0.8))
    ax.text(ls.X0, ls.Y0 + ls.SIDE + 10, "Fortune teller: four sights, four noble truths, the eightfold path",
            fontsize=11, weight="bold")
    ax.text(ls.X0, ls.Y0 - 8, "Turn the sheet clockwise a quarter turn at a time to read each set in order. "
            "Triangles: the eightfold path in Khmer.", fontsize=7, color="#333")
    fig.savefig(out_pdf, dpi=300)
    if out_png:
        fig.savefig(out_png, dpi=110)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--print"]
    main(*args, printing="--print" in sys.argv)
