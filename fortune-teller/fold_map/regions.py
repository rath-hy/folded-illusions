"""The fortune teller's picture regions, read off Rath's drawing on the label sheet, and a test sheet with a candle
in each region, pointing the way that region's "up" goes.

Sheet coordinates are in cells: x right, y down, 0..8 (so (0, 0) is the top-left corner of A1 and (4, 4) is the
center of the sheet). All regions are on the front of the paper.

- Outside squares: the four 2 x 2 corner squares. Up points toward the center of the sheet.
- Inside squares: the diamond from edge midpoint to edge midpoint, split by the diagonals into four squares with
  sides two cell diagonals long. Up points away from the center.
- Triangles: the eight right triangles between the corner squares and the diamond, two cells in area. Up points
  along the edge of the sheet, toward the nearer midline.

usage: python regions.py OUT.pdf
"""
import sys
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon, Ellipse
from matplotlib.transforms import Affine2D

import label_sheet

R2 = 2 ** -0.5
REGIONS = {   # name: (kind, polygon in sheet cells, up as a unit vector in sheet cells)
    "outside top-left":     ("outside", [(0, 0), (2, 0), (2, 2), (0, 2)], (R2, R2)),
    "outside top-right":    ("outside", [(6, 0), (8, 0), (8, 2), (6, 2)], (-R2, R2)),
    "outside bottom-left":  ("outside", [(0, 6), (2, 6), (2, 8), (0, 8)], (R2, -R2)),
    "outside bottom-right": ("outside", [(6, 6), (8, 6), (8, 8), (6, 8)], (-R2, -R2)),
    "inside top":           ("inside", [(4, 4), (2, 2), (4, 0), (6, 2)], (0, -1)),
    "inside right":         ("inside", [(4, 4), (6, 2), (8, 4), (6, 6)], (1, 0)),
    "inside bottom":        ("inside", [(4, 4), (6, 6), (4, 8), (2, 6)], (0, 1)),
    "inside left":          ("inside", [(4, 4), (2, 6), (0, 4), (2, 2)], (-1, 0)),
    "triangle top-left":    ("triangle", [(2, 0), (4, 0), (2, 2)], (1, 0)),
    "triangle top-right":   ("triangle", [(4, 0), (6, 0), (6, 2)], (-1, 0)),
    "triangle right-top":   ("triangle", [(6, 2), (8, 2), (8, 4)], (0, 1)),
    "triangle right-bottom": ("triangle", [(8, 4), (8, 6), (6, 6)], (0, -1)),
    "triangle bottom-right": ("triangle", [(4, 8), (6, 8), (6, 6)], (-1, 0)),
    "triangle bottom-left": ("triangle", [(2, 6), (2, 8), (4, 8)], (1, 0)),
    "triangle left-bottom": ("triangle", [(0, 4), (2, 6), (0, 6)], (0, -1)),
    "triangle left-top":    ("triangle", [(0, 2), (2, 2), (0, 4)], (0, 1)),
}
LINE = "#00727a"      # region outlines: dark teal, apart from the pastel tints and the purple creases


def area(poly):
    p = np.array(poly, float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


# The candle in its own frame: up is +y, it spans y -0.5..0.5 and x -0.17..0.17.
CANDLE_BOX = np.array([(-0.17, -0.5), (0.17, -0.5), (0.17, 0.5), (-0.17, 0.5)])


def candle_patches():
    s = np.linspace(0, 1, 40)                                   # a teardrop from y = 0.2 to 0.5
    half = [(0.1 * np.sin(np.pi * v) ** 0.7 * (1 - v) ** 0.35, 0.2 + 0.3 * v) for v in s]
    flame = half + [(-x, y) for x, y in reversed(half)]
    inner = [(0.55 * x, 0.2 + 0.55 * (y - 0.2)) for x, y in flame]
    return [
        Ellipse((0, -0.46), 0.34, 0.08, fc="#8c6a3f", ec="#3b2a17", lw=0.4),                      # holder
        Polygon([(-0.11, -0.46), (0.11, -0.46), (0.11, 0.16), (-0.11, 0.16)], fc="#fbf4e2", ec="#3b2a17", lw=0.5),
        Polygon([(-0.11, 0.16), (-0.11, 0.05), (-0.08, 0.02), (-0.06, 0.1), (-0.03, 0.16)], fc="#efe3c4", ec="none"),
        Polygon([(-0.004, 0.16), (0.004, 0.16), (0.004, 0.22), (-0.004, 0.22)], fc="#222", ec="none"),  # wick
        Polygon(flame, fc="#f28c28", ec="#c4501a", lw=0.4),
        Polygon(inner, fc="#ffe066", ec="none"),
    ]


def inside(points, poly):
    """Whether every point is inside the convex polygon (sheet cells)."""
    p = np.array(poly, float)
    turn = np.sign(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))   # the polygon's winding
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        cross = (b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (points[:, 0] - a[0])
        if np.any(cross * turn < -1e-12):
            return False
    return True


def fit(poly, up, margin=0.9):
    """The biggest candle (height in cells) that fits in the region pointing up, and where its center goes."""
    up = np.array(up, float); right = np.array([-up[1], up[0]])     # the candle's right side, in sheet cells (y down)
    p = np.array(poly, float)
    best = (0, p.mean(0))
    xs, ys = np.linspace(p[:, 0].min(), p[:, 0].max(), 41), np.linspace(p[:, 1].min(), p[:, 1].max(), 41)
    for cx in xs:
        for cy in ys:
            c = np.array([cx, cy])
            lo, hi = 0.0, 8.0
            for _ in range(30):
                h = (lo + hi) / 2
                pts = c + h * (CANDLE_BOX[:, :1] * right + CANDLE_BOX[:, 1:] * up)
                lo, hi = (h, hi) if inside(pts, poly) else (lo, h)
            if lo > best[0]:
                best = (lo, c)
    return best[0] * margin, best[1]


def draw_candles(ax, to_page):
    for name, (kind, poly, up) in REGIONS.items():
        h, c = fit(poly, up)
        upv, rightv = np.array(up, float), np.array([-up[1], up[0]], float)
        # candle frame -> sheet cells -> page mm (to_page flips y)
        o = np.array(to_page(*c)); ex = np.array(to_page(*(c + h * rightv))) - o; ey = np.array(to_page(*(c + h * upv))) - o
        tr = Affine2D(np.array([[ex[0], ey[0], o[0]], [ex[1], ey[1], o[1]], [0, 0, 1]])) + ax.transData
        for patch in candle_patches():
            patch.set_transform(tr); ax.add_patch(patch)
        ax.add_patch(Polygon([to_page(*q) for q in poly], closed=True, fill=False, ec=LINE, lw=1.4, joinstyle="round"))


if __name__ == "__main__":
    assert abs(sum(area(p) for _, p, _ in REGIONS.values()) - 64) < 1e-9          # the regions tile the sheet
    with PdfPages(sys.argv[1]) as pdf:
        label_sheet.page(pdf, back=False, extra=draw_candles, title="Fortune teller: picture regions (candle test)")
        label_sheet.page(pdf, back=True)
