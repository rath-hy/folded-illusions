"""The print for the cubist Obama: the 25 finished face textures placed on the flat 8 x 8 sheet so that folding the
cube tessellation puts each one on its face.

The fold map comes from the label sheet (label_sheet.py), folded and photographed straight along each cube axis
(Dec 7). Every visible face is front-side paper:
- x faces (left): one whole grid cell each, upright as on the sheet: the sheet's right runs along +y, its up along +z.
- y faces (right): one whole cell each; the sheet's right runs along -z, its up along -x.
- z faces (tops): the top-left half of one cell (its top and left triangles) joined along the diagonal to the
  bottom-right half of the cell diagonally below and right of it; the paper between is pleated away. A1 and H8, at
  the sheet's corners, are whole cells. The sheet's right runs along +y, its up along -x.
Going one column right moves every kind of face three rows down (wrapping), which all 25 readings follow.

Paper the folded model hides gets the colors of the nearest visible face, its mapping carried on past the face's
edge, so a fold that lands a little off shows more of the same picture instead of white. That includes the pleat
between the two halves of a top face, which carries on each half's part of the picture.

usage: python obama_print.py FACES_DIR OUT.pdf [OUT_preview.png] [CHECK.png]
    FACES_DIR holds face_01.jpg .. face_25.jpg, numbered in the order faces() lists them (../obama_faces/oil).
    CHECK.png, if given, renders the model head-on from the printed sheet, as a check of the placement.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates

import label_sheet as ls

# The model's faces, as in ../cubism.ipynb (step 18 of the diagrams).
CUBES = [(a, b, -(a + b)) for a in range(3) for b in range(3)]
DROP = {(0, (3, 2, -4)), (1, (2, 3, -4)), (0, (3, 1, -3)), (1, (1, 3, -3))}   # (axis, corner)
WALLS = [(1, (2, 0, -1)), (0, (0, 2, -1))]                  # (axis, corner)
E = np.eye(3)


def faces():
    """Every visible face: (axis it faces, corner, edge 1, edge 2). Textures run s along edge 1, q along edge 2."""
    def face(k, corner):
        i, j = [m for m in range(3) if m != k]
        return (k, np.array(corner, float), E[i], E[j])
    out = [face(k, np.add(p, E[k])) for p in CUBES for k in range(3)]
    out = [f for f in out if (f[0], tuple(f[1].astype(int))) not in DROP]
    return out + [face(k, c) for k, c in WALLS]


# Where the sheet's right and up point on each kind of face, in model coordinates.
SHEET_AXES = {0: (E[1], E[2]), 1: (-E[2], -E[0]), 2: (E[1], -E[0])}

# Face number (as faces() lists them, from 0) -> cell(s) of the sheet, read from the label sheet photos.
# "B1" is a whole cell; "C1+D2" is the top-left half of C1 joined to the bottom-right half of D2.
FOLD_MAP = {
    0: "B1", 1: "A2", 2: "A1",              # cube (0, 0, 0): x, y, z
    3: "C4", 4: "B5", 5: "A3+B4",           # cube (0, 1, -1)
    6: "D7", 7: "C8", 8: "B6+C7",           # cube (0, 2, -2)
    9: "E2", 10: "D3", 11: "C1+D2",         # cube (1, 0, -1)
    12: "F5", 13: "E6", 14: "D4+E5",        # cube (1, 1, -2)
    15: "G8", 16: "E7+F8",                  # cube (1, 2, -3): its y face is dropped
    17: "H3", 18: "G4", 19: "F2+G3",        # cube (2, 0, -2)
    20: "H7", 21: "G5+H6",                  # cube (2, 1, -3): its x face is dropped
    22: "H8",                               # cube (2, 2, -4): only its top
    23: "F1", 24: "A6",                     # the two walls (y, x)
}


def cell(name):
    """'C4' -> (row 2, column 3), counted from the sheet's top left."""
    return ls.ROWS.index(name[0]), int(name[1:]) - 1


def pieces(i, f):
    """The face's pieces of sheet: (top-left of its cell in sheet cells (x right, y down), which half: 'all', 'ul'
    or 'lr', and the face's mapping from the cell's local (x, y) to the face's (s, q))."""
    k, c, e1, e2 = f
    R, U = SHEET_AXES[k]
    corners = [c + a * e1 + b * e2 for a in (0, 1) for b in (0, 1)]
    ref = max(corners, key=lambda p: p @ U - p @ R)          # the corner at the cell's top left
    def to_sq(lx, ly):
        P = ref + lx[..., None] * R - ly[..., None] * U
        return (P - c) @ e1, (P - c) @ e2
    names = FOLD_MAP[i].split("+")
    if len(names) == 1:
        r, col = cell(names[0])
        return [((col, r), "all", to_sq)]
    (r, col), (r2, col2) = cell(names[0]), cell(names[1])
    assert (r2, col2) == (r + 1, col + 1), FOLD_MAP[i]
    # Both halves use the face's frame with the cell's top-left at the first cell's corner, so the second half's
    # local coordinates are its own plus one cell right and down.
    return [((col, r), "ul", to_sq), ((col, r), "lr", to_sq)]


def check_map():
    """Every face's pieces cover one unit square of face, and no two faces claim the same paper."""
    fs = faces()
    assert len(fs) == len(FOLD_MAP) == 25
    used = set()
    for i, f in enumerate(fs):
        for (col, r), half, _ in pieces(i, f):
            ts = {"all": ("top", "right", "bottom", "left"), "ul": ("top", "left"), "lr": ("bottom", "right")}[half]
            dc = 1 if half == "lr" else 0
            for t in ts:
                key = (r + dc, col + dc, t)
                assert key not in used, f"paper used twice: {key}"
                used.add(key)


def sheet_image(textures, px_per_cell):
    """The flat sheet, (8 * px, 8 * px, 3), row 0 at the sheet's top."""
    n = ls.N * px_per_cell
    y, x = np.mgrid[0:n, 0:n]
    X, Y = (x + 0.5) / px_per_cell, (y + 0.5) / px_per_cell            # sheet cells, y down
    owner = np.full((n, n), -1)
    plist = []                                                          # (face, origin, half, to_sq)
    for i, f in enumerate(faces()):
        for origin, half, to_sq in pieces(i, f):
            col, r = origin
            lx, ly = X - col, Y - r
            if half == "lr":                                            # the half from the next cell down-right
                inside = (lx >= 1) & (lx <= 2) & (ly >= 1) & (ly <= 2) & ((lx - 1) + (ly - 1) > 1)
            else:
                inside = (lx >= 0) & (lx <= 1) & (ly >= 0) & (ly <= 1)
                if half == "ul":
                    inside &= lx + ly <= 1
            owner[inside & (owner < 0)] = len(plist)
            plist.append((i, origin, half, to_sq))
    visible = owner >= 0
    # Hidden paper takes the nearest visible piece, with that piece's mapping carried on past its edge.
    _, (iy, ix) = distance_transform_edt(~visible, return_indices=True)
    nearest = owner[iy, ix]
    out = np.zeros((n, n, 3), np.float32)
    for p, (i, (col, r), half, to_sq) in enumerate(plist):
        m = nearest == p
        if not m.any():
            continue
        lx, ly = X[m] - col, Y[m] - r
        if half == "lr":
            lx, ly = lx - 1, ly - 1                                     # same face frame, one cell over
        s, q = to_sq(lx, ly)
        tex = textures[i]
        t = tex.shape[0]
        rows, cols = np.clip(q * t - 0.5, 0, t - 1), np.clip(s * t - 0.5, 0, t - 1)
        for ch in range(3):
            out[..., ch][m] = map_coordinates(tex[..., ch], [rows, cols], order=1)
    return out, visible


def sheet_textures(sheet, px_per_cell, t=256):
    """Read each face's texture back off the printed sheet: the check that the placement is right."""
    out = []
    for i, f in enumerate(faces()):
        ss, qq = np.meshgrid((np.arange(t) + 0.5) / t, (np.arange(t) + 0.5) / t)   # rows along q
        tex = np.zeros((t, t, 3), np.float32)
        for origin, half, to_sq in pieces(i, f):
            col, r = origin
            # invert to_sq: it is affine, so fit it from three points
            at = lambda x, y: np.array([v[0] for v in to_sq(np.array([x]), np.array([y]))])
            o = at(0.0, 0.0)
            a, b = at(1.0, 0.0) - o, at(0.0, 1.0) - o
            M = np.linalg.inv(np.array([a, b]).T)
            lx, ly = np.einsum("ij,j...->i...", M, np.array([ss - o[0], qq - o[1]]))
            inside = {"all": np.ones_like(lx, bool), "ul": lx + ly <= 1, "lr": lx + ly > 1}[half]
            if half == "lr":
                lx, ly = lx + 1, ly + 1
            X, Y = (col + lx) * px_per_cell - 0.5, (r + ly) * px_per_cell - 0.5
            for ch in range(3):
                tex[..., ch][inside] = map_coordinates(sheet[..., ch], [Y[inside], X[inside]], order=1)
        out.append(tex)
    return out


LIT = (0.8, 0.9, 1.0)                     # x, y, z faces lit from above and to the right, as in the notebook


def render(textures, size=512, margin=0.06, light=LIT):
    """The model head-on, as in ../cubism.ipynb, from one (n, n, 3) texture per face (rows along edge 2)."""
    fs = faces()
    d = np.ones(3) / np.sqrt(3)
    u = np.array([-1.0, -1.0, 2.0]) / np.sqrt(6)
    r = np.cross(u, d)
    pts = np.array([c + a * e1 + b * e2 for _, c, e1, e2 in fs for a in (0, 1) for b in (0, 1)])
    x0, x1, y0, y1 = (pts @ r).min(), (pts @ r).max(), (pts @ u).min(), (pts @ u).max()
    span = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    X, Y = np.meshgrid((x0 + x1) / 2 + ((np.arange(size) + 0.5) / size - 0.5) * span,
                       (y0 + y1) / 2 - ((np.arange(size) + 0.5) / size - 0.5) * span)
    out = np.ones((size, size, 3)); depth = np.full((size, size), -np.inf)
    for i, (k, c, e1, e2) in enumerate(fs):
        inv = np.linalg.inv(np.array([[e1 @ r, e2 @ r], [e1 @ u, e2 @ u]]))
        qx, qy = X - c @ r, Y - c @ u
        s, q = inv[0, 0] * qx + inv[0, 1] * qy, inv[1, 0] * qx + inv[1, 1] * qy
        z = (c + s[..., None] * e1 + q[..., None] * e2) @ d
        hit = (s >= 0) & (s <= 1) & (q >= 0) & (q <= 1) & (z > depth)
        n = textures[i].shape[0]
        si, qi = (s * n).astype(int).clip(0, n - 1), (q * n).astype(int).clip(0, n - 1)
        out[hit] = textures[i][qi[hit], si[hit]] * light[k]
        depth[hit] = z[hit]
    return out


def main(faces_dir, out_pdf, out_png=None, check_png=None, dpi=600):
    check_map()
    textures = [np.asarray(Image.open(Path(faces_dir) / f"face_{i + 1:02d}.jpg").convert("RGB"), np.float32) / 255
                for i in range(25)]
    px = int(round(ls.CELL / 25.4 * dpi))
    sheet, visible = sheet_image(textures, px)
    img = (np.clip(sheet, 0, 1) * 255).astype(np.uint8)
    fig = plt.figure(figsize=(ls.PAGE[0] * ls.MM, ls.PAGE[1] * ls.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, ls.PAGE[0]); ax.set_ylim(0, ls.PAGE[1]); ax.set_aspect("equal"); ax.axis("off")
    ax.imshow(img, extent=(ls.X0, ls.X0 + ls.SIDE, ls.Y0, ls.Y0 + ls.SIDE), interpolation="none")
    ax.add_patch(Rectangle((ls.X0, ls.Y0), ls.SIDE, ls.SIDE, fill=False, ec="black", lw=0.3))
    for j in range(ls.N + 1):                    # ticks outside the cut line where the grid creases meet each edge
        v = j * ls.CELL
        for (x0, y0, dx, dy) in ((ls.X0 + v, ls.Y0, 0, -1), (ls.X0 + v, ls.Y0 + ls.SIDE, 0, 1),
                                 (ls.X0, ls.Y0 + v, -1, 0), (ls.X0 + ls.SIDE, ls.Y0 + v, 1, 0)):
            ax.plot([x0 + dx * 1.5, x0 + dx * 6.5], [y0 + dy * 1.5, y0 + dy * 6.5], color="black", lw=0.4)
    ax.text(ls.X0, ls.Y0 + ls.SIDE + 12, "Cubist Obama: cube tessellation", fontsize=9, weight="bold")
    ax.text(ls.X0, ls.Y0 - 12, "Print at 100% (actual size) on A4, one side. Cut along the black line; the ticks show "
            "the 8 x 8 grid. Fold with this side as the front, as with the label sheet. The square is 190 mm.",
            fontsize=6.5, color="#333")
    fig.savefig(out_pdf, dpi=dpi)
    if out_png:
        fig.savefig(out_png, dpi=110)
    plt.close(fig)
    if check_png:
        back = sheet_textures(sheet, px)
        a = render(textures=back, size=700, light=LIT)
        b = render(textures=textures, size=700, light=LIT)
        Image.fromarray((np.hstack([b, a]) * 255).clip(0, 255).astype(np.uint8)).save(check_png)
        print("mean difference, re-read vs original faces:",
              float(np.mean([np.abs(x - np.asarray(Image.fromarray((y * 255).astype(np.uint8)).resize(x.shape[:2]),
                                                  np.float32) / 255).mean() for x, y in zip(back, textures)])))
    print(f"sheet {img.shape[0]} px, visible paper {visible.mean():.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
