"""A label sheet for finding the fold map of the origami fortune teller (8x8 grid, both sides).

Every crease of the fortune teller lies on this grid: the midlines and the quarter lines are grid lines, and the two
diagonals and the four lines from edge midpoint to edge midpoint run along cell diagonals. So every visible face is
made of whole cells or of the triangles the cell diagonals cut them into.

Each cell gets an ID (row A-H from the top, column 1-8 from the left). Its two diagonals split it into four
triangles, tinted by side (top red, right yellow, bottom blue, left green), each carrying the cell ID upright on the
sheet. Fold the sheet, photograph it, and the IDs, tints and text direction on each face give where its paper came
from and how it turned. The creases are drawn as thin purple lines to fold along.

Page 1 is the front, the side facing up when you start. Page 2 is the back, mirrored, for printing double-sided
(flip on long edge). Unlike the cube, the fortune teller shows both sides of the paper (the flaps you pick from and
the triangles under them), so print both. Back labels start with a ' (e.g. 'C4) and are in gray tints.

Printers don't line the two sides up exactly when printing double-sided (Rath's was a few mm off). Measure it once
with the alignment test (--align): print it double-sided the same way, hold it up to a light with the back facing
you, and at each of the four crosses read where the front's lines fall on the back's rulers (x: right is +, y: up is
+, in mm). If the four agree, pass that reading as BACK_DX BACK_DY and the back is moved to meet the front.

usage: python label_sheet.py OUT.pdf [BACK_DX BACK_DY]
       python label_sheet.py --align OUT.pdf
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon, Rectangle

MM = 1 / 25.4
PAGE = (210, 297)
SIDE = 190                    # the square, in mm
N = 8
X0, Y0 = (PAGE[0] - SIDE) / 2, 34     # bottom-left of the square on the page, in mm (y up)
CELL = SIDE / N
ROWS = "ABCDEFGH"
FRONT = {"top": "#f6c3bd", "right": "#f7e7a6", "bottom": "#bcd3f2", "left": "#c4e6c0"}
BACK = {"top": "#e4e4e4", "right": "#cfcfcf", "bottom": "#b9b9b9", "left": "#f2f2f2"}
CREASE = "#8a3fb8"


def creases():
    """The fortune teller's creases as segments in sheet units (0..1, x right, y up). Symmetric, so the same on the
    mirrored back."""
    q = [(0, 0, 1, 1), (0, 1, 1, 0),                                    # diagonals
         (0.5, 0, 0.5, 1), (0, 0.5, 1, 0.5),                            # midlines
         (0.5, 0, 1, 0.5), (1, 0.5, 0.5, 1), (0.5, 1, 0, 0.5), (0, 0.5, 0.5, 0),   # first blintz: corners to center
         (0.25, 0, 0.25, 1), (0.75, 0, 0.75, 1), (0, 0.25, 1, 0.25), (0, 0.75, 1, 0.75)]   # second blintz
    return q


def new_page(shift=(0, 0)):
    """A page in mm (y up). shift moves everything drawn on it right and up by that many mm."""
    fig = plt.figure(figsize=(PAGE[0] * MM, PAGE[1] * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-shift[0], PAGE[0] - shift[0]); ax.set_ylim(-shift[1], PAGE[1] - shift[1])
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


# The alignment test's crosses: the square's corners, 8 mm in, as (x, y) on the front page.
CROSSES = [(X0 + 8, Y0 + 8), (X0 + SIDE - 8, Y0 + 8), (X0 + 8, Y0 + SIDE - 8), (X0 + SIDE - 8, Y0 + SIDE - 8)]


def align_test(pdf, reach=6):
    fig, ax = new_page()                      # front: thin crosses
    for x, y in CROSSES:
        ax.plot([x - 20, x + 20], [y, y], color="black", lw=0.25)     # long enough to cross the back's rulers
        ax.plot([x, x], [y - 20, y + 20], color="black", lw=0.25)
    ax.text(X0, Y0 + SIDE + 10, "Duplex alignment test (front)", fontsize=12, weight="bold")
    ax.text(X0, Y0 + SIDE + 4, "Print double-sided, flip on long edge, at 100%, exactly as you print the label sheet.",
            fontsize=7)
    pdf.savefig(fig); plt.close(fig)
    fig, ax = new_page()                      # back: rulers where the crosses should land (mirrored left-right)
    for x, y in CROSSES:
        x = PAGE[0] - x
        for i in range(-reach * 2, reach * 2 + 1):        # half-mm ticks
            v = i / 2; L = 3 if i % 10 == 0 else 2 if i % 2 == 0 else 1
            ax.plot([x + v, x + v], [y - 14, y - 14 + L], color="#c0392b", lw=0.25)   # x ruler, below the cross
            ax.plot([x - 14, x - 14 + L], [y + v, y + v], color="#2060b0", lw=0.25)   # y ruler, left of the cross
            if i % 2 == 0 and v % 2 == 0:
                ax.text(x + v, y - 15, f"{v:+.0f}" if v else "0", fontsize=4.5, ha="center", va="top", color="#c0392b")
                ax.text(x - 15, y + v, f"{v:+.0f}" if v else "0", fontsize=4.5, ha="right", va="center", color="#2060b0")
        ax.plot([x - reach, x + reach], [y - 14, y - 14], color="#c0392b", lw=0.25)
        ax.plot([x - 14, x - 14], [y - reach, y + reach], color="#2060b0", lw=0.25)
    ax.text(PAGE[0] / 2, Y0 + SIDE + 10, "Back: hold to a light, this side facing you. Each front cross's vertical line crosses a red "
            "ruler at x, its horizontal line a blue ruler at y (mm).", ha="center", fontsize=6.5)
    ax.text(PAGE[0] / 2, Y0 + SIDE + 5, "If all four agree: python label_sheet.py OUT.pdf x y", ha="center", fontsize=6.5)
    pdf.savefig(fig); plt.close(fig)


def page(pdf, back, extra=None, title="Fortune teller: fold-map label sheet", shift=(0, 0)):
    """extra(ax, to_page), if given, draws on top of the front: to_page(x, y) maps sheet cells (x right, y down,
    0..8) to page mm. shift moves the page's drawing (for the back: the measured duplex offset)."""
    fig, ax = new_page(shift)
    tint = BACK if back else FRONT
    for r in range(N):
        for c in range(N):
            # On the back, the sheet is flipped left-right, so column c sits where column N-1-c is on the front.
            cc = N - 1 - c if back else c
            x, y = X0 + cc * CELL, Y0 + SIDE - (r + 1) * CELL
            cx, cy = x + CELL / 2, y + CELL / 2
            corners = {"tl": (x, y + CELL), "tr": (x + CELL, y + CELL), "br": (x + CELL, y), "bl": (x, y)}
            tris = {"top": ("tl", "tr"), "right": ("tr", "br"), "bottom": ("br", "bl"), "left": ("bl", "tl")}
            name = ("'" if back else "") + f"{ROWS[r]}{c + 1}"
            for side, (a, b) in tris.items():
                # On the back, left and right swap too, so a face's tint still names its side of the front cell.
                s = {"left": "right", "right": "left"}.get(side, side) if back else side
                ax.add_patch(Polygon([corners[a], corners[b], (cx, cy)], closed=True, fc=tint[s], ec="none"))
                px, py = (cx + (corners[a][0] + corners[b][0])) / 3, (cy + (corners[a][1] + corners[b][1])) / 3
                ax.text(px, py, name, ha="center", va="center", fontsize=6.5, color="#333", family="DejaVu Sans")
            ax.text(cx, cy, name, ha="center", va="center", fontsize=11, weight="bold", color="black",
                    family="DejaVu Sans", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            for (a, b) in (("tl", "br"), ("tr", "bl")):     # the cell diagonals, faint
                ax.plot(*zip(corners[a], corners[b]), color="#999", lw=0.3, ls=(0, (2, 2)))
    for i in range(1, N):                                    # the grid, faint
        ax.plot([X0 + i * CELL] * 2, [Y0, Y0 + SIDE], color="#888", lw=0.4)
        ax.plot([X0, X0 + SIDE], [Y0 + i * CELL] * 2, color="#888", lw=0.4)
    for (x1, y1, x2, y2) in creases():                       # the creases to fold along
        ax.plot([X0 + x1 * SIDE, X0 + x2 * SIDE], [Y0 + y1 * SIDE, Y0 + y2 * SIDE], color=CREASE, lw=0.9, alpha=0.8)
    if extra and not back:
        extra(ax, lambda x, y: (X0 + x * CELL, Y0 + SIDE - y * CELL))
    ax.add_patch(Rectangle((X0, Y0), SIDE, SIDE, fill=False, ec="black", lw=0.8))
    if back:
        ax.text(PAGE[0] / 2, 20, "Back of the sheet (mirrored). Labels with ' are the back of the paper.",
                ha="center", fontsize=8, color="#555")
    else:
        ax.text(X0, Y0 + SIDE + 14, title, fontsize=12, weight="bold")
        ax.text(X0, Y0 + SIDE + 8, "Cut along the black square. Start with this side up. Rows A-H top to bottom, "
                "columns 1-8 left to right. Purple lines are the creases.", fontsize=6.5, color="#333")
        steps = ("Fold: 1. Crease both diagonals and both midlines.  2. Fold the four corners to the center.  "
                 "3. Flip over.  4. Fold the four new corners to the center.",
                 "5. Fold in half both ways, then push the four corner pockets up from below and work your fingers in.")
        ax.text(X0, 26, steps[0], fontsize=6.5, color="#333")
        ax.text(X0, 21.5, steps[1], fontsize=6.5, color="#333")
        ax.text(X0, 15, "Tints: top red, right yellow, bottom blue, left green. Small labels are upright on the flat "
                "sheet, so their direction on a folded face shows how it turned.", fontsize=6.5, color="#333")
        ax.text(X0, 10.5, "Print at 100% (actual size), double-sided, flip on long edge. The square is 190 mm; each "
                "cell is 23.75 mm.", fontsize=6.5, color="#333")
    pdf.savefig(fig); plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "--align":
        with PdfPages(sys.argv[2]) as pdf:
            align_test(pdf)
    else:
        shift = tuple(float(v) for v in sys.argv[2:4]) or (0, 0)
        with PdfPages(sys.argv[1]) as pdf:
            page(pdf, back=False)
            page(pdf, back=True, shift=shift)
