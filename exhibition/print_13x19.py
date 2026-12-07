"""Lay one finished square sheet out for a 13 x 19 in print: a 12 in square, centered across the page so it stays
clear of the printer's unprintable margin (usually 3-6 mm), with its cut line, short ticks outside the cut line
where creases meet the edge, and a 100 mm ruler to check the print came out at 100%.

Used as a module: page(square_rgb, ticks, title, note, out_pdf). ticks are positions along each edge as fractions
of the side (0 to 1), the same on all four edges. The square image runs from the sheet's top-left, row 0 at the top.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

MM = 1 / 25.4
PAGE = (13 * 25.4, 19 * 25.4)          # 330.2 x 482.6 mm, portrait
SIDE = 12 * 25.4                       # 304.8 mm
X0 = (PAGE[0] - SIDE) / 2              # 12.7 mm from each long edge
Y0 = (PAGE[1] - SIDE) / 2 + 10         # bottom of the square, mm from the page bottom (a little above center)


def page(square, ticks, title, note, out_pdf, dpi=450):
    fig = plt.figure(figsize=(PAGE[0] * MM, PAGE[1] * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE[0]); ax.set_ylim(0, PAGE[1]); ax.set_aspect("equal"); ax.axis("off")
    ax.imshow(square, extent=(X0, X0 + SIDE, Y0, Y0 + SIDE), interpolation="none")
    ax.add_patch(Rectangle((X0, Y0), SIDE, SIDE, fill=False, ec="black", lw=0.3))
    for t in ticks:                        # 1.5 to 6.5 mm outside the cut line
        v = t * SIDE
        for (x, y, dx, dy) in ((X0 + v, Y0, 0, -1), (X0 + v, Y0 + SIDE, 0, 1),
                               (X0, Y0 + v, -1, 0), (X0 + SIDE, Y0 + v, 1, 0)):
            ax.plot([x + dx * 1.5, x + dx * 6.5], [y + dy * 1.5, y + dy * 6.5], color="black", lw=0.4)
    ax.text(X0, Y0 + SIDE + 22, title, fontsize=14, weight="bold")
    ax.text(X0, Y0 + SIDE + 14, note, fontsize=8, color="#333")
    ax.text(X0, Y0 + SIDE + 8, "Print at 100% (actual size) on 13 x 19 in, one side. Cut along the black line; "
            "the square is 12 in (304.8 mm).", fontsize=8, color="#333")
    ry = Y0 - 30                           # the ruler: 100 mm, ticked every mm, labeled every 10
    ax.plot([X0, X0 + 100], [ry, ry], color="black", lw=0.5)
    for mm in range(101):
        h = 4 if mm % 10 == 0 else 2.5 if mm % 5 == 0 else 1.5
        ax.plot([X0 + mm, X0 + mm], [ry, ry + h], color="black", lw=0.3)
        if mm % 10 == 0:
            ax.text(X0 + mm, ry - 4, str(mm), ha="center", fontsize=6)
    ax.text(X0 + 106, ry, "100 mm: if this ruler doesn't measure 100 mm, the print was scaled.", fontsize=7,
            va="center", color="#333")
    fig.savefig(out_pdf, dpi=dpi)
    plt.close(fig)
