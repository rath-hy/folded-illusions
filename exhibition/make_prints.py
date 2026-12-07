"""The three finished pieces as 13 x 19 in print files. Run from this folder.

usage: python make_prints.py obama|fortune|crane [SOURCE...]
    obama               the oil faces from ../cubism/obama_faces/oil, through ../cubism/fold_map/obama_print.py
    fortune SIGHTS TRUTHS [CODE_DIR]   the picture folders that ../fortune-teller/fold_map/preview.py takes
                        (CODE_DIR: that fold_map folder, if it's checked out somewhere else)
    crane CRANE.png     the finished crane sheet (square)
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import print_13x19 as p

HERE = Path(__file__).resolve().parent
PX = 5400                                  # the square's pixels: 450 dpi at 12 in


def obama():
    sys.path.insert(0, str(HERE.parent / "cubism" / "fold_map"))
    import obama_print as op
    faces = HERE.parent / "cubism" / "obama_faces" / "oil"
    tex = [np.asarray(Image.open(faces / f"face_{i + 1:02d}.jpg").convert("RGB"), np.float32) / 255 for i in range(25)]
    op.check_map()
    sheet, _ = op.sheet_image(tex, PX // 8)
    p.page((np.clip(sheet, 0, 1) * 255).astype(np.uint8), [j / 8 for j in range(9)], "Cubist Obama",
           "Cube tessellation (Siggy / Tristan Miller). Fold with this side as the front. The ticks show the 8 x 8 grid.",
           "obama_13x19.pdf")


def fortune(sights, truths, code=HERE.parent / "fortune-teller" / "fold_map"):
    sys.path.insert(0, str(code))
    import matplotlib.pyplot as plt
    import label_sheet as ls
    import preview
    # Draw the sheet alone: a figure exactly the square, at the size that gives PX pixels.
    ls.PAGE, ls.X0, ls.Y0 = (ls.SIDE, ls.SIDE), 0, 0
    figs = []
    orig = plt.figure
    plt.figure = lambda *a, **k: figs.append(orig(*a, **k)) or figs[-1]
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:              # preview.main also writes its own A4 PDF; ignore it
        preview.main(sights, truths, str(Path(tmp) / "a4.pdf"), None, "fill", printing=True)
    plt.figure = orig
    fig = figs[-1]
    fig.set_dpi(PX / (ls.SIDE / 25.4)); fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    ends = sorted({round(v, 6) for (x1, y1, x2, y2) in ls.creases() for (x, y) in ((x1, y1), (x2, y2))
                   for v in (x, y) if x in (0, 1) or y in (0, 1)})
    p.page(img, ends, "Fortune teller: four sights, four noble truths, the eightfold path",
           "Fold with this side as the front. The ticks show where the creases meet the edge.", "fortune_teller_13x19.pdf")


def crane(path):
    img = np.asarray(Image.open(path).convert("RGB"))
    p.page(img, [0, 0.5, 1], "Crane: Tokyo, a red sun and a koi",
           "A traditional crane, folded with this side out. The ticks mark the middle of each edge.", "crane_13x19.pdf")


if __name__ == "__main__":
    {"obama": obama, "fortune": fortune, "crane": crane}[sys.argv[1]](*sys.argv[2:])
