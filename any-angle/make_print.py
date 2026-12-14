"""The whole pipeline from the command line.

1. Print a calibration sheet for a model, fold it, photograph it from where it will be seen:

    python make_print.py calibrate sonobe

2. Give the photo and the picture to show from there (repeat --view for more viewpoints of the same
   folded model, a picture each):

    python make_print.py picture sonobe --view side_a.jpg person_a.jpg --view side_b.jpg person_b.jpg

   This writes the picture print (picture.pdf), and per view an assembly guide (each face labeled
   with its sheet's number) and a render of what the folded print should look like from there.

3. Print picture.pdf double-sided, fold every sheet the way its calibration sheet was folded, and put
   each where the same-numbered calibration sheet was (the guide; the number is on each sheet's back).

Models: a name from MODELS, or a .fold crease pattern (--sheets, --sheet-mm, --printed-side then
describe it). Outputs go to out/<model>/ unless --out says otherwise.
"""
import argparse
import os
import sys
import time

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout as L  # noqa: E402
import picture as pic  # noqa: E402
import recover as rc  # noqa: E402

# printed_side: which side of the crease pattern the layout's front is (layout.fold_faces).
MODELS = {
    "sonobe": dict(fold="models/sonobe_unit.fold", sheets=30, sheet_mm=75.0, printed_side=1),
    "crane": dict(fold="../fold-map/004_traditional_Crane_cp.fold", sheets=1, sheet_mm=200.0, printed_side=2),
    "kaleidocycle": dict(fold="models/kaleidocycle.fold", sheets=2, sheet_mm=200.0, printed_side=1),
    "fortune-teller": dict(fold="models/fortune_teller_cp.fold", sheets=1, sheet_mm=200.0, printed_side=2),
}


def model_layout(args):
    """The model's layout: markers in every face, on both sides of every sheet. Deterministic, so the
    one built here for `picture` is the one printed by `calibrate`."""
    if args.model in MODELS:
        m = dict(MODELS[args.model])
        m["fold"] = os.path.join(HERE, m["fold"])
    else:
        m = dict(fold=args.model, sheets=args.sheets, sheet_mm=args.sheet_mm, printed_side=args.printed_side)
    faces = L.fold_faces(m["fold"], m["sheet_mm"], printed_side=m["printed_side"])
    tabs = L.fold_tabs(m["fold"], m["sheet_mm"], printed_side=m["printed_side"])
    return L.face_layout([faces] * m["sheets"], sheet_mm=m["sheet_mm"], tabs=tabs), m


def load_image(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB")).astype(np.float32) / 255


def save_image(img, path, max_side=None):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    if max_side and max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    im.save(path)


def calibrate(args):
    lay, _ = model_layout(args)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "calibration.pdf")
    pages = L.save_pdf(lay, path)
    print(f"{lay.summary()}\nwrote {path} ({len(pages)} pages): print at 100%, double-sided, flipping on the long edge")


def picture(args):
    lay, _ = model_layout(args)
    os.makedirs(args.out, exist_ok=True)
    sheet_print = L.sheet_print(lay, 10)
    views, projections, results = [], [], []
    for k, (photo_path, picture_path) in enumerate(args.view):
        name = chr(ord("A") + k)
        photo = load_image(photo_path)
        t = time.time()
        res = rc.recover(photo, lay, sheet_print)
        if not res["faces"]:
            sys.exit(f"view {name}: no faces found in {photo_path}")
        units = sorted({lay.sheet_of(f) + 1 for f in res["faces"]})
        print(f"view {name} ({os.path.basename(photo_path)}): {len(res['faces'])} faces on {len(units)} sheets "
              f"{units}, {time.time() - t:.0f} s")
        image = load_image(picture_path)
        proj = pic.project_picture(image, res, lay, dpi=args.dpi, bleed_mm=args.bleed, frame=pic.picture_frame(image, res, fit=args.fit, margin=args.zoom - 1))
        views.append((name, photo, res)), projections.append(proj), results.append(res)
    sheet, owner = pic.merge_prints(projections, results)
    pic.number_sheets(sheet, owner >= 0, lay)
    pic.fold_lines(sheet, owner >= 0, lay)
    path = os.path.join(args.out, "picture.pdf")
    pages = pic.save_print(sheet, path, lay, dpi=args.dpi)
    print(f"wrote {path} ({len(pages)} pages, print at 100%, double-sided, flipping on the long edge); "
          "put each sheet where the same-numbered calibration sheet was (guide_*.png). Sheets carrying a picture: "
          f"{sorted({lay.sheet_of(f) + 1 for p in projections for f in np.unique(p[2][p[2] >= 0])})}")
    for name, photo, res in views:
        save_image(pic.assembly_guide(photo, res, lay), os.path.join(args.out, f"guide_{name}.png"), 2400)
        render = pic.predicted_view(photo, sheet, pic.fill_seams(photo, res), lay)
        save_image(render, os.path.join(args.out, f"render_{name}.png"), 2400)
        rows, cols = np.nonzero(res["label"] >= 0)                 # the model, with a margin
        pad = int(0.15 * max(np.ptp(rows), np.ptp(cols)))
        box = (slice(max(rows.min() - pad, 0), rows.max() + pad), slice(max(cols.min() - pad, 0), cols.max() + pad))
        save_image(np.concatenate([photo[box], render[box]], 1), os.path.join(args.out, f"compare_{name}.png"), 2400)
    print(f"wrote guide_*.png, render_*.png, compare_*.png to {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn, help_ in (("calibrate", calibrate, "write the calibration sheet PDF"),
                            ("picture", picture, "photos + pictures -> the picture print, guides and renders")):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        s.add_argument("model", help=f"one of {', '.join(MODELS)}, or a .fold crease pattern")
        s.add_argument("--sheets", type=int, default=1, help="for a .fold: how many sheets (modular models)")
        s.add_argument("--sheet-mm", type=float, default=L.SHEET_MM, help="for a .fold: the sheet's side")
        s.add_argument("--printed-side", type=int, default=2, choices=(1, 2), help="for a .fold: see layout.fold_faces")
        s.add_argument("--out", help="output folder (default out/<model>)")
        if name == "picture":
            s.add_argument("--view", nargs=2, action="append", required=True, metavar=("PHOTO", "PICTURE"),
                           help="a photo of the folded calibration model and the picture to show from there")
            s.add_argument("--fit", default="cover", choices=("cover", "contain"),
                           help="cover: fill the model, cropping the picture; contain: show all of it")
            s.add_argument("--zoom", type=float, default=1.0,
                           help="the picture's size relative to the model (above 1: bigger, so it reaches thin tips)")
            s.add_argument("--bleed", type=float, default=3.0,
                           help="mm of color past what the photo shows, within each face only (0: none)")
            s.add_argument("--dpi", type=int, default=300)
    args = p.parse_args(argv)
    args.out = args.out or os.path.join(HERE, "out", os.path.splitext(os.path.basename(args.model))[0])
    args.fn(args)


if __name__ == "__main__":
    main()
