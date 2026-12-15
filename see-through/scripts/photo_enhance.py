"""Turn a phone photo of the squeeze box on a lit screen into a straightened, cleaned-up picture.

What is done to the photo (nothing is drawn in):
  1. straighten: perspective-warp the four corners of the flattened box to a rectangle
  2. mask the hand and the weight (flat fill at the photo's own background grey)
  3. "from a distance" view: local average of the light (Gaussian blur in linear light), then a
     linear contrast stretch between the background level and the picture level
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import squeeze_box as sb

CELL = 12  # output px per printed cell
W, H = 2 * sb.BW * 2 * CELL, sb.BH * 2 * CELL


def lin(a):
    return (a.astype(np.float32) / 255.0) ** 2.2


def rectify(path, corners, occluders=()):
    """corners: TL, TR, BR, BL of the box in the photo AS IT SHOULD END UP (picture upright)."""
    im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    M = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    out = cv2.warpPerspective(im, M, (W, H), flags=cv2.INTER_AREA)
    mask = np.zeros(im.shape[:2], np.uint8)
    for poly in occluders:
        cv2.fillPoly(mask, [np.int32(poly)], 255)
    m = cv2.warpPerspective(mask, M, (W, H)) > 0
    m = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return out, m


def design(which):
    pic = sb.sailboat() if which == "A" else sb.whale_tail()
    return cv2.resize(pic.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)


def local_mean(L, mask, sigma_cells=1.3):
    """Gaussian local average that ignores masked pixels."""
    s = sigma_cells * CELL
    wgt = (~mask).astype(np.float32)
    num = cv2.GaussianBlur(L * wgt, (0, 0), s)
    den = cv2.GaussianBlur(wgt, (0, 0), s)
    return num / np.maximum(den, 1e-3), den


def analyse(rgb, mask, which):
    L = lin(rgb).mean(2)
    D = design(which)
    mean, den = local_mean(L, mask)
    ok = den > 0.6
    Db = cv2.GaussianBlur(D, (0, 0), 1.3 * CELL)
    r = float(np.corrcoef(mean[ok], Db[ok])[0, 1])
    inside, outside = ok & (Db > 0.9), ok & (Db < 0.1)
    return dict(mean=mean, ok=ok, r=r, bright=float(mean[inside].mean()), dark=float(mean[outside].mean()), L=L, D=D)


JOBS = {  # photo, refined corners (picture upright: TL, TR, BR, BL), which picture, hand / weight outlines in photo px
    "whale_tail": ("whale_tail_03.jpg", [(1252, 1512), (266, 1526), (293, 202), (1207, 150)], "B",
                   [[(520, 0), (905, 0), (900, 150), (870, 215), (800, 255), (700, 262), (620, 240), (560, 190), (530, 120)],
                    [(680, 1500), (690, 1450), (730, 1420), (790, 1415), (840, 1440), (870, 1490), (900, 1560), (1100, 1640), (1512, 1700), (1512, 2016), (880, 2016), (720, 1600)]]),
    "sailboat": ("sailboat_03.jpg", [(38, 1453), (27, 548), (1356, 560), (1355, 1399)], "A",
                 [[(1512, 740), (1400, 790), (1330, 830), (1300, 900), (1295, 1000), (1320, 1080), (1380, 1130), (1512, 1150)],
                  [(0, 930), (35, 950), (50, 1000), (35, 1060), (0, 1080)]]),
}


def process(src_dir, name):
    f, corners, which, occ = JOBS[name]
    rgb, m = rectify(Path(src_dir) / f, corners, occ)
    a = analyse(rgb, m, which)
    Db = cv2.GaussianBlur(a["D"], (0, 0), 1.3 * CELL)
    bg = np.median(rgb[(Db < 0.1) & ~m], 0)
    clean = rgb.copy()
    clean[m] = bg                                         # hand and weight: flat fill, nothing drawn in
    white = np.percentile(lin(clean).mean(2), 99.5)
    clean = (np.clip(lin(clean) / white, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)   # exposure only
    lo, hi = a["dark"] * 0.8, a["bright"] * 1.2
    mean = np.where(a["ok"], a["mean"], lo)   # masked hand / can: left dark, nothing drawn in
    far = (np.clip((mean - lo) / (hi - lo), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    return dict(clean=clean, far=np.dstack([far] * 3), design=np.dstack([(a["D"] * 255).astype(np.uint8)] * 3), r=a["r"], bright=a["bright"], dark=a["dark"])


if __name__ == "__main__":
    # usage: python scripts/photo_enhance.py     (reads photos/box, writes outputs/box_photos)
    ROOT = Path(__file__).resolve().parents[1]
    out = ROOT / "outputs" / "box_photos"
    out.mkdir(parents=True, exist_ok=True)
    for name in JOBS:
        res = process(ROOT / "photos" / "box", name)
        print(f"{name}: r={res['r']:.2f}  picture/background {res['bright'] / res['dark']:.2f}")
        strip = np.concatenate([res["clean"], res["far"], res["design"]], 1)
        cv2.imwrite(str(out / f"{name}_one_photo.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
