"""Stack several phone photos of the same squash of the box to bring the hidden picture out.

Per photo: find the box automatically (the textured region on the lit screen), straighten it,
fine-tune the corners, take the local average of the light, and mask whatever has no cell
texture (hand, can).  Then average the photos.  Only real photo data: nothing is drawn in.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from photo_enhance import CELL, H, W, design, lin

S = 1.3 * CELL


def find_box(im):
    L = lin(im).mean(2)
    L = L / np.percentile(L, 99)
    k = max(im.shape[:2]) / 2000.0
    m = cv2.GaussianBlur(L, (0, 0), 10 * k)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(L * L, (0, 0), 10 * k) - m * m, 0))
    # the lit screen: brightest big blob, filled; then stay well inside its edge
    scr = (cv2.GaussianBlur(L, (0, 0), 25 * k) > 0.2).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(scr)
    big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    hull = cv2.convexHull(cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0])
    inside = np.zeros_like(scr)
    cv2.fillConvexPoly(inside, hull, 1)
    inside = cv2.erode(inside, np.ones((int(70 * k) | 1,) * 2, np.uint8))
    tex = ((sd > 0.25) & (m > 0.15) & (m < 0.7) & (inside > 0)).astype(np.uint8)
    tex = cv2.morphologyEx(tex, cv2.MORPH_OPEN, np.ones((int(45 * k) | 1,) * 2, np.uint8))
    tex = cv2.morphologyEx(tex, cv2.MORPH_CLOSE, np.ones((int(45 * k) | 1,) * 2, np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(tex)
    big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    cnt = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    box = cv2.boxPoints(cv2.minAreaRect(cnt))
    c = box.mean(0)
    ang = np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0])
    return [tuple(p) for p in box[np.argsort(ang)]]  # clockwise from top-left-ish


def warp(im, corners, size=(W, H)):
    M = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]]))
    return cv2.warpPerspective(im, M, size, flags=cv2.INTER_AREA)


def register(im, which):
    """Corners (TL, TR, BR, BL of the upright picture) that best line the photo up with the intended picture."""
    small = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    Db = cv2.GaussianBlur(cv2.resize(design(which), (W // 4, H // 4)), (0, 0), S / 4)

    def score(p):
        out = warp(small, p.reshape(4, 2) * 0.5, (W // 4, H // 4))
        L = cv2.GaussianBlur(lin(out).mean(2), (0, 0), S / 4)
        return -np.corrcoef(L.ravel(), Db.ravel())[0, 1]

    c0 = np.float32(find_box(im))
    cands = [c0]
    e01, e12 = np.linalg.norm(c0[1] - c0[0]), np.linalg.norm(c0[2] - c0[1])
    ASP = H / W
    if max(e01, e12) / min(e01, e12) < 0.93 * ASP:   # a hand or the can hid one end: extend either end to the known shape
        if e12 >= e01:   # long sides are 1-2 and 3-0
            u = (c0[2] - c0[1]) / e12
            add = e01 * ASP - e12
            cands += [np.float32([c0[0] - u * add, c0[1] - u * add, c0[2], c0[3]]), np.float32([c0[0], c0[1], c0[2] + u * add, c0[3] + u * add])]
        else:
            u = (c0[1] - c0[0]) / e01
            add = e12 * ASP - e01
            cands += [np.float32([c0[0] - u * add, c0[1], c0[2], c0[3] - u * add]), np.float32([c0[0], c0[1] + u * add, c0[2] + u * add, c0[3]])]
    best = min(([tuple(q) for q in np.roll(c, -k, 0)] for c in cands for k in range(4)), key=lambda c: score(np.float32(c).ravel()))
    p0 = np.float32(best).ravel()
    lim = 0.03 * max(im.shape[:2])
    res = minimize(score, p0, method="Powell", options=dict(xtol=1.0, ftol=1e-4, maxiter=3000), bounds=[(v - lim, v + lim) for v in p0])
    return res.x.reshape(4, 2), -res.fun


def local(rgb):
    L = lin(rgb).mean(2)
    L = L / np.percentile(L, 99)
    mean = cv2.GaussianBlur(L, (0, 0), S)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(L * L, (0, 0), S) - mean * mean, 0))
    ok = sd > 0.55 * np.median(sd)          # cell texture present: not a hand, not the can
    ok = cv2.erode(ok.astype(np.uint8), np.ones((CELL * 2 + 1,) * 2, np.uint8)) > 0
    return mean, ok


def stack(paths, which, min_r=0.25):
    acc, wsum, used = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32), []
    for p in paths:
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        corners, r = register(im, which)
        if r < min_r:
            print(f"  {Path(p).name}: r={r:.2f}  skipped")
            continue
        rgb = warp(im, corners)
        mean, ok = local(rgb)
        mean = mean / np.median(mean[ok])    # each photo normalised by itself, not by the design
        acc += mean * ok
        wsum += ok
        used.append((Path(p).name, round(float(r), 2), rgb))
        print(f"  {Path(p).name}: r={r:.2f}")
    avg = acc / np.maximum(wsum, 1e-3)
    return avg, wsum > 0, used


def score(avg, ok, which):
    D = design(which)
    Db = cv2.GaussianBlur(D, (0, 0), S)
    r = float(np.corrcoef(avg[ok], Db[ok])[0, 1])
    b, d = float(avg[ok & (Db > 0.9)].mean()), float(avg[ok & (Db < 0.1)].mean())
    return r, b, d


def show(avg, ok, lo_pct=12, hi_pct=88):
    lo, hi = np.percentile(avg[ok], [lo_pct, hi_pct])
    v = np.clip((avg - lo) / (hi - lo), 0, 1)
    v = v * v * (3 - 2 * v)                 # smooth S-curve
    v[~ok] = 0
    return (v * 255).astype(np.uint8)


if __name__ == "__main__":
    # usage: python scripts/photo_stack.py [folder of photos]   (default: photos/box)
    ROOT = Path(__file__).resolve().parents[1]
    P = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "photos" / "box"
    out = ROOT / "outputs" / "box_photos"
    out.mkdir(parents=True, exist_ok=True)
    for name, which in (("sailboat", "A"), ("whale_tail", "B")):
        print(name)
        avg, ok, used = stack(sorted(P.glob(f"{name}_*.jpg")), which)
        r, b, d = score(avg, ok, which)
        print(f"  STACK of {len(used)}: r={r:.2f}  picture/background {b / d:.2f}")
        cv2.imwrite(str(out / f"{name}_stacked.png"), show(avg, ok))
