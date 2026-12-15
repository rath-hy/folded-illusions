"""Repaint the whale's eye on a locked folded picture: remove the round 'cartoon' eye
(and any stray dots) and paint a small, calm, half-lidded eye instead.
usage: calm_eye.py <in.png> <out.png> --eye x y [--erase x y r ...] [--angle deg] [--scale s]
Coordinates are in the image's own pixels."""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def patch_fill(a, cx, cy, r):
    """Fill a disc with the median colour of the darker half of the ring around it, feathered."""
    H, W, _ = a.shape
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - cx, yy - cy)
    ring = (d > r * 1.15) & (d < r * 1.8)
    px = a[ring]
    lum = px.mean(1)
    col = np.median(px[lum <= np.median(lum)], 0)
    w = np.clip((r * 1.1 - d) / (r * 0.35), 0, 1)[..., None]
    return a * (1 - w) + col * w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--eye", type=float, nargs=2, required=True)
    ap.add_argument("--erase", type=float, nargs="*", default=[])
    ap.add_argument("--angle", type=float, default=-22.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--r", type=float, default=11.0, help="radius of the old eye to paint out")
    args = ap.parse_args()
    im = Image.open(args.src).convert("RGB")
    a = np.asarray(im).astype(np.float32) / 255.0
    cx, cy = args.eye
    a = patch_fill(a, cx, cy, args.r)
    for i in range(0, len(args.erase), 3):
        a = patch_fill(a, *args.erase[i : i + 3])
    base = Image.fromarray((a * 255).astype(np.uint8))
    # draw the new eye on a 6x layer, then rotate it to lie along the body
    S, s = 6, args.scale
    L = Image.new("RGBA", (64 * S, 64 * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    c = 32 * S
    def ell(w, h, dy, col):
        d.ellipse([c - w * s * S, c + (dy - h) * s * S, c + w * s * S, c + (dy + h) * s * S], fill=col)
    ell(6.6, 3.3, 0.0, (222, 228, 236, 255))   # pale lid skin (almond)
    ell(4.4, 2.9, 0.2, (10, 12, 18, 255))      # dark eye
    # heavy upper lid: cover the top of the eye with a flat band of lid colour -> calm, half-closed
    d.rectangle([c - 8 * s * S, c - 4 * s * S, c + 8 * s * S, c - 1.9 * s * S], fill=(0, 0, 0, 0))
    d.line([c - 6.2 * s * S, c - 1.9 * s * S, c + 6.2 * s * S, c - 1.9 * s * S], fill=(8, 9, 14, 255), width=int(1.0 * s * S))
    d.ellipse([c + 0.9 * s * S, c - 1.0 * s * S, c + 2.0 * s * S, c + 0.1 * s * S], fill=(235, 240, 250, 255))  # highlight
    L = L.rotate(args.angle, resample=Image.BICUBIC).resize((64, 64), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.35))
    base.paste(L, (int(round(cx - 32)), int(round(cy - 32))), L)
    base.save(args.dst)


if __name__ == "__main__":
    main()
