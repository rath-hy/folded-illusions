"""Read real light levels off a phone photo of the calibration screens.

The screen shows grey squares of known luminance (STEPS, % of the screen's white).  Their
pixel values in the photo give a curve from photo pixel value to "share of the backlight",
which is then applied to any other spot in the same photo.
"""
import numpy as np
from PIL import Image, ImageOps

STEPS = np.array([100, 50, 25, 12.5, 6.3, 3.1, 1.6, 0.8, 0.4, 0.0])


def load(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB")).astype(np.float64)


def box(a, cx, cy, r=18):
    return a[int(cy - r) : int(cy + r), int(cx - r) : int(cx + r)].reshape(-1, 3).mean(0)


class Curve:
    """Per-channel map: photo pixel value -> % of the backlight, from the wedge."""

    def __init__(self, a, centres, r=18):
        self.px = np.array([box(a, x, y, r) for x, y in centres])  # (10, 3)
        self.black = self.px[-1]

    def table(self):
        return np.c_[STEPS, self.px.round(1)]

    def __call__(self, rgb):
        rgb = np.atleast_2d(rgb)
        out = np.zeros_like(rgb, dtype=float)
        for c in range(3):
            xs, ys = self.px[::-1, c], STEPS[::-1]  # ascending pixel value
            keep = np.r_[True, np.diff(xs) > 0.5]     # drop clipped / non-increasing steps
            xs, ys = xs[keep], ys[keep]
            ly = np.log(np.maximum(ys, 0.05))
            out[:, c] = np.exp(np.interp(rgb[:, c], xs, ly))
            out[rgb[:, c] <= xs[0], c] = 0.0
        return out
