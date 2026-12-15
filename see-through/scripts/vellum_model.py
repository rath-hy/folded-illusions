"""Measured model of our vellum and printer (Dec 7 calibration photos, photos/vellum/).

Luminance only (share of the backlight seen by a camera straight above, dark room).

  blank(N)  light through N blank layers.  Measured: 1 layer 52%, 2 layers 23.5%, 4 layers 11.8%.
            NOT a simple power: the first layer costs about half (it turns the screen's light
            into diffuse light), each layer after that passes about 70%.
  ink(v)    what a printed area passes, relative to blank paper, for a file value v
            (luma of the sRGB file, 0..1).  From the unfolded-sheet photo registered to the file.

  stack = blank(N) * product of ink(v_i) over the layers.
"""
import numpy as np

_BL = {1: 0.52, 2: 0.235, 4: 0.118}


def blank(n):
    n = np.asarray(n, float)
    per2 = _BL[4] / _BL[2]  # per two extra layers beyond 2
    out = np.where(n <= 1, _BL[1] ** np.maximum(n, 0), _BL[2] * per2 ** ((n - 2) / 2.0))
    return np.where(n == 0, 1.0, out)


# file luma -> % of backlight through ONE printed layer (binned medians, unfolded-sheet photo)
_V = np.array([0.0, 0.075, 0.125, 0.225, 0.325, 0.425, 0.525, 0.625, 0.725, 0.825, 0.925, 1.0])
_L = np.array([6.5, 7.1, 9.3, 10.1, 10.9, 13.4, 17.0, 20.4, 20.7, 24.0, 33.9, 52.0])


def ink(v):
    return np.interp(np.clip(v, 0, 1), _V, _L) / 52.0


def stack(values):
    """values: list of arrays of file luma, one per layer present (same shape).  Returns luminance share."""
    n = len(values)
    out = blank(n) * np.ones_like(np.asarray(values[0], float))
    for v in values:
        out = out * ink(v)
    return out
