"""Make path.png, the start image for the Dharma wheel ("the path"), from Wikimedia Commons.

Source: "Dharma Wheel.svg" by Shazz, https://commons.wikimedia.org/wiki/File:Dharma_Wheel.svg, under the GNU Free
Documentation License 1.2 or later. The line art is padded, filled gold with the background and the gaps between
the spokes in cream silk, and resized to 1024 x 1024. path.png is a modified version under the same license.

usage: python make_path.py   (downloads the 1280 px rendering and writes path.png next to this file)
"""
import io
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/df/Dharma_Wheel.svg/1280px-Dharma_Wheel.svg.png"
SILK, GOLD, INK = (226, 206, 170), (214, 162, 64), (45, 38, 32)

req = urllib.request.Request(URL, headers={"User-Agent": "folded-illusions class project"})
a = np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(req).read())).convert("LA")).astype(float)
ink = a[..., 0] * a[..., 1] / 255 + 255 * (1 - a[..., 1] / 255) < 128        # the lines, over white
ink = np.pad(ink, 120)                                                         # so the knobs don't touch the edge
c = ink.shape[0] // 2
base = Image.fromarray(np.where(ink[..., None], 0, 255).astype(np.uint8).repeat(3, 2))
MARK = (1, 2, 3)
# the background: outside the wheel, and the eight gaps between the spokes
for seed in [(5, 5)] + [(int(c + 300 * np.cos(t)), int(c + 300 * np.sin(t))) for t in np.deg2rad(22.5 + 45 * np.arange(8))]:
    assert base.getpixel(seed) == (255, 255, 255), seed
    ImageDraw.floodfill(base, seed, MARK)
bg = (np.asarray(base) == MARK).all(-1)
out = np.empty(bg.shape + (3,), np.uint8)
out[:] = GOLD; out[bg] = SILK; out[ink] = INK
Image.fromarray(out).resize((1024, 1024), Image.LANCZOS).save(Path(__file__).with_name("path.png"))
