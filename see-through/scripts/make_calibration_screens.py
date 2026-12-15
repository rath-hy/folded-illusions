"""Two images to show full-screen on a tablet, to measure real paper and ink from a phone photo.

Each has a row of grey squares of KNOWN brightness (share of the screen's white).  They are in the
same photo as the paper, so whatever the phone camera does to tones, the squares give the scale
for converting photo pixels to "share of the light".  Everything else is black, so stray glare
from bare white screen does not spoil the dark readings.

  screen 1: three white windows to cover with 1, 2 and 4 layers of BLANK paper
  screen 2: one big white area to lay the printed sheet (and later the folded model) on
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "outputs" / "calibration"
FONT = str(Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf" / "DejaVuSans")
W, H = 2400, 1680
STEPS = [100, 50, 25, 12.5, 6.3, 3.1, 1.6, 0.8, 0.4, 0]  # % of white luminance


def enc(pct):  # luminance share -> sRGB pixel value
    L = pct / 100.0
    v = 12.92 * L if L <= 0.0031308 else 1.055 * L ** (1 / 2.4) - 0.055
    return int(round(255 * v))


def font(sz, bold=True):
    return ImageFont.truetype(FONT + ("-Bold.ttf" if bold else ".ttf"), sz)


def wedge(d, boxes):
    for (x0, y0, x1, y1), pct in zip(boxes, STEPS):
        v = enc(pct)
        d.rectangle([x0, y0, x1, y1], fill=(v, v, v), outline=(70, 70, 70), width=3)


def screen1():
    im = Image.new("RGB", (W, H), "black")
    d = ImageDraw.Draw(im)
    pw = 190
    wedge(d, [(60 + i * (pw + 40), 70, 60 + i * (pw + 40) + pw, 70 + pw) for i in range(len(STEPS))])
    d.text((W // 2, 320), "SCREEN 1   do NOT cover the grey squares above", fill=(150, 150, 150), font=font(44), anchor="mm")
    ww = 520
    for i, lab in enumerate(("1 layer", "2 layers", "4 layers")):
        x0 = 190 + i * (ww + 230)
        d.rectangle([x0, 520, x0 + ww, 520 + ww], fill="white")
        d.text((x0 + ww // 2, 520 + ww + 60), lab, fill=(170, 170, 170), font=font(52), anchor="mm")
    d.text((W // 2, H - 250), "Cover each white square with that many layers of BLANK vellum.", fill=(150, 150, 150), font=font(40), anchor="mm")
    d.text((W // 2, H - 180), "Each piece must cover its whole square.", fill=(150, 150, 150), font=font(40), anchor="mm")
    return im


def screen2():
    im = Image.new("RGB", (W, H), "black")
    d = ImageDraw.Draw(im)
    wx = int(W * 0.76)
    d.rectangle([0, 0, wx, H], fill="white")
    ph = 140
    wedge(d, [(wx + 330, 60 + i * (ph + 18), wx + 330 + ph + 60, 60 + i * (ph + 18) + ph) for i in range(len(STEPS))])
    lab = Image.new("RGB", (H, 200), "black")
    dl = ImageDraw.Draw(lab)
    dl.text((H // 2, 60), "SCREEN 2", fill=(170, 170, 170), font=font(52), anchor="mm")
    dl.text((H // 2, 140), "do NOT cover the grey squares", fill=(150, 150, 150), font=font(40), anchor="mm")
    im.paste(lab.rotate(90, expand=True), (wx + 60, 0))
    return im


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    screen1().save(OUT / "calibration_screen_1.png")
    screen2().save(OUT / "calibration_screen_2.png")
    print([enc(p) for p in STEPS])
