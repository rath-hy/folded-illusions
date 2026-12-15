"""Squeeze box: a four-wall sleeve (a box with no floor or lid) printed with black-and-clear
static.  Squeeze it flat one way and hold it to a light: a sailboat.  Squeeze it flat the
other way: a whale's tail.  Each wall alone is the same random static whatever the pictures are.

Method: visual cryptography (Naor and Shamir 1994), following the Schrodinger's-box idea in
rath-hy/folded-illusions.  Each picture pixel is a 2 x 2 block of printed cells, two clear and
two black.  Two walls that end up stacked carry the SAME block where the picture is bright and
OPPOSITE blocks where it is dark, so light passes only in the bright parts.

What is new here: the sleeve is flattened like a rhombus, so each wall lands on a NEIGHBOUR
(wall 0 on 1 and 2 on 3 one way; 1 on 2 and 3 on 0 the other way).  Every wall is used in both
pictures, the stack is exactly two layers everywhere, and the sleeve's own corner creases line
the layers up.  Going round the loop the constraints close only if the two pictures have the
same left-right asymmetry, so both pictures are drawn mirror-symmetric.

usage: python scripts/squeeze_box.py            -> outputs/squeeze_box/
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "squeeze_box"
FONT = str(Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf" / "DejaVuSans")
import os

BW, BH = int(os.environ.get("BW", 16)), int(os.environ.get("BH", 46))  # picture pixels (blocks) per wall: across, along the sleeve
CELL_MM = float(os.environ.get("CELL", 1.95))  # printed cell; a block is 2 x 2 cells (big cells forgive a sloppy fold)
PREVIEW_SLIP = 0.75
UPF = int(os.environ.get("UPF", 2))  # 2 = classic 2 x 2 blocks per picture pixel; 1 = "random grid" (Kafri and Keren 1987): one cell per
#   picture pixel, same contrast, and for the same picture the cells are twice as big, so a slipped fold hurts half as much
NPAT = int(os.environ.get("NPAT", 2))  # 2 = only "top half clear" or "bottom half clear" blocks: a crease that is off shifts the layer sideways, and these do not care; 6 = all classic patterns
SEED = 0
ARR = np.array([[[1, 1], [0, 0]], [[0, 0], [1, 1]], [[1, 0], [1, 0]], [[0, 1], [0, 1]], [[1, 0], [0, 1]], [[0, 1], [1, 0]]], bool)


# ---------------------------------------------------------------- pictures (mirror-symmetric)
def _canvas():
    S = 16
    return Image.new("L", (BW * S, BH * S), 0), S  # LEFT half only; mirrored afterwards


def _finish(im, S):
    a = np.asarray(im.resize((BW, BH), Image.BOX), float) / 255.0 > 0.5
    return np.concatenate([a, a[:, ::-1]], 1)  # (BH, 2*BW), True = bright


def sailboat():
    im, S = _canvas()
    d = ImageDraw.Draw(im)
    W, H = BW * S, BH * S
    u = lambda x, y: (x * W, y * H)  # x: 0 = left edge, 1 = centre line
    d.polygon([u(0.90, 0.07), u(0.90, 0.62), u(0.14, 0.62)], fill=255)            # sail
    d.rectangle([u(0.955, 0.03), u(1.0, 0.70)], fill=255)                          # mast
    d.polygon([u(0.08, 0.66), u(1.0, 0.66), u(1.0, 0.76), u(0.30, 0.76)], fill=255)  # hull
    for k, y in enumerate((0.82, 0.88, 0.94)):                                    # waves
        pts = [u(x, y + 0.012 * math.sin(x * 9 + k * 1.7)) for x in np.linspace(0.02 + 0.07 * k, 1.0, 40)]
        d.line(pts, fill=255, width=int(0.016 * H))
    return _finish(im, S)


def whale_tail():
    im, S = _canvas()
    d = ImageDraw.Draw(im)
    W, H = BW * S, BH * S
    u = lambda x, y: (x * W, y * H)
    fluke = [(1.0, 0.24), (0.86, 0.17), (0.62, 0.11), (0.36, 0.10), (0.12, 0.15), (0.03, 0.22), (0.10, 0.25), (0.30, 0.26),
             (0.52, 0.31), (0.70, 0.40), (0.80, 0.52), (0.82, 0.74), (1.0, 0.74)]
    d.polygon([u(*p) for p in fluke], fill=255)
    for (x, y, r) in ((0.42, 0.50, 0.045), (0.24, 0.60, 0.035), (0.55, 0.64, 0.03)):  # drops
        d.ellipse([x * W - r * W, y * H - r * W, x * W + r * W, y * H + r * W], fill=255)
    for k, y in enumerate((0.78, 0.85, 0.92)):                                    # water
        pts = [u(x, y + 0.012 * math.sin(x * 9 + k * 2.1)) for x in np.linspace(0.02 + 0.05 * k, 1.0, 40)]
        d.line(pts, fill=255, width=int(0.018 * H))
    d.polygon([u(0.80, 0.745), u(1.0, 0.745), u(1.0, 0.80), u(0.72, 0.80)], fill=0)   # the tail goes into the water
    return _finish(im, S)


# ---------------------------------------------------------------- the four walls
def up(pic):  # picture pixels -> cells
    return np.repeat(np.repeat(pic, UPF, 0), UPF, 1)


def flip(w):
    return w[:, ::-1]


def make_walls(A, B, rng):
    """A, B: (BH, 2*BW) pictures.  Returns 4 walls of cells (True = clear), in strip order."""
    AL, AR, BL = up(A[:, :BW]), up(A[:, BW:]), up(B[:, :BW])
    if UPF == 2:
        a = ARR[rng.integers(0, NPAT, (BH, BW))].transpose(0, 2, 1, 3).reshape(2 * BH, 2 * BW)
    else:
        a = rng.integers(0, 2, (BH, BW)).astype(bool)
    w0 = a
    w1 = np.where(AL, flip(w0), ~flip(w0))          # squeeze A: wall 0 lands on wall 1 (mirrored)
    w2 = np.where(BL, flip(w1), ~flip(w1))          # squeeze B: wall 1 lands on wall 2
    w3 = np.where(flip(AR), flip(w2), ~flip(w2))    # squeeze A: wall 2 lands on wall 3
    return [w0, w1, w2, w3]


def squeezed(w, which):
    """The two stacked layers of a squeeze, as seen from the front: (front, back), each 2 walls wide."""
    if which == "A":
        return np.concatenate([w[1], w[2]], 1), np.concatenate([flip(w[0]), flip(w[3])], 1)
    return np.concatenate([w[2], w[3]], 1), np.concatenate([flip(w[1]), flip(w[0])], 1)


# ---------------------------------------------------------------- how it looks on real vellum
def simulate(front, back, sheet_t=0.485, black_t=0.125, slip_mm=0.0, blur_mm=0.15, px_per_cell=8, slip_y=None):
    """Luminance (share of the bare light) through two printed vellum sheets.
    Defaults are MEASURED (Dec 7 calibration photos): two blank layers pass 23.5% (0.485 squared),
    and the darkest printed areas pass 12.5% of what blank paper passes.
    sheet_t: per layer, so that sheet_t**2 is the two-layer value; black_t: what printed black still passes;
    slip_mm: how far the back layer is off; blur_mm: how much the vellum softens the back layer."""
    k = px_per_cell
    f = np.repeat(np.repeat(front, k, 0), k, 1).astype(float)
    b = np.repeat(np.repeat(back, k, 0), k, 1).astype(float)
    tf = sheet_t * (black_t + (1 - black_t) * f)
    tb = sheet_t * (black_t + (1 - black_t) * b)
    # a crease that is off moves the layer ACROSS the sleeve (x) about three times more than along it (y)
    sx = int(round(slip_mm / CELL_MM * k))
    sy = int(round((slip_mm / 3.0 if slip_y is None else slip_y) / CELL_MM * k))
    tb = np.roll(np.roll(tb, sx, 1), sy, 0)
    if blur_mm > 0:
        tb = np.asarray(Image.fromarray((tb * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur_mm / CELL_MM * k)), float) / 255
    return tf * tb


def to_img(lum, adapt=1.0, blur_cells=0.0, k=8):
    v = np.clip(lum * adapt, 0, 1) ** (1 / 2.2)
    im = Image.fromarray((v * 255).astype(np.uint8))
    return im.filter(ImageFilter.GaussianBlur(blur_cells * k)) if blur_cells else im


def font(sz, bold=False):
    return ImageFont.truetype(FONT + ("-Bold.ttf" if bold else ".ttf"), sz)


def preview(w, pics):
    """One figure: the strip, and each squeeze as it should look on the vellum."""
    k = 8
    tiles = []
    strip = np.concatenate(w, 1)
    one = simulate(strip, np.ones_like(strip), blur_mm=0, px_per_cell=k) / 0.485 * (0.52 / 0.485)  # one sheet; blank second layer removed
    stats = {}
    for name, label in (("A", "sailboat"), ("B", "whale tail")):
        f, b = squeezed(w, name)
        lum = simulate(f, b, slip_mm=PREVIEW_SLIP, px_per_cell=k)
        inside = np.repeat(np.repeat(up(pics[name]), k, 0), k, 1)
        stats[name] = (float(lum[inside].mean()), float(lum[~inside].mean()))
        tiles.append((f"Squeezed one way, light behind" if name == "A" else "Squeezed the other way, light behind", to_img(lum, k=k)))
        tiles.append(("Same, from arm's length", to_img(lum, adapt=1.0 / lum[inside].mean() * 0.8, blur_cells=1.2, k=k)))
    f, b = squeezed(w, "A")
    front = np.repeat(np.repeat(f, k, 0), k, 1)
    nolight = Image.fromarray((np.where(front, 235, 25)).astype(np.uint8))
    th = 620
    def fit(im):
        return im.convert("RGB").resize((int(im.width * th / im.height), th), Image.LANCZOS)
    row2 = [("Squeezed, NO light behind: only static", fit(nolight))] + [(t, fit(im)) for t, im in tiles]
    sw = fit(to_img(one, k=k))
    W = sum(im.width for _, im in row2) + 20 * (len(row2) + 1)
    can = Image.new("RGB", (W, th * 2 + 190), "white")
    d = ImageDraw.Draw(can)
    d.text((W // 2, 30), "The printed strip, flat, light behind: four walls of static", fill="black", font=font(26, True), anchor="mm")
    can.paste(sw, ((W - sw.width) // 2, 56))
    x = 20
    for t, im in row2:
        d.text((x + im.width // 2, th + 100), t, fill="black", font=font(19, True), anchor="mm")
        can.paste(im, (x, th + 124))
        x += im.width + 20
    (a1, a0), (b1, b0) = stats["A"], stats["B"]
    d.text((W // 2, th * 2 + 160), f"Simulated with your measured vellum and ink, fold off by {PREVIEW_SLIP} mm: bright parts pass {100 * (a1 + b1) / 2:.0f}% of the light, dark parts {100 * (a0 + b0) / 2:.0f}%.", fill=(40, 40, 40), font=font(20), anchor="mm")
    can.save(OUT / "squeeze_box_preview.png")
    return stats


def print_sheet(w):
    """Letter page, landscape, 600 dpi: the strip of four walls with fold and cut marks."""
    DPI = 600
    mm = lambda v: v / 25.4 * DPI
    PW, PH = int(11 * DPI), int(8.5 * DPI)
    strip = np.concatenate(w, 1)
    Hc, Wc = strip.shape
    sw, sh = int(round(mm(Wc * CELL_MM))), int(round(mm(Hc * CELL_MM)))
    rows = np.minimum(((np.arange(sh) + 0.5) * Hc / sh).astype(int), Hc - 1)
    cols = np.minimum(((np.arange(sw) + 0.5) * Wc / sw).astype(int), Wc - 1)
    img = np.where(strip[rows][:, cols], 255, 0).astype(np.uint8)
    page = Image.new("L", (PW, PH), 255)
    x0, y0 = (PW - sw) // 2, (PH - sh) // 2 + int(mm(3))
    page.paste(Image.fromarray(img), (x0, y0))
    d = ImageDraw.Draw(page)
    t = int(mm(0.25))
    for i in range(5):  # fold / cut ticks above and below
        x = x0 + int(round(i * sw / 4))
        for ya, yb in ((y0 - int(mm(7)), y0 - int(mm(1.5))), (y0 + sh + int(mm(1.5)), y0 + sh + int(mm(7)))):
            d.line([(x, ya), (x, yb)], fill=0, width=t)
        d.text((x, y0 - int(mm(9))), "cut" if i in (0, 4) else "fold", fill=0, font=font(int(mm(2.6)), True), anchor="mb")
    for i in range(4):
        d.text((x0 + int((i + 0.5) * sw / 4), y0 + sh + int(mm(4))), f"wall {i + 1}", fill=90, font=font(int(mm(2.6))), anchor="mt")
    d.text((PW // 2, int(mm(6))), f"SQUEEZE BOX   print on {os.environ.get('MEDIA', 'vellum')} at 100% (actual size)   cut out the black-and-white strip   fold at the 3 fold marks, printed side IN", fill=0, font=font(int(mm(3.0)), True), anchor="mt")
    d.line([(x0, y0 + sh + int(mm(11))), (x0 + int(mm(100)), y0 + sh + int(mm(11)))], fill=0, width=t)
    d.text((x0 + int(mm(103)), y0 + sh + int(mm(11))), "this line is 100 mm", fill=0, font=font(int(mm(2.6))), anchor="lm")
    page.save(OUT / "squeeze_box_print.pdf", "PDF", resolution=DPI)
    page.resize((PW // 6, PH // 6), Image.LANCZOS).save(OUT / "squeeze_box_print_preview.png")
    return Wc * CELL_MM / 4, Hc * CELL_MM


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pics = {"A": sailboat(), "B": whale_tail()}
    w = make_walls(pics["A"], pics["B"], rng)
    for name in "AB":
        f, b = squeezed(w, name)
        inside = up(pics[name])
        st = f & b
        print(f"squeeze {name}: clear {st[inside].mean():.1%} where the picture is bright, {st[~inside].mean():.1%} where it is dark")
    # a wall alone tells nothing: its clear share is the same inside and outside either picture
    for name in "AB":
        f, b = squeezed(w, name)
        inside = up(pics[name])
        print(f"  front layer alone, squeeze {name}: clear {f[inside].mean():.1%} inside the picture, {f[~inside].mean():.1%} outside")
    np.save(OUT / "walls.npy", np.stack(w))
    Image.fromarray(np.concatenate([np.repeat(np.repeat(pics[n], 6, 0), 6, 1) for n in "AB"], 1).astype(np.uint8) * 255).save(OUT / "pictures.png")
    stats = preview(w, pics)
    print("on vellum, share of the light (bright, dark):", {k: (round(a, 3), round(b, 3)) for k, (a, b) in stats.items()})
    for slip in (0.0, 0.5, 1.0, 1.5):
        f, b = squeezed(w, "B")
        lum = simulate(f, b, slip_mm=slip, px_per_cell=16)
        inside = np.repeat(np.repeat(up(pics["B"]), 16, 0), 16, 1)
        print(f"  fold off by {slip} mm: bright {100 * lum[inside].mean():.1f}%  dark {100 * lum[~inside].mean():.1f}%")
    ww, hh = print_sheet(w)
    print(f"wall {ww:.1f} x {hh:.1f} mm; picture {2 * ww:.0f} x {hh:.0f} mm; cells {CELL_MM} mm")


if __name__ == "__main__":
    main()
