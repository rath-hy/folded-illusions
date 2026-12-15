"""How the squeeze box looks with the room lights ON, held against a tablet at full brightness.

What you see = light coming through from the screen + room light bouncing off the front of the paper.
  through:  screen brightness x measured transmission (two blank vellum layers 23.5%, black leaks 12.5%)
  bounce:   room light on the paper x how much the front reflects / pi
ASSUMED, not measured: tablet 500 nits; the front of the vellum reflects 50% where the front layer is
clear and 15% where it is black; clear film passes 92% per layer, toner on film leaks 3%, film reflects 6%.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import squeeze_box as sb

FONT = str(Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf" / "DejaVuSans")
font = lambda sz, b=True: ImageFont.truetype(FONT + ("-Bold.ttf" if b else ".ttf"), sz)
K, SLIP, NITS = 8, 0.75, 500.0
MEDIA = {"vellum": dict(sheet_t=0.485, black_t=0.125, rho_clear=0.50, rho_black=0.15),
         "film": dict(sheet_t=0.92, black_t=0.03, rho_clear=0.06, rho_black=0.06)}


def view(w, which, lux, media="vellum", nits=NITS):
    m = MEDIA[media]
    f, b = sb.squeezed(w, which)
    through = nits * sb.simulate(f, b, sheet_t=m["sheet_t"], black_t=m["black_t"], slip_mm=SLIP, px_per_cell=K)
    front = np.repeat(np.repeat(f, K, 0), K, 1)
    bounce = lux / np.pi * np.where(front, m["rho_clear"], m["rho_black"])
    return through + bounce  # nits


def stats(w, pics, lux, media, nits=NITS):
    out = []
    for which in "AB":
        L = view(w, which, lux, media, nits)
        inside = np.repeat(np.repeat(sb.up(pics[which]), K, 0), K, 1)
        out.append((L[inside].mean(), L[~inside].mean()))
    a = np.mean(out, 0)
    return a[0], a[1], a[0] / a[1]


def far(L, inside):
    lin = np.clip(L / L[inside].mean() * 0.8, 0, 1)
    im = Image.fromarray((lin * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.3 * K))
    return Image.eval(im, lambda x: int(255 * (x / 255) ** (1 / 2.2)))


def main():
    rng = np.random.default_rng(sb.SEED)
    pics = {"A": sb.sailboat(), "B": sb.whale_tail()}
    w = sb.make_walls(pics["A"], pics["B"], rng)
    print("media   room lux   picture nits   background nits   ratio")
    for media in ("vellum", "film"):
        for lux in (0, 150, 300, 500, 1000):
            br, dk, r = stats(w, pics, lux, media)
            print(f"{media:7s} {lux:6d}      {br:6.0f}         {dk:6.0f}          {r:4.1f}")
    print("vellum, 300 lux, against a bright window (5000 nits):", [round(x, 1) for x in stats(w, pics, 300, "vellum", 5000)])
    cols = [("Vellum, dark room", "vellum", 0), ("Vellum, classroom lights on", "vellum", 300), ("Vellum, very bright room", "vellum", 1000), ("Clear film, classroom lights on", "film", 300)]
    H = 520
    tiles = []
    for which in "AB":
        inside = np.repeat(np.repeat(sb.up(pics[which]), K, 0), K, 1)
        for _, media, lux in cols:
            im = far(view(w, which, lux, media), inside)
            tiles.append(im.resize((int(im.width * H / im.height), H), Image.LANCZOS))
    tw = tiles[0].width
    W = 4 * (tw + 30) + 30
    can = Image.new("RGB", (W, 2 * (H + 20) + 150), "white")
    d = ImageDraw.Draw(can)
    for j, (t, media, lux) in enumerate(cols):
        x = 30 + j * (tw + 30)
        _, _, r = stats(w, pics, lux, media)
        d.text((x + tw // 2, 28), t, fill="black", font=font(21), anchor="mm")
        d.text((x + tw // 2, 60), f"picture {r:.1f}x brighter than its background", fill=(70, 70, 70), font=font(17, False), anchor="mm")
        for i in range(2):
            can.paste(tiles[i * 4 + j].convert("RGB"), (x, 84 + i * (H + 20)))
    d.text((W // 2, 2 * (H + 20) + 112), "On a tablet at full brightness, seen from a few steps back, folds off by 0.75 mm. Vellum numbers measured; room light, reflection and film numbers assumed.", fill=(60, 60, 60), font=font(18, False), anchor="mm")
    can.save(sb.OUT / "squeeze_box_room_light.png")
    print(can.size)


if __name__ == "__main__":
    main()
