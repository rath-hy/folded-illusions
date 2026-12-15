"""Easy fold guide for the whale: one fold per picture, drawn on the REAL printed sheet as it
looks in your hands (front layer, no light behind), with the fold line, an arrow, and ruler
marks for the two folds that have no natural landmark.

usage: python scripts/make_easy_steps.py outputs/<run>     -> <run>/fold_steps_easy.pdf (+ preview png)
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from origami.facets import OrigamiModel, apply, reflection  # noqa: E402
from origami.folds import FoldRenderer  # noqa: E402
from origami.sheet import load_sheet  # noqa: E402
from origami.toplayer import render_top, top_grid  # noqa: E402
from origami.whale import UNFOLDED, WHALE, whale  # noqa: E402
from make_origami_printables import chord  # noqa: E402

FONT = str(Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf" / "DejaVuSans")
SIDE_CM = 7.5 * 2.54  # printed sheet side
RED = (225, 30, 40)
T = 760  # panel picture size (px)


def font(sz, bold=False):
    return ImageFont.truetype(FONT + ("-Bold.ttf" if bold else ".ttf"), sz)


def eligible(fd, f):
    return not ((fd.only is not None and fd.only not in f.tags) or (fd.skip and f.tags & set(fd.skip)))


class Panel:
    def __init__(self, stages, frame, sheet, back=False, lit=False, gain=None):
        o, ex, ey = (np.asarray(v, float) for v in frame)
        if back:  # look at it from behind: mirror left-right
            o, ex = o + ex, -ex
        self.m = OrigamiModel("p", stages, tuple(o), tuple(ex), tuple(ey))
        self.M = np.linalg.inv(np.array([[ex[0], ey[0], o[0]], [ex[1], ey[1], o[1]], [0, 0, 1]]))
        if lit:
            r = FoldRenderer([self.m], out_size=T, supersample=2).eval()
            with torch.no_grad():
                v = (r.render_one(sheet, 0) * (gain or 0.65 ** -(r.eff_layers[0] - 1))).clamp(0, 1)
            a = (v[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            idx = None
        else:
            g, mk, idx = top_grid(self.m, T, back=back, return_index=True)
            a = (render_top(sheet, g, mk)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            # visible paper edges: where the front facet changes
            e = np.zeros((T, T), bool)
            e[:, 1:] |= idx[:, 1:] != idx[:, :-1]
            e[1:, :] |= idx[1:, :] != idx[:-1, :]
            a[e] = (40, 40, 40)
        self.im = Image.fromarray(a)
        self.d = ImageDraw.Draw(self.im)

    def px(self, P):
        return apply(self.M, np.atleast_2d(np.asarray(P, float))) * T

    def dashed(self, a, b, col=RED, w=9):
        L = np.linalg.norm(b - a)
        for s in np.arange(0, L, 30):
            e = min(s + 18, L)
            p, q = a + (b - a) * s / L, a + (b - a) * e / L
            self.d.line([tuple(p), tuple(q)], fill="white", width=w + 6)
        for s in np.arange(0, L, 30):
            e = min(s + 18, L)
            p, q = a + (b - a) * s / L, a + (b - a) * e / L
            self.d.line([tuple(p), tuple(q)], fill=col, width=w)

    def crease(self, fd):
        """Draw the fold line; return its two end points (plane coords)."""
        n = np.asarray(fd.n, float) / np.linalg.norm(fd.n)
        p = np.asarray(fd.p, float)
        pts = []
        for f in self.m.facets():
            if not eligible(fd, f):
                continue
            ch = chord(f.plane_poly(), n, p @ n)
            if ch is not None and ch[1] is not None:
                pts += [ch[0], ch[1]]
        pts = np.array(pts)
        t = np.array([-n[1], n[0]])
        s = (pts - p) @ t
        a, b = pts[np.argmin(s)], pts[np.argmax(s)]
        A, B = self.px([a, b])
        self.dashed(A, B)
        return a, b

    def arrow(self, fd, shrink=0.12, behind=False):
        """Arrow from the farthest moving point to where it lands."""
        n = np.asarray(fd.n, float) / np.linalg.norm(fd.n)
        p = np.asarray(fd.p, float)
        best, bd = None, 0
        for f in self.m.facets():
            if not eligible(fd, f):
                continue
            P = f.plane_poly()
            dd = (P - p) @ n
            if dd.max() > bd:
                bd, best = dd.max(), P[np.argmax(dd)]
        land = apply(reflection(p, n), best[None])[0]
        a, b = self.px([best, land])
        a, b = a + (b - a) * shrink, b - (b - a) * shrink
        col = (20, 20, 20)
        for wd, c in ((16, "white"), (8, col)):
            if behind:
                L = np.linalg.norm(b - a)
                for s in np.arange(0, L - 30, 26):
                    self.d.line([tuple(a + (b - a) * s / L), tuple(a + (b - a) * min(s + 14, L - 30) / L)], fill=c, width=wd)
            else:
                self.d.line([tuple(a), tuple(b - (b - a) / np.linalg.norm(b - a) * 24)], fill=c, width=wd)
        u = (b - a) / np.linalg.norm(b - a)
        v = np.array([-u[1], u[0]])
        for grow, c in ((7, "white"), (0, col)):
            self.d.polygon([tuple(b + u * grow), tuple(b - u * (40 + grow) + v * (22 + grow)), tuple(b - u * (40 + grow) - v * (22 + grow))], fill=c)
        return best, land

    def dot(self, P, label=None, dx=18, dy=-18, col=RED):
        x, y = self.px(P)[0]
        self.d.ellipse([x - 13, y - 13, x + 13, y + 13], fill="white")
        self.d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=col)
        if label:
            self.label((x + dx, y + dy), label)

    def label(self, xy, text, sz=30, anchor="lm"):
        f = font(sz, True)
        box = self.d.textbbox(xy, text, font=f, anchor=anchor)
        self.d.rounded_rectangle([box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6], 8, fill=(255, 255, 255), outline=(60, 60, 60), width=2)
        self.d.text(xy, text, fill=(20, 20, 20), font=f, anchor=anchor)


def cm_in(u):
    cm = u * SIDE_CM
    inch = cm / 2.54
    e = round(inch * 8)
    whole, frac = divmod(e, 8)
    fr = {0: "", 1: " 1/8", 2: " 1/4", 3: " 3/8", 4: " 1/2", 5: " 5/8", 6: " 3/4", 7: " 7/8"}[frac]
    return f"{cm:.1f} cm ({whole}{fr} in)"


def main(run: Path):
    import json

    from origami.folds import use_run_paper

    cfg = json.loads((run / "config.json").read_text())
    lit_gain = cfg["gains"][-1] if use_run_paper(cfg) < 1 else None
    sheet = load_sheet(run, robust=True)
    wm = whale()
    (ka, kb), (hd,), (hf,), (fa, fb), (tl,) = wm.stages
    diamond = UNFOLDED.frame(0.0, 0.0, math.sqrt(2.0) * 1.06)
    wf = WHALE.frame(-0.62, -0.10, 1.36)
    panels = []

    # 1 kite
    p = Panel([], diamond, sheet)
    for fd in (ka, kb):
        p.crease(fd)
        p.arrow(fd, shrink=0.2)
    p.label((T // 2, 40), "red-marked corner on top", anchor="mm")
    panels.append((p, "1. Fold both top edges in", "Printed side facing you, held as a diamond. Fold the top-left and top-right edges in, toward you, so they meet on the middle line. You get a kite."))
    # 2 head
    p = Panel([[ka], [kb]], diamond, sheet)
    p.crease(hd)
    _, land = p.arrow(hd, shrink=0.1)
    p.dot(land, "corner goes here", dx=24, dy=-30)
    panels.append((p, "2. Fold the bottom corner up", "Bring the bottom corner up, toward you, until it touches the spot where the two flaps meet."))
    # 3 half (backward)
    p = Panel([[ka], [kb], [hd]], diamond, sheet)
    p.crease(hf)
    p.arrow(hf, shrink=0.04, behind=True)
    p.label((T * 0.27, T * 0.30), "this half goes", anchor="mm")
    p.label((T * 0.27, T * 0.30 + 44), "BEHIND", anchor="mm")
    panels.append((p, "3. Fold in half, backward", "Fold along the middle line, away from you: the left half goes behind the right half. The flaps stay on the outside."))
    # 4 turn + front fin
    st = [[ka], [kb], [hd], [hf]]
    p = Panel(st, wf, sheet)
    a, b = p.crease(fa)
    corner = np.array(WHALE.pt(-math.cos(math.radians(22.5)), -math.sin(math.radians(22.5))))
    da, db = sorted([np.linalg.norm(a - corner), np.linalg.norm(b - corner)], reverse=True)
    top, low = (a, b) if np.linalg.norm(a - corner) > np.linalg.norm(b - corner) else (b, a)
    p.arrow(fa, shrink=0.1)
    p.dot(corner, "flap corner", dx=-20, dy=-34, col=(30, 90, 220))
    p.dot(top, "A", dx=10, dy=-34)
    p.dot(low, "B", dx=-44, dy=30)
    fin_txt = f"A: {cm_in(da)} from the flap corner along the top edge. B: {cm_in(db)} from it down the short edge (almost its end)."
    panels.append((p, "4. Turn it like this, fold the fin", "Folded edge on top, sharp point on the right. Fold the flap's corner down, toward you, along A to B. " + fin_txt))
    # 5 back fin
    p = Panel(st + [[fa]], wf, sheet, back=True)
    a, b = p.crease(fb)
    p.arrow(fb, shrink=0.1)
    top, low = (a, b) if np.linalg.norm(a - corner) > np.linalg.norm(b - corner) else (b, a)
    p.dot(corner, "flap corner", dx=-150, dy=-34, col=(30, 90, 220))
    p.dot(top, "A", dx=-36, dy=-34)
    p.dot(low, "B", dx=22, dy=30)
    panels.append((p, "5. Flip over, fold the other fin", "Turn the whole thing over (point now on the left). Fold this flap's corner down, toward you, with the same A and B distances, so the two fins match."))
    # 6 tail
    p = Panel(st + [[fa], [fb]], wf, sheet)
    a, b = p.crease(tl)
    tip = np.array(WHALE.pt(0.0, 0.0))
    bot, up = (a, b) if p.px(a)[0][1] > p.px(b)[0][1] else (b, a)
    p.arrow(tl, shrink=0.1)
    p.dot(bot, "C", dx=-40, dy=30)
    p.dot(up, "D", dx=-14, dy=-36)
    panels.append((p, "6. Fold the point up: the tail", f"Flip back (point on the right). Fold the sharp point up, toward you, along C to D. C: {cm_in(np.linalg.norm(bot - tip))} from the point along the bottom edge. D: {cm_in(np.linalg.norm(up - tip))} from the point along the top edge."))
    # 7 done, 8 lit
    frame_done = (wm.origin, wm.ex, wm.ey)
    panels.append((Panel(wm.stages, frame_done, sheet), "7. Done", "This is the whale with no light behind it."))
    panels.append((Panel(wm.stages, frame_done, sheet, lit=True, gain=lit_gain), "8. Hold it up to a window", "With light coming through, all the layers add up and the whale appears."))

    # two letter pages, 4 panels each (2 x 2), 200 dpi
    W, H = 1700, 2200
    pages = []
    for pg in range(2):
        page = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(page)
        d.text((W // 2, 60), "How to fold the whale" + (" (continued)" if pg else ""), fill="black", font=font(52, True), anchor="mm")
        for i, (p, title, cap) in enumerate(panels[pg * 4 : pg * 4 + 4]):
            x = 70 + (i % 2) * (T + 40)
            y = 130 + (i // 2) * 1000
            d.text((x, y), title, fill="black", font=font(36, True))
            page.paste(p.im, (x, y + 56))
            d.rectangle([x, y + 56, x + T, y + 56 + T], outline=(170, 170, 170), width=2)
            words, lines, cur = cap.split(), [], ""
            f = font(25)
            for w in words:
                if d.textlength((cur + " " + w).strip(), font=f) > T:
                    lines.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            lines.append(cur)
            for j, ln in enumerate(lines):
                d.text((x, y + 56 + T + 14 + j * 33), ln, fill=(30, 30, 30), font=f)
        d.text((W // 2, H - 30), "Red dashes = fold here.  Arrow = where that part goes.  Every fold is toward you except step 3, which goes behind.", fill=(90, 90, 90), font=font(24), anchor="mm")
        pages.append(page)
    pages[0].save(run / "fold_steps_easy.pdf", "PDF", resolution=200, save_all=True, append_images=pages[1:])
    for i, pg in enumerate(pages, 1):
        pg.resize((W // 2, H // 2), Image.LANCZOS).save(run / f"fold_steps_easy_p{i}.png")
    print("wrote", run / "fold_steps_easy.pdf")
    print(fin_txt)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
