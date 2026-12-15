"""Print kit for a real-origami illusion (e.g. the fox face).

  page 1  the sheet (print on translucent paper), 7.5 x 7.5 in, cut line
  page 2  crease guide at the same size (print on plain paper): lay the vellum
          on top - you can see the lines through it - and pre-crease each one
  page 3  step-by-step origami diagrams + what each fold should show backlit

Usage: python scripts/make_origami_printables.py outputs/<run>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from origami.facets import OrigamiModel, apply, clip_halfplane  # noqa: E402
from origami.folds import FoldRenderer, get_states  # noqa: E402
from origami.folds import LIBRARY  # noqa: E402
from origami.fox import CHIN_DOWN  # noqa: E402
from origami.sheet import load_sheet  # noqa: E402

DPI = 300
PAGE = (int(8.5 * DPI), int(11 * DPI))
SIDE = int(7.5 * DPI)
_TTF = Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf"
FONT, FONTB = str(_TTF / "DejaVuSans.ttf"), str(_TTF / "DejaVuSans-Bold.ttf")
MEDIA = os.environ.get("MEDIA", "vellum")
STEP_COLORS = [(220, 40, 40), (30, 110, 220), (20, 150, 70), (200, 120, 0), (150, 50, 190), (0, 150, 160)]


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


def to_img(t):
    return Image.fromarray((t[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8))


def chord(poly, ns, c):
    """Segment where the line ns.x = c crosses a convex polygon (sheet coords)."""
    d = poly @ ns - c
    pts = []
    for i in range(len(poly)):
        a, b, da, db = poly[i], poly[(i + 1) % len(poly)], d[i], d[(i + 1) % len(poly)]
        if abs(da) < 1e-12:
            pts.append(a)
        elif da * db < 0:
            pts.append(a + da / (da - db) * (b - a))
    if len(pts) < 2:
        return None
    pts = np.array(pts)
    i, j = np.unravel_index(np.argmax(((pts[:, None] - pts[None]) ** 2).sum(-1)), (len(pts),) * 2)
    return pts[i], pts[j] if np.linalg.norm(pts[i] - pts[j]) > 1e-9 else None


def crease_segments(model: OrigamiModel):
    """(stage, p0, p1) in sheet coords for every crease each fold makes."""
    segs = []
    for k, stage in enumerate(model.stages):
        before = model.facets(upto=k)
        for fd in stage:
            n = np.asarray(fd.n, float) / np.linalg.norm(fd.n)
            p = np.asarray(fd.p, float)
            for f in before:
                if (fd.only is not None and fd.only not in f.tags) or (fd.skip and f.tags & set(fd.skip)):
                    continue
                ns, c = f.A[:2, :2].T @ n, (p - f.A[:2, 2]) @ n
                dd = f.poly @ ns - c
                if dd.max() < 1e-9 or dd.min() > -1e-9:
                    continue  # the fold line only touches this facet's edge: no crease in it
                ch = chord(f.poly, ns, c)
                if ch is not None and ch[1] is not None:
                    # Valley or mountain AS SEEN ON THE PRINTED SIDE of the flat sheet: a fold toward
                    # the viewer is a valley on a facet that is still face-up, and a mountain on one
                    # that an earlier fold has turned face-down (and the other way round for a fold
                    # made away from the viewer).
                    face_up = np.linalg.det(f.A[:2, :2]) > 0
                    segs.append((k, ch[0], ch[1], face_up != bool(getattr(fd, "back", False))))
    return segs


def styled_line(d, a, b, valley, width=7):
    """Origami notation: valley = blue dashes, mountain = red dash-dot."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    if L < 1:
        return
    u = (b - a) / L
    col = (25, 90, 215) if valley else (215, 30, 40)
    pat = [(34, True), (20, False)] if valley else [(40, True), (16, False), (8, True), (16, False)]
    s, i = 0.0, 0
    while s < L:
        ln, on = pat[i % len(pat)]
        e = min(s + ln, L)
        if on:
            d.line([tuple(a + u * s), tuple(a + u * e)], fill=col, width=width)
        s, i = e, i + 1


def diagram(model: OrigamiModel, upto: int, size: int, next_stage: bool = True, sheet=None):
    """Picture of the paper after `upto` stages (darker = more layers), with the
    next fold's crease in red.  With `sheet` (and upto=0) the paper shows the
    actual print, so you can turn your sheet to match."""
    face = getattr(model, "face", CHIN_DOWN)
    o, ex, ey = face.frame(*getattr(model, "diag_frame", (0.0, 0.28, 1.55)))
    m = OrigamiModel(model.name, model.stages[:upto], o, ex, ey)
    _, mk = m.layers(size, size)
    cnt = mk.sum(0)
    img = np.full((size, size, 3), 255, np.uint8)
    for k_, v in {1: 238, 2: 214, 3: 190, 4: 168, 5: 148, 6: 128, 7: 110, 8: 95}.items():
        img[cnt == k_] = (v, int(v * 0.93), int(v * 0.8))
    if sheet is not None and upto == 0:
        with torch.no_grad():
            tex = FoldRenderer([m], out_size=size, supersample=2).eval()(sheet)[0]
        tex = (tex[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        img = np.where((cnt > 0)[..., None], tex, img)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    # outline every facet edge
    M = np.linalg.inv(np.array([[ex[0], ey[0], o[0]], [ex[1], ey[1], o[1]], [0, 0, 1]]))
    to_px = lambda P: apply(M, P) * size
    for f in m.facets():
        P = to_px(f.plane_poly())
        d.line([tuple(x) for x in P] + [tuple(P[0])], fill=(120, 110, 90), width=2)
    if next_stage and upto < len(model.stages):
        for fd in model.stages[upto]:
            n = np.asarray(fd.n, float) / np.linalg.norm(fd.n)
            p = np.asarray(fd.p, float)
            for f in m.facets():
                if (fd.only is not None and fd.only not in f.tags) or (fd.skip and f.tags & set(fd.skip)):
                    continue
                P = f.plane_poly()
                ch = chord(P, n, p @ n)
                if ch is not None and ch[1] is not None:
                    a, b = to_px(np.array([ch[0], ch[1]]))
                    # dashed red crease
                    L = np.linalg.norm(b - a)
                    for s in np.arange(0, L, 18):
                        e = min(s + 10, L)
                        d.line([tuple(a + (b - a) * s / L), tuple(a + (b - a) * e / L)], fill=(220, 30, 30), width=6)
    return im


def backlit(model: OrigamiModel, upto: int, size: int, sheet, expo_base: float = 0.65, gain=None):
    """What the paper shows on a lightbox after `upto` folds, framed like its diagram."""
    if upto == 0:
        o, ex, ey = getattr(model, "unfolded_frame", None) or getattr(model, "face", CHIN_DOWN).frame(0.0, 0.0, float(np.sqrt(2.0)))  # unfolded, held as a diamond
    elif upto == len(model.stages):
        o, ex, ey = model.origin, model.ex, model.ey  # finished model: its own frame
    else:
        o, ex, ey = getattr(model, "face", CHIN_DOWN).frame(*getattr(model, "diag_frame", (0.0, 0.28, 1.55)))
    m = OrigamiModel(model.name, model.stages[:upto], o, ex, ey)
    r = FoldRenderer([m], out_size=size, supersample=2).eval()
    with torch.no_grad():
        g = expo_base ** -(r.eff_layers[0] - 1) if gain is None else (gain[0] if upto == 0 else gain[1])
        v = (r.render_one(sheet, 0) * g).clamp(0, 1)
    return to_img(v)


def main(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    from origami.folds import use_run_paper

    use_run_paper(cfg)
    # the origami model = the last fold state that is a real origami model
    model = [LIBRARY[n]() for n in cfg["folds"] if isinstance(LIBRARY[n](), OrigamiModel) and LIBRARY[n]().stages][-1]
    subject = getattr(model, "subject", "the fox")
    sheet = load_sheet(run, robust=True)
    states = get_states(cfg["folds"])
    gains = cfg["gains"]

    # page 1: the sheet
    p1 = Image.new("RGB", PAGE, "white")
    d = ImageDraw.Draw(p1)
    x0, y0 = (PAGE[0] - SIDE) // 2, int(1.25 * DPI)
    p1.paste(to_img(sheet).resize((SIDE, SIDE), Image.LANCZOS), (x0, y0))
    d.rectangle([x0 - 2, y0 - 2, x0 + SIDE + 1, y0 + SIDE + 1], outline=(150, 150, 150), width=2)
    d.text((PAGE[0] // 2, int(0.55 * DPI)), f"Origami {subject.replace('the ', '')} illusion: print on {MEDIA}, cut along the grey line", fill="black", font=font(46, True), anchor="mm")
    d.text((PAGE[0] // 2, y0 + SIDE + int(0.5 * DPI)), "Keep the PRINTED side facing you while folding and viewing.", fill=(60, 60, 60), font=font(36), anchor="mm")
    # the unfolded picture is meant to be seen as a diamond with sheet corner (0,1) on top
    face = getattr(model, "face", CHIN_DOWN)
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    up = np.asarray(model.unfolded_frame[2]) if getattr(model, "unfolded_frame", None) else face.ey
    top_corner = corners[np.argmin((corners - 0.5) @ up)]  # sheet corner that is on top in the diamond view
    cx, cy = x0 + top_corner[0] * SIDE, y0 + top_corner[1] * SIDE
    if top_corner[1] == 0:  # marker above the image, pointing down at the corner
        d.polygon([(cx - 20, cy - 70), (cx + 20, cy - 70), (cx, cy - 25)], fill=(200, 30, 30))
        d.text((cx - 45 if top_corner[0] else cx + 45, cy - 58), "Hold the unfolded sheet as a diamond with THIS corner on top", fill=(200, 30, 30), font=font(32, True), anchor="rm" if top_corner[0] else "lm")
    else:
        cx, cy = cx, cy  # marker below the image (drawn next)
    if top_corner[1] == 1:
        d.polygon([(cx - 20, cy + 70), (cx + 20, cy + 70), (cx, cy + 25)], fill=(200, 30, 30))
        d.text((cx + 45 if not top_corner[0] else cx - 45, cy + 58), "Hold the unfolded sheet as a diamond with THIS corner on top", fill=(200, 30, 30), font=font(32, True), anchor="lm" if not top_corner[0] else "rm")

    # page 2: crease guide at 1:1
    p2 = Image.new("RGB", PAGE, "white")
    d2 = ImageDraw.Draw(p2)
    d2.rectangle([x0, y0, x0 + SIDE, y0 + SIDE], outline=(0, 0, 0), width=4)
    segs = crease_segments(model)
    for k, a, b, valley in segs:
        styled_line(d2, (x0 + a[0] * SIDE, y0 + a[1] * SIDE), (x0 + b[0] * SIDE, y0 + b[1] * SIDE), valley)
    for k, a, b, valley in segs:  # step number on each crease (skip very short pieces)
        if np.linalg.norm(b - a) < 0.07:
            continue
        mx, my = x0 + (a[0] + b[0]) / 2 * SIDE, y0 + (a[1] + b[1]) / 2 * SIDE
        d2.ellipse([mx - 26, my - 26, mx + 26, my + 26], fill="white", outline=(25, 90, 215) if valley else (215, 30, 40), width=4)
        d2.text((mx, my), str(k + 1), fill="black", font=font(34, True), anchor="mm")
    d2.text((PAGE[0] // 2, int(0.55 * DPI)), "Crease guide: print on PLAIN paper, same size", fill="black", font=font(46, True), anchor="mm")
    d2.text((PAGE[0] // 2, int(0.9 * DPI)), "Lay the cut vellum sheet on top (printed side up), line up the corners, and crease along each line.", fill=(60, 60, 60), font=font(30), anchor="mm")
    ly = y0 + SIDE + 90
    styled_line(d2, (x0, ly), (x0 + 300, ly), True)
    d2.text((x0 + 330, ly), "VALLEY: fold toward you (the crease is the bottom of a V)", fill="black", font=font(32), anchor="lm")
    styled_line(d2, (x0, ly + 70), (x0 + 300, ly + 70), False)
    d2.text((x0 + 330, ly + 70), "MOUNTAIN: fold away from you (the crease is a ridge)", fill="black", font=font(32), anchor="lm")
    names = getattr(model, "step_names", ["1 diagonal", "2 corners to chin", "3 ears", "4 forehead (fold behind)"])[: len(model.stages)]
    d2.text((x0, ly + 150), "Numbers = fold order:  " + ",   ".join(names), fill="black", font=font(32, True), anchor="lm")
    d2.text((x0, ly + 215), "Valley / mountain is as seen from the printed side of the flat sheet. Where one fold goes through", fill=(60, 60, 60), font=font(28), anchor="lm")
    d2.text((x0, ly + 255), "several layers (fins, tail), its pieces alternate, because some layers are already turned over.", fill=(60, 60, 60), font=font(28), anchor="lm")

    # page 3: step-by-step
    p3 = Image.new("RGB", PAGE, "white")
    d3 = ImageDraw.Draw(p3)
    d3.text((PAGE[0] // 2, int(0.45 * DPI)), f"How to fold {subject}", fill="black", font=font(64, True), anchor="mm")
    # Row k: the paper after k folds with the NEXT crease dashed in red, and the
    # instruction for that crease beside it (like real origami diagrams).
    n = len(model.stages)
    steps = []
    for k in range(n + 1):
        if k < n:
            txt = f"{k + 1}. {model.steps[k]}"
            if k == 0:
                txt = "Cut square, printed side up, turned to match this picture. " + txt
            txt += " (red dashes)"
        else:
            txt = f"Done. Hold it up to a window or lightbox: {subject}."
        vname = "flat" if k == 0 else ("fox_mountain" if k == 1 else (model.name if k == n else None))
        steps.append((txt, k, vname))
    th = int(1.55 * DPI)
    for i, (txt, upto, vname) in enumerate(steps):
        y = int(0.85 * DPI) + i * int((9.6 / len(steps)) * DPI)
        p3.paste(diagram(model, upto, th, sheet=sheet).convert("RGB"), (int(0.35 * DPI), y))
        p3.paste(backlit(model, upto, th, sheet, gain=(gains[0], gains[-1]) if cfg.get("paper_t", 1.0) < 1 else None).resize((th, th), Image.LANCZOS), (int(0.35 * DPI) + th + int(0.2 * DPI), y))
        tx = int(0.35 * DPI) + 2 * th + int(0.45 * DPI)
        words, lines, cur = txt.split(), [], ""
        for w in words:
            if len(cur) + len(w) > 30:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        for j, ln in enumerate(lines):
            d3.text((tx, y + 30 + j * 44), ln, fill="black", font=font(34, j == 0))
    d3.text((PAGE[0] // 2, PAGE[1] - int(0.35 * DPI)), "Left: the paper at each step; fold along the red dashes.  Middle: what it shows on a lightbox at that point.", fill=(60, 60, 60), font=font(30), anchor="mm")

    pdf = run / "print_me.pdf"
    p1.save(pdf, "PDF", resolution=DPI, save_all=True, append_images=[p2, p3])
    for i, p in enumerate((p1, p2, p3), 1):
        p.resize((PAGE[0] // 3, PAGE[1] // 3)).save(run / f"print_page{i}_preview.png")
    big = to_img(sheet).resize((SIDE, SIDE), Image.LANCZOS)
    big.save(run / "PRINT_sheet_7.5in_300dpi.png", dpi=(DPI, DPI))
    print("wrote", pdf)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
