"""Putting a picture on folded paper, seen from where a photo was taken.

The photo of the folded calibration sheet says, for every pixel of paper, which sheet point it shows
(recover.py). So for every visible sheet point, print the picture's color at the place that point
lands in the photo. Fold the print the same way, look from the same spot, and the picture appears,
as if the paper weren't there.

  project_picture()   the sheet to print, with bleed past each visible area's edge
  predicted_view()    the photo repainted from that sheet: what you should see
  compare_folds()     how much two folds of the same sheet differ, seen from one spot
  save_print()        an A4 PDF with a cut line and scale bar
"""
import cv2
import numpy as np

from layout import inside
from recover import apply_warp, gray


def test_picture(size=(900, 1200)):
    """A picture that shows misalignment: a grid, rings, a big F (which also shows mirroring) and
    color bands. size: (height, width)."""
    H, W = size
    yy, xx = np.mgrid[0:H, 0:W] / max(H, W)
    img = np.stack([0.55 + 0.35 * np.sin(6 * xx), 0.55 + 0.35 * np.sin(6 * yy + 1), 0.6 + 0.3 * np.cos(5 * (xx + yy))], -1)
    r = np.hypot(xx - W / max(H, W) / 2, yy - H / max(H, W) / 2)
    img[(np.sin(r * 60) > 0.7)] *= 0.55
    step = max(H, W) // 12
    img[::step] = 0.1
    img[:, ::step] = 0.1
    out = (np.clip(img, 0, 1) * 255).astype(np.uint8).copy()
    s = min(H, W)
    x0, y0, t = W // 2 - s // 6, H // 2 - s // 4, s // 14
    for (a, b, c, d) in [(x0, y0, x0 + t, y0 + s // 2), (x0, y0, x0 + s // 3, y0 + t), (x0, y0 + s // 5, x0 + s // 4, y0 + s // 5 + t)]:
        cv2.rectangle(out, (a, b), (c, d), (200, 30, 30), -1)
    return out.astype(np.float32) / 255


def picture_frame(picture, result, fit="cover", margin=0.0):
    """Where the picture sits in the photo: upright, centered on the recovered paper's bounding box.
    "cover" fills the box (cropping the picture), "contain" shows all of it. Returns (left, top, photo
    pixels per picture pixel)."""
    rows, cols = np.nonzero(result["label"] >= 0)
    if not len(rows):
        raise ValueError("no paper was recovered in the photo")
    lo, hi = np.array([cols.min(), rows.min()], float), np.array([cols.max(), rows.max()], float)
    pad = margin * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ph, pw = picture.shape[:2]
    scale = (max if fit == "cover" else min)((hi[0] - lo[0]) / pw, (hi[1] - lo[1]) / ph)
    c = (lo + hi) / 2
    return c[0] - pw * scale / 2, c[1] - ph * scale / 2, scale


def white_levels(photo, result, layout, sheet_print, percentile=90):
    """How bright white paper is on each face in the photo. Faces turned away from the light are
    darker, and print can only darken paper, so equalizing means darkening the brighter faces."""
    g = gray(photo)
    out = {}
    for f in result["faces"]:
        m = result["label"] == f
        if m.sum() < 50:
            continue
        pred = sheet_print.sample(result["sheet_mm"][m])
        white = g[m][np.nan_to_num(pred, nan=0) > 0.9]
        if len(white) >= 20:
            out[f] = float(np.percentile(white, percentile))
    return out


def project_picture(picture, result, layout, frame=None, dpi=300, bleed_mm=3.0, levels=None, min_piece_mm2=2.0):
    """The sheet to print. Every sheet point visible in the photo gets the picture's color where it
    lands; paper within bleed_mm of a visible area gets its nearest visible face's color too (from
    that face's map, extended), so a fold that's a little off shows color, not white. levels: white
    levels per face (white_levels()) to even out lighting. Returns (sheet (R, R, 3), printed (R, R),
    visible (R, R) the face each visible sheet point shows or -1, frame)."""
    frame = picture_frame(picture, result) if frame is None else frame
    left, top, scale = frame
    R = int(round(layout.sheet_mm / 25.4 * dpi))
    mm = (np.arange(R) + 0.5) * layout.sheet_mm / R
    Hh, Ww = result["label"].shape
    visible = np.full((R, R), -1, np.int32)
    for f, fit in result["faces"].items():
        poly = layout.faces[f]
        lo, hi = np.floor(poly.min(0) / layout.sheet_mm * R).astype(int), np.ceil(poly.max(0) / layout.sheet_mm * R).astype(int)
        xs, ys = np.arange(max(lo[0], 0), min(hi[0] + 1, R)), np.arange(max(lo[1], 0), min(hi[1] + 1, R))
        if not len(xs) or not len(ys):
            continue
        xx, yy = np.meshgrid(xs, ys)
        P = np.c_[mm[xx.ravel()], mm[yy.ravel()]]
        on = inside(P, poly, eps=1e-6)
        q = np.rint(apply_warp(fit["warp"], P[on])).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < Ww) & (q[:, 1] < Hh)
        seen = np.zeros(len(q), bool)
        seen[ok] = result["label"][q[ok, 1], q[ok, 0]] == f
        idx = np.flatnonzero(on)[seen]
        visible[yy.ravel()[idx], xx.ravel()[idx]] = f
    if min_piece_mm2:
        px_mm2 = (layout.sheet_mm / R) ** 2
        for f in np.unique(visible[visible >= 0]):
            n, comp, st, _ = cv2.connectedComponentsWithStats((visible == f).astype(np.uint8), connectivity=8)
            small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] * px_mm2 < min_piece_mm2)
            small = small[small > 0]
            if len(small):
                visible[np.isin(comp, small)] = -1
    # Bleed: paper near a visible area takes the nearest visible face.
    face = visible.copy()
    if bleed_mm > 0 and (visible >= 0).any():
        dist, nearest = cv2.distanceTransformWithLabels((visible < 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                        labelType=cv2.DIST_LABEL_PIXEL)
        values = np.zeros(nearest.max() + 1, np.int32)
        values[nearest[visible >= 0]] = visible[visible >= 0]
        grow = (visible < 0) & (dist <= bleed_mm / layout.sheet_mm * R)
        face[grow] = values[nearest[grow]]
    mx, my = np.full((R, R), -1, np.float32), np.full((R, R), -1, np.float32)
    shade = np.ones((R, R), np.float32)
    low = min(levels.values()) if levels else None
    for f in np.unique(face[face >= 0]):
        rows, cols = np.nonzero(face == f)
        q = apply_warp(result["faces"][f]["warp"], np.c_[mm[cols], mm[rows]])
        mx[rows, cols] = (q[:, 0] - left) / scale - 0.5
        my[rows, cols] = (q[:, 1] - top) / scale - 0.5
        if levels and f in levels:
            shade[rows, cols] = low / levels[f]
    colors = cv2.remap(picture.astype(np.float32), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    sheet = np.ones((R, R, 3), np.float32)
    printed = face >= 0
    sheet[printed] = np.clip(colors[printed] * shade[printed][:, None], 0, 1)
    return sheet, printed, visible, frame


def placed_picture(picture, frame, shape):
    """The picture as it should appear in the photo's frame: (image (H, W, 3), covered (H, W))."""
    left, top, scale = frame
    H, W = shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mx, my = ((xx - left) / scale - 0.5).astype(np.float32), ((yy - top) / scale - 0.5).astype(np.float32)
    img = cv2.remap(picture.astype(np.float32), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1))
    ph, pw = picture.shape[:2]
    return np.clip(img, 0, 1), (mx >= 0) & (my >= 0) & (mx <= pw - 1) & (my <= ph - 1)


def predicted_view(photo, sheet, result, layout, levels=None):
    """The photo with its recovered paper repainted from the printed sheet, folded by the recovered
    map: what you should see from the camera's spot. levels: white levels per face, to keep each
    face's lighting, as real paper would."""
    out = photo.copy()
    s = sheet.shape[0] / layout.sheet_mm
    m = result["label"] >= 0
    xy = result["sheet_mm"][m] * s - 0.5
    painted = cv2.remap(sheet.astype(np.float32), xy[:, :1].astype(np.float32), xy[:, 1:].astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)[:, 0]
    if levels:
        lv = np.array([levels.get(f, 1.0) for f in result["label"][m]])
        painted = painted * lv[:, None]
    out[m] = painted
    return np.clip(out, 0, 1)


def compare_folds(result_a, result_b, layout, step_mm=1.0, remove_camera=False):
    """How differently two folds of the same sheet put the paper, photographed from the same spot
    (a tripod): for every sheet point visible in both, the distance in pixels between where each
    fold puts it. remove_camera: first take out the best single homography between the two, which
    absorbs a small camera shift between the photos (and also any shift of the whole model).
    Returns dict(per_face {face: (median, 90th percentile, points)}, median, p90, max, error)."""
    n = int(round(layout.sheet_mm / step_mm))
    u = (np.arange(n) + 0.5) * step_mm
    xx, yy = np.meshgrid(u, u)
    P = np.c_[xx.ravel(), yy.ravel()]
    A, B, faces = [], [], []
    for f in set(result_a["faces"]) & set(result_b["faces"]):
        on = inside(P, layout.faces[f], eps=1e-6)
        pa = apply_warp(result_a["faces"][f]["warp"], P[on])
        pb = apply_warp(result_b["faces"][f]["warp"], P[on])
        keep = _seen(result_a, pa, f) & _seen(result_b, pb, f)
        A.append(pa[keep]), B.append(pb[keep]), faces.append(np.full(keep.sum(), f))
    if not A or not sum(len(a) for a in A):
        raise ValueError("no paper is visible in both photos")
    A, B, faces = np.concatenate(A), np.concatenate(B), np.concatenate(faces)
    if remove_camera:
        H, _ = cv2.findHomography(A, B, cv2.RANSAC, 3.0)
        A = cv2.perspectiveTransform(A.reshape(-1, 1, 2), H).reshape(-1, 2)
    d = np.linalg.norm(A - B, axis=1)
    per = {int(f): (float(np.median(d[faces == f])), float(np.percentile(d[faces == f], 90)), int((faces == f).sum()))
           for f in np.unique(faces)}
    return dict(per_face=per, median=float(np.median(d)), p90=float(np.percentile(d, 90)), max=float(d.max()), error=d)


def _seen(result, q, f):
    H, W = result["label"].shape
    r = np.rint(q).astype(int)
    ok = (r[:, 0] >= 0) & (r[:, 1] >= 0) & (r[:, 0] < W) & (r[:, 1] < H)
    out = np.zeros(len(q), bool)
    out[ok] = result["label"][r[ok, 1], r[ok, 0]] == f
    return out


def save_print(sheet, path, sheet_mm, dpi=300, page_mm=(210, 297), top_mm=10, note=None):
    """An A4 PDF of the sheet at actual size. The sheet stays clean inside a black cut line and the
    rest of the page is hatched, to throw away. Print at 100%."""
    from PIL import Image, ImageDraw, ImageFont
    px = lambda m: round(m / 25.4 * dpi)
    W, H = px(page_mm[0]), px(page_mm[1])
    R = px(sheet_mm)
    img = Image.fromarray((np.clip(sheet, 0, 1) * 255).astype(np.uint8)).resize((R, R), Image.LANCZOS)
    page = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(page)
    for d in range(-H, W, px(6)):
        draw.line([d, H, d + H, 0], fill=(200, 200, 200), width=2)
    x0, y0 = (W - R) // 2, px(top_mm)
    page.paste(img, (x0, y0))
    draw.rectangle([x0 - 3, y0 - 3, x0 + R + 2, y0 + R + 2], outline=(0, 0, 0), width=3)
    bx, by = x0, y0 + R + px(10)
    extra = f"\n{note}" if note else ""
    draw.rectangle([bx - px(3), by - px(4), bx + px(125), by + px(15 + 4.6 * extra.count("\n"))], fill="white",
                   outline=(120, 120, 120))
    draw.line([bx, by, bx + px(100), by], fill=0, width=3)
    for x in (bx, bx + px(100)):
        draw.line([x, by - 12, x, by + 12], fill=0, width=3)
    try:
        font = ImageFont.load_default(size=px(3))
    except TypeError:
        font = None
    draw.text((bx, by + px(3)), f"This bar is 100 mm: print at 100%, not fit to page.\n"
                                f"Cut along the black line. Keep the {sheet_mm:g} mm square, "
                                f"throw away the hatched paper.{extra}", fill=0, font=font, spacing=px(1.5))
    page.save(path, resolution=dpi)
    return page
