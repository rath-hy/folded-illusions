"""Putting a picture on folded paper, seen from where a photo was taken.

The photo of the folded calibration sheet says, for every pixel of paper, which sheet point it shows
(recover.py). So for every visible sheet point, print the picture's color at the place that point
lands in the photo. Fold the print the same way, look from the same spot, and the picture appears,
as if the paper weren't there.

  project_picture()   the sheet to print, with bleed past each visible area's edge
  merge_prints()      one print from several viewpoints, a picture each
  number_sheets()     each sheet's number on its back, to match picture units to calibration units
  predicted_view()    the photo repainted from that sheet: what you should see
  fill_seams()        give the thin unassigned seams to the nearest face (for renders)
  assembly_guide()    the photo with each face labeled by its sheet's number
  compare_folds()     how much two folds of the same sheet differ, seen from one spot
  save_print()        a US Letter PDF, each sheet centered in a cut line
"""
import cv2
import numpy as np

from layout import inside
from recover import apply_warp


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
    """Where the picture sits in the photo: upright, centered on the recovered paper, sized to its
    extent (ignoring its outer 5% each way). "cover" fills that box (cropping the picture), "contain" shows all of it. Returns (left, top, photo
    pixels per picture pixel)."""
    rows, cols = np.nonzero(result["label"] >= 0)
    if not len(rows):
        raise ValueError("no paper was recovered in the photo")
    # Centered on where the paper is (its centroid), sized to the box holding the middle 90% of it
    # each way, so a long thin flap (a crane's wing) doesn't pull the picture off the main body.
    xy = np.c_[cols, rows].astype(float)
    c = xy.mean(0)
    half = np.maximum(c - np.percentile(xy, 5, axis=0), np.percentile(xy, 95, axis=0) - c) * (1 + margin)
    ph, pw = picture.shape[:2]
    scale = (max if fit == "cover" else min)(2 * half[0] / pw, 2 * half[1] / ph)
    return c[0] - pw * scale / 2, c[1] - ph * scale / 2, scale


def project_picture(picture, result, layout, frame=None, dpi=300, bleed_mm=3.0, min_piece_mm2=2.0):
    """The sheet to print. Every sheet point visible in the photo gets the picture's color where it
    lands; the rest of a visible face within bleed_mm of where it's seen gets its color too (from that
    face's map, extended), so a fold that's a little off shows color, not white. Color never leaves a
    face's own polygon (bleed_mm=0: only what the photo shows). Colors are the
    picture's as they are: no compensation for each face's lighting. Returns (sheet: the layout's canvas, every
    sheet's front and back, at dpi (H, W, 3); printed; visible: the face each visible canvas point shows
    or -1; frame). save_print lays it out on pages to print."""
    frame = picture_frame(picture, result) if frame is None else frame
    left, top, scale = frame
    side = int(round(layout.sheet_mm * dpi / 25.4))            # pixels across one side of one sheet
    px_mm = side / layout.sheet_mm
    R, Rw = side * layout.sheets, 2 * side
    mm = (np.arange(max(R, Rw)) + 0.5) / px_mm
    Hh, Ww = result["label"].shape
    visible = np.full((R, Rw), -1, np.int32)
    for f, fit in result["faces"].items():
        poly = layout.faces[f]
        lo, hi = np.floor(poly.min(0) * px_mm).astype(int), np.ceil(poly.max(0) * px_mm).astype(int)
        xs, ys = np.arange(max(lo[0], 0), min(hi[0] + 1, Rw)), np.arange(max(lo[1], 0), min(hi[1] + 1, R))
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
        px_mm2 = 1 / px_mm ** 2
        for f in np.unique(visible[visible >= 0]):
            n, comp, st, _ = cv2.connectedComponentsWithStats((visible == f).astype(np.uint8), connectivity=8)
            small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] * px_mm2 < min_piece_mm2)
            small = small[small > 0]
            if len(small):
                visible[np.isin(comp, small)] = -1
    # Bleed: the rest of a visible face, within bleed_mm of where it's seen, takes its color too. Only
    # inside that face's own polygon: never across a crease or a cut line, onto a tab, or off the sheet.
    face = visible.copy()
    if bleed_mm > 0:
        for f in np.unique(visible[visible >= 0]):
            poly = layout.faces[f]
            lo = np.maximum(np.floor(poly.min(0) * px_mm).astype(int) - 1, 0)
            hi = np.minimum(np.ceil(poly.max(0) * px_mm).astype(int) + 2, [Rw, R])
            own = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
            pts = np.round((poly * px_mm - 0.5 - lo) * 16).astype(np.int32)
            cv2.fillPoly(own, [pts], 1, cv2.LINE_8, 4)
            box = face[lo[1]:hi[1], lo[0]:hi[0]]
            seen = visible[lo[1]:hi[1], lo[0]:hi[0]] == f
            dist = cv2.distanceTransform((~seen).astype(np.uint8), cv2.DIST_L2, 5)
            box[(own > 0) & (box < 0) & (dist <= bleed_mm * px_mm)] = f
    mx, my = np.full((R, Rw), -1, np.float32), np.full((R, Rw), -1, np.float32)
    for f in np.unique(face[face >= 0]):
        rows, cols = np.nonzero(face == f)
        q = apply_warp(result["faces"][f]["warp"], np.c_[mm[cols], mm[rows]])
        mx[rows, cols] = (q[:, 0] - left) / scale - 0.5
        my[rows, cols] = (q[:, 1] - top) / scale - 0.5
    colors = cv2.remap(picture.astype(np.float32), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    sheet = np.ones((R, Rw, 3), np.float32)
    printed = face >= 0
    sheet[printed] = np.clip(colors[printed], 0, 1)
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


def predicted_view(photo, sheet, result, layout):
    """The photo with its recovered paper repainted from the printed sheet, folded by the recovered
    map: where the picture lands seen from the camera's spot (flat colors, the photo's lighting left
    out)."""
    out = photo.copy()
    s = sheet.shape[0] / layout.height_mm
    m = result["label"] >= 0
    xy = np.where(m[..., None], result["sheet_mm"] * s - 0.5, -1).astype(np.float32)   # the photo's grid (remap's
    painted = cv2.remap(sheet.astype(np.float32), xy[..., 0], xy[..., 1], cv2.INTER_LINEAR,  # size limit is per side)
                        borderMode=cv2.BORDER_REPLICATE)[m]
    out[m] = painted
    return np.clip(out, 0, 1)


def fill_seams(photo, result, max_px=15, paper_level=0.45):
    """The result with the thin unassigned paper between faces (seams, a face's ragged edge) given to
    the nearest face, its map extended there: what the print's bleed covers on real paper. Paper is
    told from background by brightness (paper_level), so this suits a dark background; on a light one
    it still only reaches max_px from a mapped face. For renders, not for the print."""
    label = result["label"].copy()
    paper = cv2.morphologyEx((photo.mean(-1) > paper_level).astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((9, 9), np.uint8)) > 0
    if not (label >= 0).any():
        return result
    dist, nearest = cv2.distanceTransformWithLabels((label < 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
    values = np.zeros(nearest.max() + 1, np.int64)
    values[nearest[label >= 0]] = label[label >= 0]
    fill = (label < 0) & paper & (dist <= max_px)
    label[fill] = values[nearest[fill]]
    sheet_mm = result["sheet_mm"].copy()
    for f in np.unique(label[fill]):
        r, c = np.nonzero(fill & (label == f))
        rr, cc = np.nonzero(result["label"] == f)
        if len(rr) < 4:
            continue
        k = np.linspace(0, len(rr) - 1, min(len(rr), 4000)).astype(int)
        H, _ = cv2.findHomography(np.c_[cc[k], rr[k]].astype(np.float32), result["sheet_mm"][rr[k], cc[k]].astype(np.float32))
        if H is not None:
            sheet_mm[r, c] = cv2.perspectiveTransform(np.c_[c, r].astype(np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
    return dict(result, label=label, sheet_mm=sheet_mm)


def merge_prints(projections, results):
    """One print from several viewpoints' project_picture outputs (a picture per photo of the same
    folded model). Each canvas pixel comes from the view that prints it; where two do (a face seen
    from both, or one's bleed over the other's face), from the view that sees its own face there, then
    the view whose photo shows that face larger. Returns (sheet, owner: the view index per canvas
    pixel, -1 for unprinted)."""
    owner = np.full(projections[0][1].shape, -1, np.int16)
    best = np.full(owner.shape, -1.0)
    for k, ((_, printed, visible, _), res) in enumerate(zip(projections, results)):
        lut = np.zeros(int(max(visible.max(), max(res["faces"], default=-1))) + 2)   # face + 1 -> px in photo
        for f in res["faces"]:
            lut[f + 1] = (res["label"] == f).sum()
        score = np.where(visible >= 0, 1e12, 0) + lut[visible + 1]
        win = printed & (score > best)
        owner[win], best[win] = k, score[win]
    sheet = np.ones_like(projections[0][0])
    for k, (s, *_rest) in enumerate(projections):
        sheet[owner == k] = s[owner == k]
    return sheet, owner


def number_sheets(sheet, printed, layout, shade=0.55):
    """Each sheet's number, large and gray, on its back (the inside of most models), away from
    anything printed there, so the picture units can be matched to the calibration units."""
    side = sheet.shape[1] // 2
    for j in range(layout.sheets):
        tile = sheet[j * side:(j + 1) * side, side:]
        keep = printed[j * side:(j + 1) * side, side:]
        mark = np.full(tile.shape, 255, np.uint8)
        text, scale = str(j + 1), side / 220
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, int(scale * 3))
        g = int(255 * shade)
        cv2.putText(mark, text, ((side - tw) // 2, (side + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (g, g, g),
                    int(scale * 3), cv2.LINE_AA)
        tile[~keep] = mark[~keep] / 255.0
    return sheet


def fold_lines(sheet, printed, layout, shade=0.6, width_mm=0.3):
    """Every face's outline (the creases and the cut line), thin and gray, wherever nothing is printed:
    the lines to cut, score and fold the picture print by. Off the picture, so they never show in it."""
    px_mm = sheet.shape[1] / 2 / layout.sheet_mm
    lines = np.zeros(sheet.shape[:2], np.uint8)
    shift = 4
    to_px = lambda q: np.round((np.asarray(q) * px_mm - 0.5) * (1 << shift)).astype(np.int32)
    tab = np.zeros(sheet.shape[:2], np.uint8)
    for t in layout.tabs:                         # glue tabs: light gray, as on the calibration sheet
        cv2.fillPoly(tab, [to_px(t)], 1, cv2.LINE_8, shift)
    fill = (tab > 0) & ~printed
    sheet[fill] = np.minimum(sheet[fill], 0.88)
    for f in list(layout.faces) + list(layout.tabs):
        cv2.polylines(lines, [to_px(f)], True, 1, max(1, round(width_mm * px_mm)), cv2.LINE_AA, shift)
    draw = (lines > 0) & ~printed
    sheet[draw] = np.minimum(sheet[draw], shade)
    return sheet


def assembly_guide(photo, result, layout, min_px=500):
    """The photo with each recovered face labeled by its sheet's number: where each picture unit goes."""
    out = (np.clip(photo, 0, 1) * 255).astype(np.uint8).copy()
    lw = max(2, round(max(photo.shape[:2]) / 1000))
    for f in result["faces"]:
        m = (result["label"] == f).astype(np.uint8)
        if m.sum() < min_px:
            continue
        d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        r, c = np.unravel_index(d.argmax(), d.shape)
        text = str(layout.sheet_of(f) + 1)
        scale = float(np.clip(d.max() / 30, 0.8, 3.0)) * lw / 3
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, lw * 2)
        org = (int(c - tw // 2), int(r + th // 2))
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), lw * 2 + 6, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (220, 30, 30), lw * 2, cv2.LINE_AA)
    return out.astype(np.float32) / 255


def compare_folds(result_a, result_b, layout, step_mm=1.0, remove_camera=False):
    """How differently two folds of the same sheet put the paper, photographed from the same spot
    (a tripod): for every sheet point visible in both, the distance in pixels between where each
    fold puts it. remove_camera: first take out the best single homography between the two, which
    absorbs a small camera shift between the photos (and also any shift of the whole model).
    Returns dict(per_face {face: (median, 90th percentile, points)}, median, p90, max, error)."""
    xx, yy = np.meshgrid(np.arange(0.5, layout.width_mm, step_mm), np.arange(0.5, layout.height_mm, step_mm))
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


def save_print(sheet, path, layout, dpi=300):
    """The sheet to print (project_picture's canvas) as a US Letter PDF, every sheet's front and back
    (layout.print_pages). Print at 100%, double-sided, flipping on the long edge."""
    from layout import print_pages
    return print_pages(sheet, layout, path, dpi)
