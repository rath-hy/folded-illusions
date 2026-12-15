"""From a photo of a folded calibration sheet, from any angle: where each face is, and which sheet point
every pixel of paper shows.

  1. detect()            markers in the photo; each one's number says which face it's on
  2. fit_homographies()  per face, a homography from the sheet to the photo (RANSAC against misreads)
  3. refine()            per face, align the whole printed pattern to the photo (align_face, ECC),
                         then, for paper that bows, align small patches and fit a thin-plate spline
                         through them (bend). Marker corners are biased by blur by up to a pixel, so
                         they only start the alignment.
  4. assign()            which face each pixel shows, and its sheet point
  recover() runs 2-4, then 3-4 again with each face fitted to only the pixels it won.

seed_from_color() finds faces with no readable marker on a color-coded sheet (layout.code_tint).
face_poses() and calibrate_focal() give each face's place in 3D and the camera's focal length.

Some helpers (fit_warp, apply_warp, the local correlation) follow fold-map/photo_map.py; the project
folders don't share code.
"""
import cv2
import numpy as np

from layout import E1, E2, code_uv, inside, inset, intrinsics, project, px_per_mm, sheet_print as sheet_print_of


# ---------------------------------------------------------------------------------------------------
# Basics


def gray(photo):
    g = photo.mean(-1) if photo.ndim == 3 else photo
    return np.clip(g, 0, 1).astype(np.float32)


def detect(photo, layout, min_perimeter=0.01):
    """Markers in a photo: {id: (4, 2) corners in pixels}, only those the layout puts on a face.
    min_perimeter: the smallest marker to look for, as a share of the photo's larger side (OpenCV's
    default, 0.03, misses small markers in big photos)."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = min_perimeter
    corners, ids, _ = cv2.aruco.ArucoDetector(layout.aruco, params).detectMarkers((gray(photo) * 255).astype(np.uint8))
    if ids is None:
        return {}
    return {int(i): np.asarray(c, float).reshape(4, 2) for i, c in zip(np.ravel(ids), corners)
            if int(i) in layout.markers and layout.marker_face[int(i)] >= 0}


def fit_homographies(markers, layout, tol=0.8):
    """Per face, the homography from sheet mm to photo pixels its markers agree on. A misread marker is
    dropped when it misses by over tol of its own side. The layout already says which face a marker is
    on, so tol only has to catch misreads: real faces bow by several pixels, and a strict tol would
    throw away their rims. Returns {face: dict(H, ids)}."""
    by_face = {}
    for i in markers:
        by_face.setdefault(layout.marker_face[i], []).append(i)
    out = {}
    for f, ids in by_face.items():
        P = np.concatenate([layout.markers[i] for i in ids])
        Q = np.concatenate([markers[i] for i in ids])
        side = np.median([np.linalg.norm(markers[i][1] - markers[i][0]) for i in ids])
        if len(ids) == 1:               # exactly four corners: solve, don't estimate
            H = cv2.getPerspectiveTransform(np.float32(P), np.float32(Q)).astype(float)
        else:
            H, _ = cv2.findHomography(P, Q, cv2.RANSAC, max(1.0, tol * side))
        if H is None:
            continue
        keep = [i for i in ids if np.abs(project(H, layout.markers[i]) - markers[i]).max() < tol * side]
        if not keep:
            continue
        if len(keep) > 1:
            H, _ = cv2.findHomography(np.concatenate([layout.markers[i] for i in keep]),
                                      np.concatenate([markers[i] for i in keep]), 0)
        out[f] = dict(H=H, ids=keep)
    return out


def _local_ncc(a, b, valid, win):
    """Normalized cross-correlation of a and b in a win x win window around each pixel, over valid
    pixels, plus the local spread of b (how much pattern there is to match). The photo a gets a floor on
    its variance: where it's flat but the pattern isn't, they don't match."""
    k = (win, win)
    s = lambda x: cv2.boxFilter(x, -1, k, normalize=False)
    w = s(valid.astype(np.float32))
    a = np.where(valid, a, 0).astype(np.float32)
    b = np.where(valid, b, 0).astype(np.float32)
    n = np.maximum(w, 1)
    ma, mb = s(a) / n, s(b) / n
    cov = s(a * b) / n - ma * mb
    va = s(a * a) / n - ma * ma
    vb = s(b * b) / n - mb * mb
    ncc = cov / np.sqrt(np.maximum(va, 0.02 ** 2) * np.maximum(vb, 1e-8))
    enough = w > 0.5 * win * win
    return np.where(enough, ncc, np.nan), np.where(enough, np.sqrt(np.maximum(vb, 0)), 0)


def _window(layout, f, scale):
    """A correlation window about one cell of face f wide, in pixels at scale px per mm (odd)."""
    return int(np.clip(round((layout.cell_mm[f] or 5.0) * scale), 5, 61)) | 1


def _in_front(H, poly):
    # The face is in front of the camera: a homography maps its points with one sign of w.
    w = (np.c_[poly, np.ones(len(poly))] @ H.T)[:, 2]
    return (w > 0).all() or (w < 0).all()


def _grid_points(poly, H, n=6):
    """Correspondences from an exact homography, for a face fitted without patches."""
    lo, hi = poly.min(0), poly.max(0)
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    P = np.c_[xx.ravel(), yy.ravel()]
    P = P[inside(P, poly)]
    return P, project(H, P)


# ---------------------------------------------------------------------------------------------------
# Warps: a homography, plus a thin-plate spline for paper that isn't flat


def fit_warp(P, Q, smoothing=None, step_mm=0.25, H=None):
    """Sheet points P (mm) -> photo points Q (px): a homography (fitted, or the H given), plus (unless
    smoothing is None) a thin-plate spline through what it misses, frozen past the outermost points
    and stored on a grid. smoothing can be one number per point: larger trusts that point less."""
    if H is None:
        H, _ = cv2.findHomography(P.astype(np.float64), Q.astype(np.float64), 0)
    warp = dict(H=H, grid=None)
    # A spline needs points spread in both directions: on a narrow strip they can all lie on a line.
    spread = np.linalg.svd(P - P.mean(0), compute_uv=False) if len(P) >= 3 else np.zeros(2)
    if smoothing is None or spread[-1] <= 1e-3 * max(spread[0], 1e-9):
        return warp
    from scipy.interpolate import RBFInterpolator
    try:
        spline = RBFInterpolator(P, Q - project(H, P), kernel="thin_plate_spline", smoothing=smoothing, degree=1)
    except np.linalg.LinAlgError:
        return warp
    lo, hi = P.min(0), P.max(0)
    n = np.maximum(np.ceil((hi - lo) / step_mm).astype(int) + 1, 2)
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], n[0]), np.linspace(lo[1], hi[1], n[1]))
    warp.update(lo=lo, hi=hi, grid=spline(np.c_[xx.ravel(), yy.ravel()]).reshape(n[1], n[0], 2))
    return warp


def apply_warp(warp, xy):
    xy = np.atleast_2d(np.asarray(xy, float))
    q = project(warp["H"], xy)
    if warp["grid"] is None:
        return q
    grid = warp["grid"]
    size = np.array(grid.shape[1::-1])
    t = (np.clip(xy, warp["lo"], warp["hi"]) - warp["lo"]) / np.maximum(warp["hi"] - warp["lo"], 1e-9) * (size - 1)
    i = np.minimum(t.astype(int), size - 2)
    f = t - i
    fx, fy = f[:, :1], f[:, 1:]
    return q + ((1 - fy) * ((1 - fx) * grid[i[:, 1], i[:, 0]] + fx * grid[i[:, 1], i[:, 0] + 1])
                + fy * ((1 - fx) * grid[i[:, 1] + 1, i[:, 0]] + fx * grid[i[:, 1] + 1, i[:, 0] + 1]))


def invert_warp(warp, pts, iterations=6):
    """Photo points -> sheet mm, undoing the spline by fixed-point iteration."""
    Hi = np.linalg.inv(warp["H"])
    target = project(Hi, pts)
    if warp["grid"] is None:
        return target
    xy = target.copy()
    for _ in range(iterations):
        xy = xy + target - project(Hi, apply_warp(warp, xy))
    return xy


# ---------------------------------------------------------------------------------------------------
# Aligning a face: the whole printed pattern, not just the markers


def _flatten(g, sheet_print, layout, f, warp, max_px=500, scale=None, allowed=None):
    """The photo flattened onto face f's sheet coordinates through a warp (or homography), with the
    printed pattern at the same scale. Returns dict(R photo, T print, A sheet mm -> flattened pixels,
    sheet points, face: the face's pixels that are in the photo and, if given, in the photo mask
    allowed), or None for a face too small to shrink by its margin."""
    poly = inset(layout.faces[f], 0.3)
    if poly is None:
        return None
    warp = warp if isinstance(warp, dict) else dict(H=warp, grid=None)
    scale = float(np.clip(px_per_mm(warp["H"], poly.mean(0)), 1.0, 12.0)) if scale is None else scale
    lo, hi = poly.min(0), poly.max(0)
    scale = min(scale, max_px / max(hi - lo))
    n = np.maximum(np.ceil((hi - lo) * scale).astype(int), 8)
    A = np.array([[scale, 0, -lo[0] * scale - 0.5], [0, scale, -lo[1] * scale - 0.5], [0, 0, 1]])
    xx, yy = np.meshgrid(lo[0] + (np.arange(n[0]) + 0.5) / scale, lo[1] + (np.arange(n[1]) + 0.5) / scale)
    sheet = np.stack([xx, yy], -1)
    q = apply_warp(warp, sheet.reshape(-1, 2)).reshape(n[1], n[0], 2).astype(np.float32)
    R = cv2.remap(g, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    face = (R >= 0) & inside(sheet.reshape(-1, 2), poly).reshape(R.shape)
    if allowed is not None:
        face &= cv2.remap(allowed.astype(np.float32), q[..., 0], q[..., 1], cv2.INTER_NEAREST, borderValue=0) > 0.5
    T = sheet_print.sample(sheet, px_per_mm=scale, outside=1.0).astype(np.float32)
    return dict(R=np.maximum(R, 0).astype(np.float32), T=T, A=A, sheet=sheet, face=face, poly=poly)


def _agreeing(v, layout, f):
    """Where the flattened photo already roughly matches the print: occluded paper stays out of a fit."""
    ncc, _ = _local_ncc(v["R"], cv2.GaussianBlur(v["T"], (0, 0), 0.8), v["face"], _window(layout, f, v["A"][0, 0]))
    return v["face"] & (np.nan_to_num(ncc, nan=-1) > 0.3)


def _ecc(T, R, mask, motion=cv2.MOTION_HOMOGRAPHY, iterations=100):
    W = np.eye(3, dtype=np.float32) if motion == cv2.MOTION_HOMOGRAPHY else np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(T, R, W, motion, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-6),
                                     mask.astype(np.uint8), 3)
    except cv2.error:
        return None, None
    W = W.astype(float)
    return float(cc), (W if W.shape[0] == 3 else np.r_[W, [[0, 0, 1.0]]])


def _search_shift(g, sheet_print, layout, f, H, radius_mm, allowed, px_mm=3.0, blur_mm=0.7):
    """The best shift (within radius_mm on the sheet) of a rough H: masked correlation of the face's
    allowed pixels with the print around them, tried at every shift. Returns (H shifted, score) or (H, None)."""
    v = _flatten(g, sheet_print, layout, f, H, max_px=400, scale=px_mm, allowed=allowed)
    if v is None or v["face"].sum() < 40:
        return H, None
    s = v["A"][0, 0]
    rows, cols = np.nonzero(v["face"])
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    templ = cv2.GaussianBlur(v["R"], (0, 0), blur_mm * s)[r0:r1, c0:c1]
    m = v["face"][r0:r1, c0:c1].astype(np.float32)
    if templ[m > 0].std() < 0.02:
        return H, None
    pad = int(np.ceil(radius_mm * s))
    lo = v["sheet"][0, 0] - 0.5 / s                         # the flattened grid's corner, in mm
    yy, xx = np.mgrid[r0 - pad:r1 + pad, c0 - pad:c1 + pad]
    around = np.stack([lo[0] + (xx + 0.5) / s, lo[1] + (yy + 0.5) / s], -1)
    image = cv2.GaussianBlur(sheet_print.sample(around, px_per_mm=s, outside=1.0).astype(np.float32), (0, 0), blur_mm * s)
    score = np.nan_to_num(cv2.matchTemplate(image, templ, cv2.TM_CCOEFF_NORMED, mask=m), nan=-1, posinf=-1, neginf=-1)
    dy, dx = np.unravel_index(np.argmax(score), score.shape)
    # The photo at flattened (c0, r0) matches the print at (c0 + dx - pad, r0 + dy - pad): the sheet
    # point H puts there is really shifted by (dx - pad, dy - pad) / s mm.
    t = np.array([dx - pad, dy - pad]) / s
    return H @ np.array([[1, 0, -t[0]], [0, 1, -t[1]], [0, 0, 1.0]]), float(score[dy, dx])


def _motion(face, scale, blur):
    """The kind of fit the visible part can support. A sliver can't pin down a homography (across it,
    nothing constrains the fit and it runs off): shifts while blurred, then a rotation, an affine map
    once it's 10 mm wide both ways, and a homography from 15 mm."""
    if blur >= 1.0:
        return cv2.MOTION_TRANSLATION
    rows, cols = np.nonzero(face)
    narrow_mm = 3.46 * np.sqrt(max(np.linalg.eigvalsh(np.cov(np.c_[cols, rows].T))[0], 0)) / scale
    if narrow_mm < 10:
        return cv2.MOTION_EUCLIDEAN
    return cv2.MOTION_AFFINE if narrow_mm < 15 else cv2.MOTION_HOMOGRAPHY


def align_face(g, sheet_print, layout, f, H, seeds=None, allowed=None, search_mm=0.0, min_cc=0.6, max_px=500):
    """Align face f's whole printed pattern to the photo with ECC (enhanced correlation coefficient,
    which ignores a face being lighter or darker), starting from H. Two kinds of start:

      seeds   sheet points of the markers that were read. H is good near them even if it came from one
              small marker, so the fit grows out: within 1.5 cells of them, then 3, then the whole face,
              over pixels that already roughly match the print. Always a homography.
      search  (search_mm > 0, a rough start several mm off, e.g. from the color code) first the best
              shift within search_mm, tried exhaustively; then ECC coarse to fine, blurred first,
              with the kind of fit set by the visible part's shape (_motion).

    allowed: a photo mask the face is fitted to (its own pixels, or the ones no face has claimed).
    Returns (H, correlation), or (H unchanged, None) if no stage succeeded."""
    cell = layout.cell_mm[f] or 5.0
    if search_mm:
        H, found = _search_shift(g, sheet_print, layout, f, H, search_mm, allowed)
        if found is None:
            return H, None
        stages = [(np.inf, b) for b in (1.0, 0.5, 0.0)]
    else:
        stages = [(r, 0.0) for r in (1.5 * cell, 3 * cell, np.inf)]
    seeds = None if seeds is None else np.atleast_2d(seeds)
    best = None
    for radius, blur in stages:
        v = _flatten(g, sheet_print, layout, f, H, max_px, allowed=allowed)
        if v is None:
            return H, None
        mask = _agreeing(v, layout, f) if seeds is not None else v["face"]
        if seeds is not None and np.isfinite(radius):
            mask &= np.min(np.linalg.norm(v["sheet"][:, :, None] - seeds[None, None], axis=-1), axis=-1) < radius
        if mask.sum() < 60:
            continue
        T, R, s = v["T"], v["R"], v["A"][0, 0]
        if blur:
            T, R = cv2.GaussianBlur(T, (0, 0), blur * s), cv2.GaussianBlur(R, (0, 0), blur * s)
        cc, W = _ecc(T, R, mask, _motion(mask, s, blur) if seeds is None else cv2.MOTION_HOMOGRAPHY)
        if cc is None or cc < min_cc:
            continue
        H2 = H @ np.linalg.inv(v["A"]) @ W @ v["A"]
        if np.isfinite(H2).all() and _in_front(H2, layout.faces[f]):
            H, best = H2, cc
    return H, best


def bend(g, sheet_print, layout, f, warp, allowed=None, smoothing=1.0, min_patches=6, max_px=700):
    """For paper that isn't quite flat: small ECC alignments (shifts) over patches of the face, each
    saying where its patch center really is, and a thin-plate spline through them on top of warp's
    homography. In rounds of shrinking patches (about 2, 1, then 1/2 a cell), each looking through the
    last round's warp. Patches that lock onto the wrong spot of a repeating pattern are dropped.
    Returns (warp, P, Q) or None if too few patches aligned."""
    cell = layout.cell_mm[f] or 5.0
    H, out = warp["H"], None
    for patch_mm in (max(2 * cell, 8.0), max(cell, 6.0), max(cell / 2, 4.0)):
        v = _flatten(g, sheet_print, layout, f, warp, max_px, allowed=allowed)
        if v is None:
            break
        half = int(round(patch_mm * v["A"][0, 0] / 2))
        if half < 6:
            break                                       # patches only get smaller from here
        agree, Ainv = _agreeing(v, layout, f), np.linalg.inv(v["A"])
        P, Q = [], []
        for cy in range(half, v["R"].shape[0] - half + 1, half):
            for cx in range(half, v["R"].shape[1] - half + 1, half):
                win = (slice(cy - half, cy + half), slice(cx - half, cx + half))
                m = agree[win]
                if m.mean() < 0.6 or v["T"][win][m].std() < 0.15:
                    continue
                cc, W = _ecc(v["T"][win], v["R"][win], m, cv2.MOTION_TRANSLATION, 50)
                if cc is None or cc < 0.7 or np.hypot(*W[:2, 2]) > 0.5 * half:
                    continue
                c = np.array([cx - 0.5, cy - 0.5])          # the window's center, in flattened pixels
                P.append(project(Ainv, [c])[0])
                Q.append(apply_warp(warp, project(Ainv, [c + W[:2, 2]]))[0])
        if len(P) < min_patches:
            continue                                    # too few this size: try smaller patches
        P, Q = np.array(P), np.array(Q)
        for _ in range(2):                              # drop what a stiff spline through all misses
            miss = np.linalg.norm(apply_warp(fit_warp(P, Q, 100.0 * len(P), H=H), P) - Q, axis=1)
            keep = miss < max(0.75, 3 * np.median(miss))
            if keep.all() or keep.sum() < min_patches:
                break
            P, Q = P[keep], Q[keep]
        warp, out = fit_warp(P, Q, smoothing, H=H), (P, Q)
    return None if out is None else (warp,) + out


def _alignment(g, sheet_print, layout, f, warp, allowed=None):
    """How well a warp lines the face's print up with the photo: the mean local correlation over the
    face's pixels where the print has detail. Used to choose between candidate warps."""
    v = _flatten(g, sheet_print, layout, f, warp, max_px=400, allowed=allowed)
    if v is None or v["face"].sum() < 100:
        return -np.inf
    ncc, spread = _local_ncc(v["R"], cv2.GaussianBlur(v["T"], (0, 0), 0.8), v["face"], _window(layout, f, v["A"][0, 0]))
    judged = v["face"] & (spread > 0.08) & np.isfinite(ncc)
    return float(ncc[judged].mean()) if judged.sum() >= 100 else -np.inf


def refine(photo, markers, layout, fits, sheet_print, ecc=True, bent=True, marker_smoothing=30.0, label=None):
    """Adds a warp to every fitted face, the best of up to three candidates by how well each lines the
    print up with the photo (_alignment):

      the ECC homography      the whole printed pattern, one plane: best for a flat face
      a marker spline         a homography plus a thin-plate spline through the marker corners: with a
                              marker in every cell they're dense enough to follow a bow
      bending (if bent)       patches aligned with ECC and a spline through them, starting from the
                              better of the two

    Also adds P, Q: sheet and photo points the chosen warp agrees with. label: the face of each pixel
    from a first pass of assign(); with it, each face is fitted to only its own pixels, starting from
    the first pass's ECC homography."""
    g = gray(photo)
    for f, fit in fits.items():
        H_markers = fit.setdefault("H_markers", fit["H"])
        H, cc = fit.get("H_ecc", H_markers), None
        owned = None if label is None else label == f
        Pm = np.concatenate([layout.markers[i] for i in fit["ids"]])
        Qm = np.concatenate([markers[i] for i in fit["ids"]])
        if ecc:
            seeds = np.array([layout.markers[i].mean(0) for i in fit["ids"]])
            H, cc = align_face(g, sheet_print, layout, f, H, seeds=seeds, allowed=owned)
        candidates = [(dict(H=H, grid=None),) + _grid_points(layout.faces[f], H)]
        if len(fit["ids"]) >= 4:
            candidates.append((fit_warp(Pm, Qm, marker_smoothing), Pm, Qm))
        scores = [_alignment(g, sheet_print, layout, f, c[0], owned) for c in candidates]
        if bent and cc is not None:
            b = bend(g, sheet_print, layout, f, candidates[int(np.argmax(scores))][0], allowed=owned)
            if b is not None:
                candidates.append(b)
                scores.append(_alignment(g, sheet_print, layout, f, b[0], owned))
        k = int(np.argmax(scores))
        warp, P, Q = candidates[k]
        fit.update(H=warp["H"], H_ecc=H, warp=warp, P=P, Q=Q, ecc=cc, chosen=("ecc", "markers", "patches")[k])
    return fits


# ---------------------------------------------------------------------------------------------------
# Which face each pixel shows


def _outline(warp, poly, samples=40):
    t = np.linspace(0, 1, samples, endpoint=False)[:, None]
    return apply_warp(warp, np.concatenate([a + t * (b - a) for a, b in zip(poly, np.roll(poly, -1, 0))]))


def _claim(g, layout, f, fit, sheet_print):
    """The pixels face f could show, with their sheet points and how well the print matches there.
    A face covers its outline mapped into the photo, but only near where its pattern matched (which
    keeps it off the backdrop) or on plain paper as bright as the print predicts that connects to
    matched pixels (its margins and tips). Returns a dict, or None if it doesn't show."""
    warp, poly = fit["warp"], layout.faces[f]
    if not _in_front(warp["H"], poly):
        return None
    out = _outline(warp, poly)
    if not np.isfinite(out).all():
        return None
    Hh, Ww = g.shape
    x0, y0 = np.maximum(np.floor(out.min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(out.max(0)).astype(int) + 2, [Ww, Hh])
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.round((out - [x0, y0]) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    rows, cols = np.nonzero(mask)
    xy = invert_warp(warp, np.c_[cols + x0, rows + y0].astype(float))
    on = inside(xy, poly, eps=1e-6)
    mask[rows[~on], cols[~on]] = 0
    mask = mask > 0
    sheet = np.full(mask.shape + (2,), np.nan)
    sheet[rows[on], cols[on]] = xy[on]
    scale = px_per_mm(warp["H"], poly.mean(0))
    pred = cv2.GaussianBlur(np.nan_to_num(sheet_print.sample(sheet, px_per_mm=scale, outside=0.5), nan=0.5).astype(np.float32), (0, 0), 0.8)
    win = _window(layout, f, scale)
    gc = g[y0:y1, x0:x1]
    ncc, spread = _local_ncc(gc, pred, mask, win)
    ncc = np.where(spread > 0.08, ncc, np.nan)          # NaN: too plain to judge
    matched = np.nan_to_num(ncc, nan=-1) > 0.4
    near = cv2.dilate(matched.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win))) > 0
    white, black = matched & (pred > 0.85), matched & (pred < 0.15)
    if white.sum() > 20:
        hi = float(np.median(gc[white]))
        lo = float(np.median(gc[black])) if black.sum() > 20 else 0.1 * hi
        plain = mask & ~np.isfinite(ncc) & (np.abs(gc - (lo + (hi - lo) * pred)) < 0.12 * hi)
        n, comp = cv2.connectedComponents((near | plain).astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[np.unique(comp[matched])] = True
        keep[0] = False
        near = keep[comp]
    return dict(box=(x0, y0, x1, y1), mask=mask & near, outline=mask, sheet=sheet, ncc=ncc)


def _front_faces(claims, fits):
    """For every pair of faces whose claims overlap, which one is in front. Paper doesn't pass through
    paper, so one face is in front over the whole overlap: the one whose pattern matches better there."""
    wins = {}
    faces = list(claims)
    for i, a in enumerate(faces):
        for b in faces[i + 1:]:
            A, B = claims[a], claims[b]
            x0, y0 = max(A["box"][0], B["box"][0]), max(A["box"][1], B["box"][1])
            x1, y1 = min(A["box"][2], B["box"][2]), min(A["box"][3], B["box"][3])
            if x1 <= x0 or y1 <= y0:
                continue
            cut = lambda C, key: C[key][y0 - C["box"][1]:y1 - C["box"][1], x0 - C["box"][0]:x1 - C["box"][0]]
            both = cut(A, "mask") & cut(B, "mask")
            if not both.any():
                continue
            d = (cut(A, "ncc") - cut(B, "ncc"))[both]
            d = d[np.isfinite(d)]
            wins[(a, b)] = d.mean() > 0 if len(d) else len(fits[a]["ids"]) >= len(fits[b]["ids"])
            wins[(b, a)] = not wins[(a, b)]
    return wins


def assign(photo, layout, fits, sheet_print, reject_ncc=0.2):
    """Which face each pixel shows, and the sheet point. Returns (label (H, W) face or -1, sheet_mm
    (H, W, 2), match (H, W): how well the print matches there, NaN where too plain to say). Where claims
    overlap, the face in front over the overlap takes it. Pixels whose pattern clearly isn't their
    face's (under reject_ncc: unmapped paper lies on top) are left out; raising it turns wrongly mapped
    paper into missing paper."""
    g = gray(photo)
    claims = {f: c for f, fit in fits.items() if "warp" in fit for c in [_claim(g, layout, f, fit, sheet_print)] if c}
    wins = _front_faces(claims, fits)
    label = np.full(g.shape, -1)
    match = np.full(g.shape, np.nan)
    sheet_mm = np.full(g.shape + (2,), np.nan)
    for f, C in claims.items():
        x0, y0, x1, y1 = C["box"]
        cur = label[y0:y1, x0:x1]
        take = C["mask"].copy()
        for o in np.unique(cur[take & (cur >= 0)]):
            if not wins.get((f, o), False):
                take &= cur != o
        cur[take] = f
        match[y0:y1, x0:x1][take] = C["ncc"][take]
        sheet_mm[y0:y1, x0:x1][take] = C["sheet"][take]
    bad = cv2.morphologyEx((np.nan_to_num(match, nan=1.0) < reject_ncc).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    label[bad], sheet_mm[bad], match[bad] = -1, np.nan, np.nan
    return label, sheet_mm, match


# ---------------------------------------------------------------------------------------------------
# All together


def recover(photo, layout, sheet_print=None, ecc=True, bent=True, min_markers=1, passes=2):
    """Markers, per-face maps, and the dense map for one photo. Returns a dict with markers, faces
    ({face: dict(H, ids, warp, P, Q)}), label, sheet_mm and match.

    passes: with 2, the faces are fitted, the pixels shared out among them, and then each face is
    fitted again to only the pixels it won. Where layers overlap (a flat crane), the first fit can be
    pulled by paper on top that looks enough like the face's own print."""
    sheet_print = sheet_print_of(layout) if sheet_print is None else sheet_print
    markers = detect(photo, layout)
    fits = {f: v for f, v in fit_homographies(markers, layout).items() if len(v["ids"]) >= min_markers}
    label = None
    for _ in range(passes):
        fits = refine(photo, markers, layout, fits, sheet_print, ecc=ecc, bent=bent, label=label)
        label, sheet_mm, match = assign(photo, layout, fits, sheet_print)
    return dict(markers=markers, faces=fits, label=label, sheet_mm=sheet_mm, match=match)


# ---------------------------------------------------------------------------------------------------
# The color code: a rough sheet position for every pixel of white paper, so a face with no readable
# marker can still get a starting point for ECC. See layout.code_tint.


def _chroma(photo):
    """Chromaticity along the code's two directions: 3 rgb / (r + g + b) - 1, on E1 and E2. Brightness
    cancels out."""
    c = 3 * photo / np.maximum(photo.sum(-1, keepdims=True), 1e-6) - 1
    return np.stack([c @ E1, c @ E2], -1)


def calibrate_color(photo, result, layout, sheet_print, max_points=20000, seed=0):
    """How the camera saw the code, from white paper whose sheet point is already known: an affine map
    from the code as printed to the chromaticity seen (absorbing white balance, colored light, the
    printer's colors), or the code as printed if that fits better (few faces found can span too little
    of the code to fit). Returns (A (2, 3), median residual in u/v units)."""
    rows, cols = np.nonzero((result["label"] >= 0) & np.isfinite(result["sheet_mm"][..., 0]) & (gray(photo) > 0.15))
    if len(rows) < 200:
        raise ValueError("too little paper found by its markers to calibrate the color code")
    pick = np.random.default_rng(seed).permutation(len(rows))[:max_points]
    rows, cols = rows[pick], cols[pick]
    xy = result["sheet_mm"][rows, cols]
    white = np.nan_to_num(sheet_print.sample(xy), nan=0) > 0.85
    X = np.c_[layout.color_code * code_uv(layout, xy[white]), np.ones(white.sum())]
    seen = _chroma(cv2.GaussianBlur(photo, (0, 0), 1.0))[rows[white], cols[white]]

    def residual(A):
        M = A[:, :2]
        if abs(np.linalg.det(M)) < 1e-6:
            return np.inf
        return float(np.median(np.linalg.norm((seen - X @ A.T) @ np.linalg.inv(M).T, axis=1)) / layout.color_code)

    candidates = (np.linalg.lstsq(X, seen, rcond=None)[0].T, np.c_[np.eye(2), np.zeros(2)])
    return min(((A, residual(A)) for A in candidates), key=lambda t: t[1])


def printed_texture(photo, win=15, min_std=0.06):
    """Where the photo has the print's kind of local contrast. A plain or smoothly shaded backdrop
    doesn't, and its colors would otherwise decode into plausible places."""
    g = gray(photo)
    m = cv2.boxFilter(g, -1, (win, win))
    return np.sqrt(np.maximum(cv2.boxFilter(g * g, -1, (win, win)) - m * m, 0)) > min_std


def decode_color(photo, layout, A, mask, smooth_px=7):
    """Sheet points (mm) of the pixels in mask, read from the color code: chromaticity averaged over
    nearby white paper in mask, mapped back through the calibration A. NaN where there's too little."""
    g = gray(photo)
    light = mask & (g > 0.5 * np.percentile(g[mask], 95)) if mask.any() else mask
    ch = _chroma(photo)
    k = (smooth_px, smooth_px)
    w = cv2.boxFilter(light.astype(np.float32), -1, k, normalize=False)
    ch = np.stack([cv2.boxFilter(np.where(light, ch[..., i], 0).astype(np.float32), -1, k, normalize=False) for i in (0, 1)], -1)
    uv = (ch / np.maximum(w, 1)[..., None] - A[:, 2]) @ np.linalg.inv(A[:, :2]).T / layout.color_code
    ok = mask & (w >= 0.3 * smooth_px ** 2) & (np.abs(uv) <= 1.05).all(-1)
    return np.where(ok[..., None], (uv + 1) / 2 * [layout.width_mm, layout.height_mm], np.nan)


def _face_raster(layout, px_mm=2):
    out = np.full((int(round(layout.height_mm * px_mm)), int(round(layout.width_mm * px_mm))), -1, np.int32)
    for f, P in enumerate(layout.faces):
        cv2.fillPoly(out, [np.round((P * px_mm - 0.5) * 16).astype(np.int32)], f, cv2.LINE_8, 4)
    return out, px_mm


def seed_from_color(photo, result, layout, sheet_print, min_px=120, min_cc=0.7, min_match=0.5, smooth_px=7,
                    rounds=2, max_residual_mm=15.0, search_mm=10.0):
    """Faces with no readable marker, found from the color code. Unclaimed paper with the print's
    texture is decoded to rough sheet points; each face with enough of them gets a rough affine map
    (RANSAC), then align_face searches nearby and refines it, and it's kept only if its printed pattern
    then really matches. Needs a color-coded layout and some faces already found by their markers (to
    calibrate the color). Adds the faces to result["faces"] (seeded=True) and redoes the dense map.
    Returns the faces added."""
    if not layout.color_code:
        raise ValueError("this layout has no color code")
    g = gray(photo)
    raster, rpx = _face_raster(layout)
    added = []
    for _ in range(rounds):
        A, resid = calibrate_color(photo, result, layout, sheet_print)
        if resid * layout.sheet_mm / 2 > max_residual_mm:
            break                                       # the colors can't be trusted in this photo
        unclaimed = (result["label"] < 0) | (np.nan_to_num(result["match"], nan=1.0) < 0.4)
        decoded = decode_color(photo, layout, A, unclaimed & printed_texture(photo), smooth_px)
        rows, cols = np.nonzero(np.isfinite(decoded[..., 0]))
        xy = decoded[rows, cols]
        ri = np.clip(np.floor(xy * rpx).astype(int), 0, [raster.shape[1] - 1, raster.shape[0] - 1])
        face = raster[ri[:, 1], ri[:, 0]]
        new = []
        for f in np.unique(face[face >= 0]):
            k = face == f
            if f in result["faces"] or k.sum() < min_px:
                continue
            src = np.c_[cols[k], rows[k]].astype(np.float32)          # photo
            M, inl = cv2.estimateAffine2D(xy[k].astype(np.float32), src,
                                          ransacReprojThreshold=max(3.0, 0.02 * np.ptp(src, 0).max()))
            if M is None or inl.sum() < min_px // 2:
                continue
            H, cc = align_face(g, sheet_print, layout, f, np.r_[M, [[0, 0, 1.0]]], allowed=unclaimed,
                               search_mm=search_mm, min_cc=0.0)
            if cc is None or cc < min_cc:
                continue
            # Keep it only if its print then matches the unclaimed pixels it covers (local correlation,
            # so a smooth gradient in the backdrop can't pass for a pattern).
            C = _claim(g, layout, f, dict(warp=dict(H=H, grid=None)), sheet_print)
            if C is None:
                continue
            x0, y0, x1, y1 = C["box"]
            judged = C["outline"] & unclaimed[y0:y1, x0:x1] & np.isfinite(C["ncc"])
            m = float(C["ncc"][judged].mean()) if judged.sum() >= 60 else -1.0
            if m < min_match:
                continue
            P, Q = _grid_points(layout.faces[f], H)
            result["faces"][f] = dict(H=H, ids=[], warp=dict(H=H, grid=None), P=P, Q=Q, ecc=cc, seeded=True, match=m)
            new.append(int(f))
        if not new:
            break
        added += new
        result["label"], result["sheet_mm"], result["match"] = assign(photo, layout, result["faces"], sheet_print)
    return added


# ---------------------------------------------------------------------------------------------------
# 3D: poses and focal length


def exif_focal_35mm(path):
    """The lens's 35 mm equivalent focal length from a photo's EXIF, or None."""
    from PIL import Image
    with Image.open(path) as im:
        v = im.getexif().get_ifd(0x8769).get(41989)
    return float(v) if v else None


def face_poses(result, K):
    """Each face's rotation and translation (camera from sheet mm, z = 0 on the face), by planar PnP
    over all its points. Returns {face: (R, t)}."""
    out = {}
    for f, fit in result["faces"].items():
        P = np.c_[fit["P"], np.zeros(len(fit["P"]))].astype(np.float64)
        Q = fit["Q"].astype(np.float64)
        if len(P) < 4:
            continue
        ok, rvec, tvec = cv2.solvePnP(P, Q, K, None, flags=cv2.SOLVEPNP_IPPE)
        if ok and len(P) >= 6:
            ok, rvec, tvec = cv2.solvePnP(P, Q, K, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
        if ok:
            out[f] = (cv2.Rodrigues(rvec)[0], tvec.ravel())
    return out


def calibrate_focal(result, shape, guess_35mm=26.0, min_points=12):
    """The focal length (35 mm equivalent) from one photo, treating every face as a view of a flat
    calibration target. Needs two or more faces at clearly different angles; a flat fold can't tell.
    Returns (focal_35mm, K, rms px) or raises."""
    obj = [np.c_[fit["P"], np.zeros(len(fit["P"]))].astype(np.float32) for fit in result["faces"].values() if len(fit["P"]) >= min_points]
    img = [fit["Q"].astype(np.float32) for fit in result["faces"].values() if len(fit["P"]) >= min_points]
    if len(obj) < 2:
        raise ValueError("need at least two faces with enough points")
    H, W = shape[:2]
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    rms, K, _, rvecs, _ = cv2.calibrateCamera(obj, img, (W, H), intrinsics(guess_35mm, (W, H)), None, flags=flags)
    normals = [cv2.Rodrigues(r)[0][:, 2] for r in rvecs]
    spread = max(np.degrees(np.arccos(np.clip(abs(a @ b), 0, 1))) for i, a in enumerate(normals) for b in normals[i + 1:])
    if spread < 15:
        raise ValueError(f"the faces are within {spread:.0f} degrees of each other: the focal length can't be told")
    return float(K[0, 0] / np.hypot(W, H) * np.hypot(36, 24)), K, float(rms)
