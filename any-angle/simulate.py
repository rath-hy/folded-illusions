"""Simulated photos of folded paper, from any angle, with the true sheet point behind every pixel.

A folded model here is a set of flat faces in 3D: each face is a convex polygon of the printed sheet
(in mm, as in layout.py) and a rigid map from the sheet into space. Three ways to make one:

  cube_corner()       the three faces of Kasahara's seamless cube that meet at the sheet's center
  zigzag()            parallel creases folded alternately, like a staircase or a fan
  from_flat_folder()  any flat-folded model from Flat-Folder, layers stacked a little apart

photograph() renders one with a pinhole camera, with shading, blur and noise, and returns the true
map alongside, so recovery can be scored in photo pixels: how far off a picture would land.
"""
import json
from dataclasses import dataclass

import cv2
import numpy as np

from layout import clockwise, inside, intrinsics, project, px_per_mm, shoelace, grid_faces, SHEET_MM


# ---------------------------------------------------------------------------------------------------
# Models


@dataclass
class Model:
    faces: list          # dict(index: layout face number, polygon (k, 2) mm, A (3, 3): X = A @ [x, y, 1])

    def point(self, f, xy):
        xy = np.atleast_2d(xy)
        return (self.faces[f]["A"] @ np.c_[xy, np.ones(len(xy))].T).T

    def surface(self, f, xy):
        """3D points of face f at sheet points xy, including its bow: a bulge along the printed side's
        normal, zero along the face's edges (creases stay straight) and F["bow"] mm in the middle."""
        X = self.point(f, xy)
        bow = self.faces[f].get("bow", 0.0)
        if not bow:
            return X
        P = self.faces[f]["polygon"]
        lo, hi = P.min(0), P.max(0)
        u = np.clip((np.atleast_2d(xy) - lo) / (hi - lo) * 2 - 1, -1, 1)
        b = bow * (1 - u[:, 0] ** 2) * (1 - u[:, 1] ** 2)
        return X + b[:, None] * self.normal(f)

    def bowed(self, bow_mm, rng=None):
        """A copy with every face bowed: by bow_mm, or a random amount up to it if rng is given."""
        faces = []
        for F in self.faces:
            b = bow_mm if rng is None else rng.uniform(-bow_mm, bow_mm)
            faces.append({**F, "bow": float(b)})
        return Model(faces)

    def normal(self, f):
        """The printed side's outward normal. Seen from the printed side the sheet's x runs right and
        y down, so the normal points away from x cross y."""
        A = self.faces[f]["A"]
        n = -np.cross(A[:, 0], A[:, 1])
        return n / np.linalg.norm(n)

    def vertices(self):
        return np.concatenate([self.point(f, F["polygon"]) for f, F in enumerate(self.faces)])

    @property
    def center(self):
        return self.vertices().mean(0)

    @property
    def size(self):
        V = self.vertices()
        return float(np.linalg.norm(V.max(0) - V.min(0)))


def _rigid(P2, X3):
    """A (3, 3) with X = A @ [x, y, 1], fitted to sheet points P2 and their places in space X3."""
    M = np.c_[P2, np.ones(len(P2))]
    return np.linalg.lstsq(M, X3, rcond=None)[0].T


def cube_corner(sheet_mm=SHEET_MM):
    """The seamless cube's three visible faces, as photographed in fold-map: 50 mm squares of a 4 x 4
    grid that meet at the sheet's center, which becomes the cube's corner nearest the camera. The
    corner is at the origin and the cube lies below it (z up). Face numbers match grid_faces(4)."""
    s = sheet_mm / 4
    c = np.array([2 * s, 2 * s])
    A_, B_, D_ = np.array([0, -1.0, 0]), np.array([-1.0, 0, 0]), np.array([0, 0, -1.0])
    # Each face: sheet points (the shared corner and two along its edges) and where they go.
    spec = {6: ([c, c + [0, -s], c + [s, 0]], [0 * A_, s * A_, s * B_]),          # top
            5: ([c, c + [0, -s], c + [-s, 0]], [0 * A_, s * A_, s * D_]),         # left
            10: ([c, c + [s, 0], c + [0, s]], [0 * A_, s * B_, s * D_])}          # right
    grid = grid_faces(4, sheet_mm)
    return Model([dict(index=k, polygon=grid[k], A=_rigid(np.array(P), np.array(X))) for k, (P, X) in spec.items()])


def zigzag(strips=4, angles=90.0, sheet_mm=SHEET_MM):
    """Horizontal strips joined by creases folded by angles (degrees, one per crease or one for all),
    alternating in direction: 90 gives a staircase. Face numbers match zigzag_faces()."""
    faces = zigzag_faces(strips, sheet_mm)
    angles = np.broadcast_to(np.asarray(angles, float), (strips - 1,))
    A = [None] * strips
    # The first strip lies flat at z = 0, printed side up: sheet x -> world x, sheet y -> world -y.
    A[0] = _rigid(faces[0][:3], np.c_[faces[0][:3, 0], -faces[0][:3, 1], np.zeros(3)])
    for k in range(1, strips):
        theta = np.radians(angles[k - 1]) * (1 if k % 2 else -1)
        A[k] = _hinge(A[k - 1], faces[k], faces[k - 1], theta)
    return Model([dict(index=k, polygon=faces[k], A=A[k]) for k in range(strips)])


def zigzag_faces(strips=4, sheet_mm=SHEET_MM):
    h = sheet_mm / strips
    return [np.array([[0, k * h], [sheet_mm, k * h], [sheet_mm, (k + 1) * h], [0, (k + 1) * h]]) for k in range(strips)]


def _hinge(A_prev, face, prev, theta):
    """The map for a face joined to a placed one along their shared edge, folded by theta (positive
    folds it toward the printed side)."""
    edge = [p for p in face if any(np.allclose(p, q) for q in prev)]
    p, q = np.array(edge[0]), np.array(edge[1])
    P3, Q3 = (A_prev @ np.r_[p, 1]), (A_prev @ np.r_[q, 1])
    u = (Q3 - P3) / np.linalg.norm(Q3 - P3)
    n = -np.cross(A_prev[:, 0], A_prev[:, 1])
    rot = lambda a: cv2.Rodrigues(u * a)[0]
    probe = A_prev @ np.r_[face.mean(0), 1] - P3
    sign = 1 if (rot(0.1) @ probe - probe) @ n > 0 else -1
    R = rot(sign * theta)
    pts = face[:3]
    X = np.array([P3 + R @ (A_prev @ np.r_[x, 1] - P3) for x in pts])
    return _rigid(pts, X)


def from_flat_folder(cp_path, state_path, sheet_mm=SHEET_MM, printed_side=2, layer_mm=0.1):
    """A flat-folded model from Flat-Folder's crease pattern and folded state. Layers are stacked
    layer_mm apart in the order faceOrders gives. The camera above (+z) sees Flat-Folder's front view.
    Face numbers match layout.fold_faces()."""
    cp, st = json.load(open(cp_path)), json.load(open(state_path))
    V = np.array(cp["vertices_coords"], float)
    F = np.array(st["vertices_coords"], float)
    faces = [np.array(f) for f in st["faces_vertices"]]
    lo, span = V.min(0), (V.max(0) - V.min(0)).max()
    t = (V - lo) / span
    sheet = np.c_[(1 - t[:, 0]) if printed_side == 2 else t[:, 0], t[:, 1]] * sheet_mm
    folded = (F - F.min(0)) / span * sheet_mm
    area = lambda P: np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    normal = np.array([np.sign(area(F[f])) * np.sign(area(V[f])) for f in faces])
    n = len(faces)
    above = [[] for _ in range(n)]          # above[g]: faces higher (toward Flat-Folder's +z) than g
    for f, g, s in st["faceOrders"]:
        if s * normal[g] > 0:
            above[g].append(f)
        else:
            above[f].append(g)
    # Height: the longest chain of faces below each face, so separate stacks don't drift apart.
    depth = np.zeros(n, int)
    order = _toposort(n, above)
    for g in order:
        for f in above[g]:
            depth[f] = max(depth[f], depth[g] + 1)
    # The two files can list the same faces in different orders: number each face as the crease
    # pattern does, which is how layout.fold_faces numbers them.
    cp_index = {tuple(sorted(f)): i for i, f in enumerate(cp["faces_vertices"])}
    out = []
    for k, f in enumerate(faces):
        # Flat-Folder draws y down and its front view looks from -z: turn it over about x, so world
        # y = -y and world z = -z, and the camera above sees that front view.
        X = np.c_[folded[f][:, 0], -folded[f][:, 1], -depth[k] * layer_mm * np.ones(len(f))]
        out.append(dict(index=cp_index[tuple(sorted(f.tolist()))], polygon=clockwise(sheet[f]), A=_rigid(sheet[f], X)))
    return Model(out)


def sonobe_icosahedron(cp_path, unit_mm=75.0):
    """The 30-unit Sonobe icosahedron (20 pyramids) from its unit's crease pattern
    (models/sonobe_unit.fold), one sheet per unit. Unit j sits on the icosahedron's edge j: its center
    diagonal lies along the edge, and its central square's halves are faces of the two pyramids on that
    edge (apexes at cube corners, so a pyramid's faces meet at 90 degrees). What shows of a unit is its
    two flaps, which cover the square's four quarters: crease-pattern faces [14, 15, 19] and [13, 14, 19]
    (from the left flap) and [5, 6, 20] and [6, 7, 20] (from the right). They show the side that faced
    down at the start, the back of a layout made with layout.fold_faces(cp_path, unit_mm, printed_side=1)
    for every sheet. Returns (model, faces per sheet) for layout.face_layout; model face numbers are
    the layout's (sheet j's faces come after sheet j - 1's)."""
    import layout as L
    cp = json.load(open(cp_path))
    unit = L.fold_faces(cp_path, unit_mm, printed_side=1)
    S = unit_mm
    V = np.array(cp["vertices_coords"], float) * S
    face_no = {tuple(sorted(f)): k for k, f in enumerate(cp["faces_vertices"])}
    shown = {(14, 15, 19): ("M", "P1", "A"), (13, 14, 19): ("P2", "M", "A"),
             (5, 6, 20): ("P1", "M", "B"), (6, 7, 20): ("M", "P2", "B")}
    # The icosahedron: edge s = the unit's center diagonal, half the unit's side
    g = (1 + 5 ** 0.5) / 2
    ico = np.array([(0, a, b * g) for a in (-1, 1) for b in (-1, 1)] + [(a, b * g, 0) for a in (-1, 1) for b in (-1, 1)]
                   + [(b * g, 0, a) for a in (-1, 1) for b in (-1, 1)], float)
    ico *= (S / 2) / 2.0                                  # the raw edge length is 2
    edges = [(i, j) for i in range(12) for j in range(i + 1, 12) if abs(np.linalg.norm(ico[i] - ico[j]) - S / 2) < 1e-6]
    tris = [t for t in ((i, j, k) for i in range(12) for j in range(i + 1, 12) for k in range(j + 1, 12))
            if all((min(a, b), max(a, b)) in edges for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])))]
    apex = {}
    for t in tris:
        c = ico[list(t)].mean(0)
        apex[t] = c + c / np.linalg.norm(c) * (S / 2) / 6 ** 0.5    # a cube corner over the face
    out = []
    for j, (a, b) in enumerate(edges):
        t1, t2 = [t for t in tris if a in t and b in t]
        for swap in (False, True):
            A, B = (ico[b], ico[a]) if swap else (ico[a], ico[b])
            where = dict(A=A, B=B, M=(A + B) / 2, P1=apex[t1], P2=apex[t2])
            faces = []
            for verts, targets in shown.items():
                k = face_no[tuple(sorted(verts))]
                order = [int(np.argmin(np.linalg.norm(unit[k] - V[v], axis=1))) for v in verts]
                P = unit[k][order] + [0, j * S]
                X = np.array([where[t] for t in targets])
                faces.append(dict(index=j * len(unit) + k, polygon=unit[k] + [0, j * S], A=_rigid(P, X)))
            m = Model(faces)
            # The printed (white) side's normal must point in: the colored side shows.
            if all(m.normal(i) @ m.point(i, F["polygon"]).mean(0) < 0 for i, F in enumerate(faces)):
                out += faces
                break
        else:
            raise ValueError(f"unit {j}: no orientation puts the colored side out")
    return Model(out), [unit] * len(edges)


def fortune_teller(cp_path, open_mm=25.0, sheet_mm=SHEET_MM, printed_side=2, layer_mm=0.15):
    """A fortune teller, partly open, from its crease pattern (models/fortune_teller_cp.fold). Face
    numbers match layout.fold_faces(cp_path, printed_side=printed_side).

    Folded flat, it's the middle square of the sheet (side S/2) in 8 rigid triangles, each from the
    center C through an edge midpoint M to a corner K. Each has two surfaces: the inside (the 8
    triangles where the numbers go) and the outside (the finger pockets). Following the folds (corners
    to center, turn over, corners to center again) says which crease-pattern face shows on each: both
    are the same side of the paper, the one that faced down at the start, so a one-sided sheet does.
    Open, the square becomes a corrugated bowl: C at the bottom, the M at height open_mm, the corners K
    up and out, every edge at its true length. The inside and outside are layer_mm apart."""
    import layout as L
    faces = L.fold_faces(cp_path, sheet_mm, printed_side)
    S, c = sheet_mm, sheet_mm / 2

    def fold(P, centroid):
        x, y = centroid
        P = np.array(P, float)
        corner = abs(x - c) + abs(y - c) > c
        if corner:                                   # step 1: the corners to the center
            if x + y < c:
                P = np.c_[c - P[:, 1], c - P[:, 0]]
            elif x - y > c:
                P = np.c_[P[:, 1] + c, P[:, 0] - c]
            elif y - x > c:
                P = np.c_[P[:, 1] - c, P[:, 0] + c]
            else:
                P = np.c_[3 * c - P[:, 1], 3 * c - P[:, 0]]
        P[:, 0] = S - P[:, 0]                        # turn over
        m = P.mean(0)
        q = S / 4
        again = not (q <= m[0] <= 3 * q and q <= m[1] <= 3 * q)
        if again:                                    # step 2: the corners to the center again
            if m[1] < q:
                P[:, 1] = 2 * q - P[:, 1]
            elif m[1] > 3 * q:
                P[:, 1] = 6 * q - P[:, 1]
            elif m[0] < q:
                P[:, 0] = 2 * q - P[:, 0]
            else:
                P[:, 0] = 6 * q - P[:, 0]
        return P, corner, again

    # Where C, the M and the K go when open: M at radius rm and height open_mm, K at (rk, hk), with
    # |CM| = S/4, |CK| = S/4 * sqrt(2) and |MK| = S/4 (M and K 45 degrees apart around the axis).
    a = S / 4
    hm = open_mm
    rm = np.sqrt(a * a - hm * hm)
    from scipy.optimize import brentq
    g = lambda rk: np.sqrt(2) * rm * rk + 2 * hm * np.sqrt(max(2 * a * a - rk * rk, 0)) - 2 * a * a
    # Two solutions: take the one reached by opening from closed (all K together on the axis), the
    # smaller radius, between 0 and where g peaks.
    peak = np.sqrt(2) * a * np.sqrt(2) * rm / np.hypot(np.sqrt(2) * rm, 2 * hm)
    if not 0 < open_mm < a / np.sqrt(2) + 1e-9 or g(peak) < 0:
        raise ValueError(f"open_mm must be between 0 and {a / np.sqrt(2):.1f} (closed)")
    rk = brentq(g, 0.0, peak) if g(0.0) < 0 else 0.0
    hk = np.sqrt(2 * a * a - rk * rk)

    def place(Pq):
        d = Pq - c
        r = np.linalg.norm(d)
        if r < 1e-6:
            return np.zeros(3)
        u = np.array([d[0], -d[1]]) / r                       # sheet y is down; world y is up
        rad, h = (rm, hm) if abs(r - a) < 1e-6 else (rk, hk)
        return np.r_[rad * u, h]

    out = []
    for k, P in enumerate(faces):
        # The folds are followed looking at the side that's up at the start (side A), and that side
        # ends up hidden: the printed side is the other one, so its coordinates are A's mirrored.
        Pa = np.c_[S - P[:, 0], P[:, 1]]
        Pq, corner, again = fold(Pa, Pa.mean(0))
        if not corner:
            continue                                         # the base: always inside, never seen
        X = np.array([place(p) for p in Pq])
        n = np.cross(X[1] - X[0], X[2] - X[0])
        n /= np.linalg.norm(n)
        inward = np.array([0, 0, hk]) - X.mean(0)
        if n @ inward < 0:
            n = -n
        inside = again                                       # folded twice: the inside of the bowl
        X = X + (layer_mm if inside else -layer_mm) * n
        A = _rigid(P[:3], X[:3])
        out.append(dict(index=k, polygon=P, A=A, surface="inside" if inside else "outside"))
    return Model(out)


def _toposort(n, above):
    indeg = np.zeros(n, int)
    for g in range(n):
        for f in above[g]:
            indeg[f] += 1
    ready = [g for g in range(n) if indeg[g] == 0]
    order = []
    while len(order) < n:
        if not ready:                       # a cycle: break it at the face with the fewest left below it
            ready = [min((g for g in range(n) if g not in order), key=lambda g: indeg[g])]
        g = ready.pop()
        if g in order:
            continue
        order.append(g)
        for f in above[g]:
            indeg[f] -= 1
            if indeg[f] == 0:
                ready.append(f)
    return order


# ---------------------------------------------------------------------------------------------------
# Cameras


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    size: tuple                     # (width, height) in pixels

    @property
    def position(self):
        return -self.R.T @ self.t

    def project(self, X):
        c = (self.R @ np.atleast_2d(X).T).T + self.t
        p = (self.K @ c.T).T
        return p[:, :2] / p[:, 2:], c[:, 2]

    def face_homography(self, A):
        """Sheet mm -> photo pixels for a face with map A."""
        return self.K @ np.c_[self.R @ A[:, 0], self.R @ A[:, 1], self.R @ A[:, 2] + self.t]


def look_at(position, target, focal_35mm=26, size=(1600, 1200), up=(0, 0, 1.0), roll_deg=0.0):
    position, target = np.asarray(position, float), np.asarray(target, float)
    fwd = (target - position) / np.linalg.norm(target - position)
    up = np.asarray(up, float)
    if abs(fwd @ up) > 0.99:
        up = np.array([0, 1.0, 0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    a = np.radians(roll_deg)
    right, down = np.cos(a) * right + np.sin(a) * down, -np.sin(a) * right + np.cos(a) * down
    R = np.stack([right, down, fwd])
    return Camera(intrinsics(focal_35mm, size), R, -R @ position, tuple(size))


def random_camera(model, rng, around=(0, 0, 1.0), max_tilt=55, distance=(0.9, 2.2), focal_35mm=26,
                  size=(1600, 1200), roll_deg=15):
    """A camera aimed near the model, from a random direction within max_tilt degrees of around, at a
    random distance (in model sizes)."""
    a = np.asarray(around, float)
    a /= np.linalg.norm(a)
    b = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    b /= np.linalg.norm(b)
    c = np.cross(a, b)
    cos_t = rng.uniform(np.cos(np.radians(max_tilt)), 1)
    phi = rng.uniform(0, 2 * np.pi)
    d = cos_t * a + np.sqrt(1 - cos_t ** 2) * (np.cos(phi) * b + np.sin(phi) * c)
    size_mm = model.size
    target = model.center + rng.normal(0, 0.05 * size_mm, 3)
    return look_at(target + d * rng.uniform(*distance) * size_mm, target, focal_35mm, size,
                   roll_deg=rng.uniform(-roll_deg, roll_deg))


# ---------------------------------------------------------------------------------------------------
# Photos


def photograph(model, layout, sheet, camera, rng=None, blur=0.8, noise=0.01, light=(0.35, 0.65), background=None,
               interreflection=0.0, white_balance=0.0, jpeg_quality=None):
    """A photo of the model, printed per layout with sheet (a layout.Print of its canvas, gray or
    color), from camera. Model faces are layout fronts (index < N); where the camera sees a face's
    other side it shows that face's back, face index + N. Returns (photo (H, W, 3) in [0, 1], truth)
    where truth holds sheet_mm (H, W, 2), the canvas point each pixel of paper shows, face (H, W) the
    layout face (-1 for no paper), side (H, W) 1 front, 2 back, 0 none, and H {face: homography canvas
    mm -> pixels}.

    Three things that make color unreliable, all off by default:
      interreflection  light bounced off other faces onto each pixel, tinted by their print: a crude
                       one-bounce form factor from each face's center, with no occlusion, so it errs
                       high. 1 is physical for white paper; try 0.5 to 1.
      white_balance    the camera's color balance off by up to this share per channel (0.1 = 10%)
      jpeg_quality     save as JPEG, which keeps color at half resolution (4:2:0)"""
    rng = np.random.default_rng(0) if rng is None else rng
    to_back, N = layout.to_back, layout.n_front
    W, H = camera.size
    depth = np.full((H, W), np.inf)
    label = np.full((H, W), -1)
    side = np.zeros((H, W), np.uint8)
    sheet_mm = np.full((H, W, 2), np.nan)
    homs = {}
    pos = camera.position
    for k, F in enumerate(model.faces):
        A = F["A"]
        Hf = camera.face_homography(A)
        corners, z = camera.project(model.point(k, F["polygon"]))
        if (z <= 1e-6).any():
            continue
        homs[F["index"]] = Hf
        pad = 1 + int(np.ceil(abs(F.get("bow", 0.0)) * px_per_mm(Hf, F["polygon"].mean(0)) * 1.5))
        x0, y0 = np.maximum(np.floor(corners.min(0)).astype(int) - pad, 0)
        x1, y1 = np.minimum(np.ceil(corners.max(0)).astype(int) + pad + 1, [W, H])
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        pts = np.c_[xx.ravel(), yy.ravel()].astype(float)
        xy = project(np.linalg.inv(Hf), pts)
        if F.get("bow"):
            xy = _solve_bowed(model, k, camera, pts, xy)
        ok = inside(xy, F["polygon"]) & np.isfinite(xy).all(1)
        X = model.surface(k, np.nan_to_num(xy))
        zc = (X @ camera.R.T + camera.t)[:, 2]
        cur = depth[yy.ravel(), xx.ravel()]
        take = ok & (zc < cur) & (zc > 0)
        r, c = yy.ravel()[take], xx.ravel()[take]
        depth[r, c] = zc[take]
        label[r, c] = k
        printed_up = model.normal(k) @ (pos - model.point(k, F["polygon"]).mean(0)) > 0
        side[r, c] = 1 if printed_up else 2
        sheet_mm[r, c] = xy[take]

    color = sheet.levels[0].ndim == 3
    bg = _background(rng, (H, W)) if background is None else np.broadcast_to(np.asarray(background, float), (H, W, 3))
    out = bg.copy()
    L = rng.normal(size=3)
    L[2] = abs(L[2]) + 1
    L /= np.linalg.norm(L)
    shades, seen_normal, mean_color = {}, {}, {}
    for k, F in enumerate(model.faces):
        n = model.normal(k)
        m = label == k
        up = side[m][0] == 1 if m.any() else n @ (pos - model.center) > 0
        seen_normal[k] = n if up else -n
        shades[k] = light[0] + light[1] * max(0.0, float(seen_normal[k] @ L))
        if interreflection:
            P = F["polygon"]
            pts = np.random.default_rng(k).uniform(P.min(0), P.max(0), (400, 2))
            pts = pts[inside(pts, P)]
            c = sheet.sample(pts, px_per_mm=2.0, outside=1.0)
            mean_color[k] = (c if color else c[:, None] * np.ones(3)).mean(0)
    for k, F in enumerate(model.faces):
        m = label == k
        if not m.any():
            continue
        up = side[m][0] == 1
        scale = px_per_mm(homs[F["index"]], F["polygon"].mean(0))
        v = sheet.sample(sheet_mm[m] if up else to_back(sheet_mm[m]), px_per_mm=scale, outside=1.0)
        v = v if color else v[:, None] * np.ones(3)
        light_in = np.full((m.sum(), 3), shades[k])
        if interreflection:
            light_in += interreflection * _bounced_light(model, k, model.surface(k, sheet_mm[m]), seen_normal, shades, mean_color)
        out[m] = v * light_in * np.array([1.0, 0.985, 0.96])
    if white_balance:
        out = out * rng.uniform(1 - white_balance, 1 + white_balance, 3)
    if blur:
        out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), blur)
    out = np.clip(out + rng.normal(0, noise, out.shape), 0, 1).astype(np.float32)
    if jpeg_quality:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255

    face_index = np.array([F["index"] for F in model.faces])
    truth_face = np.where(label >= 0, face_index[np.maximum(label, 0)], -1)
    back = side == 2
    sheet_mm[back] = to_back(sheet_mm[back])
    truth_face[back] += N
    mirror = np.array([[-1, 0, 2 * layout.sheet_mm], [0, 1, 0], [0, 0, 1.0]])
    homs.update({f + N: Hf @ mirror for f, Hf in list(homs.items())})
    sheet_mm[side == 0] = np.nan
    return out, dict(sheet_mm=sheet_mm, face=truth_face, side=side, H=homs, model=model, camera=camera, layout=layout)


def _bounced_light(model, k, X, seen_normal, shades, mean_color):
    """Light reaching points X of face k from every other face, one bounce: the form factor from each
    face's center (no occlusion, so it errs high), tinted by that face's mean print color on its
    printed side, or white on its back. Faces are rigid, so a face's area is its area on the sheet."""
    total = np.zeros((len(X), 3))
    for j, G in enumerate(model.faces):
        if j == k:
            continue
        Cj = model.point(j, G["polygon"]).mean(0)
        d = Cj - X
        r = np.linalg.norm(d, axis=1) + 1e-6
        facing = (X - Cj) @ model.normal(j)                       # > 0: j's printed side faces X
        w = np.clip(np.clip(d @ seen_normal[k] / r, 0, None) * np.abs(facing) / r
                    * abs(shoelace(G["polygon"])) / 2 / (np.pi * r ** 2), 0, 0.5)
        total += w[:, None] * np.where((facing > 0)[:, None], mean_color[j], 1.0) * shades[j]
    return total


def _solve_bowed(model, k, camera, pts, xy, iterations=6):
    """Sheet points that a bowed face shows at pixels pts, by Gauss-Newton from the flat guess xy."""
    xy = xy.copy()
    eps = 1e-3
    for _ in range(iterations):
        p0 = camera.project(model.surface(k, xy))[0]
        px = camera.project(model.surface(k, xy + [eps, 0]))[0]
        py = camera.project(model.surface(k, xy + [0, eps]))[0]
        J = np.stack([(px - p0) / eps, (py - p0) / eps], -1)          # (n, 2, 2): d pixel / d sheet
        r = pts - p0
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        det = np.where(np.abs(det) < 1e-12, np.nan, det)
        dx = (J[:, 1, 1] * r[:, 0] - J[:, 0, 1] * r[:, 1]) / det
        dy = (-J[:, 1, 0] * r[:, 0] + J[:, 0, 0] * r[:, 1]) / det
        xy = xy + np.c_[dx, dy]
    return xy


def true_photo_points(truth, face, xy):
    """Where sheet points of a layout face really land in a simulated photo (bow included)."""
    model, camera = truth["model"], truth["camera"]
    xy = np.atleast_2d(xy)
    layout = truth["layout"]
    if face >= layout.n_front:
        face, xy = face - layout.n_front, layout.to_back(xy)
    k = next(i for i, F in enumerate(model.faces) if F["index"] == face)
    return camera.project(model.surface(k, xy))[0]


def _background(rng, shape, cells=6):
    H, W = shape
    small = rng.uniform(0.15, 0.6, (cells, cells, 3)).astype(np.float32)
    small[..., rng.integers(3)] *= 0.5              # tinted, never paper-white
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)


def evaluate(result, truth, tol_px=(1.0, 2.0)):
    """How well a recovered map matches the truth, over the paper in view (either side). Error is
    in photo pixels: where the recovered sheet point would really land, through the true map of the
    face the pixel shows. That's how far off a picture printed from the recovered map would appear."""
    shown = np.isfinite(truth["sheet_mm"][..., 0])
    got = np.isfinite(result["sheet_mm"][..., 0])
    both = shown & got
    rows, cols = np.nonzero(both)
    err = np.full(shown.shape, np.nan)
    faces = truth["face"][rows, cols]
    est = result["sheet_mm"][rows, cols]
    for f in np.unique(faces):
        k = faces == f
        p = true_photo_points(truth, f, est[k])
        err[rows[k], cols[k]] = np.linalg.norm(p - np.c_[cols[k], rows[k]], axis=1)
    total = shown.sum()
    e = err[both]
    out = dict(shown_px=int(total), missing=float((shown & ~got).sum() / total),
               median_px=float(np.median(e)) if len(e) else np.nan, error_px=err)
    for t in tol_px:
        out[f"within_{t:g}px"] = float((e <= t).sum() / total)
    out["wrong"] = float((e > 3).sum() / total)
    out["false_paper"] = float((got & ~shown).sum() / total)
    return out


# ---------------------------------------------------------------------------------------------------
# Comparing layouts


def compare_layouts(model, layouts, views=8, around=(0, 0, 1.0), max_tilt=55, distance=(0.9, 4.0), bow_mm=0.0,
                    size=(1600, 1200), seed=0):
    """Every layout photographed from the same random views (and the same random bows), recovered, and
    scored. layouts: {name: Layout}. distance: camera distance in model sizes, so the far end tests
    small markers. Returns a list
    of dicts, one per layout and view."""
    import layout as L
    import recover as rc
    rng = np.random.default_rng(seed)
    scenes = []
    for v in range(views):
        m = model.bowed(bow_mm, rng) if bow_mm else model
        cam = random_camera(m, rng, around=around, max_tilt=max_tilt, distance=distance, size=size)
        scenes.append((m, cam, int(rng.integers(1 << 30))))
    rows = []
    for name, lay in layouts.items():
        pr = L.sheet_print(lay)
        for v, (m, cam, s) in enumerate(scenes):
            photo, truth = photograph(m, lay, pr, cam, np.random.default_rng(s))
            res = rc.recover(photo, lay, pr)
            e = evaluate(res, truth)
            a = np.asarray(around, float)
            tilt = np.degrees(np.arccos(np.clip((cam.position - m.center) @ a / np.linalg.norm(cam.position - m.center) / np.linalg.norm(a), -1, 1)))
            scale = np.median([px_per_mm(truth["H"][F["index"]], F["polygon"].mean(0)) for F in m.faces if F["index"] in truth["H"]])
            rows.append(dict(layout=name, view=v, tilt=float(tilt), px_per_mm=float(scale), markers=len(res["markers"]),
                             faces=len(res["faces"]), faces_seen=len(set(np.unique(truth["face"])) - {-1}),
                             within_1px=e["within_1px"], within_2px=e["within_2px"], wrong=e["wrong"],
                             missing=e["missing"], false_paper=e["false_paper"], median_px=e["median_px"]))
    return rows


def summarize(rows):
    """Mean of each score per layout, as text."""
    names = list(dict.fromkeys(r["layout"] for r in rows))
    lines = [f"{'layout':28s} {'views':>5s} {'markers':>7s} {'faces':>9s} {'≤1px':>6s} {'≤2px':>6s} {'>3px':>6s} {'missing':>7s} {'false':>6s}"]
    for n in names:
        rs = [r for r in rows if r["layout"] == n]
        mean = lambda k: np.mean([r[k] for r in rs])
        lines.append(f"{n:28s} {len(rs):5d} {mean('markers'):7.1f} {mean('faces'):4.1f}/{mean('faces_seen'):4.1f} "
                     f"{mean('within_1px'):6.1%} {mean('within_2px'):6.1%} {mean('wrong'):6.1%} {mean('missing'):7.1%} {mean('false_paper'):6.1%}")
    return "\n".join(lines)
