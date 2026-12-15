"""Calibration sheets with a small grid of ArUco markers inside every face of a crease pattern.

A ChArUco board printed across a whole sheet has markers cut in half by creases, and a face too small
for a whole marker has none at all. Here every face of the crease pattern gets its own grid of markers:

  1. Each face is shrunk by a margin (folding is never exact), and a grid of square cells is laid along
     one of its edges. Every cell holds a marker, with a white gap around it. (ChArUco's black cells
     are there for checker corners; here ECC does that job better, and a marker in every cell beat
     them in simulation: more starting points, near and far.)
  2. Cells left touching the face's edge are stretched out to it, so the grid reaches the crease. A
     stretched cell is a quad, and its marker is warped into it with a homography. A marker only
     stays readable if the warp is mild, so each warped marker is checked: its smallest printed bit
     has to be at least min_cell_mm / 8, and no corner sharper than min_angle.
  3. Each face picks the largest cell that still gives it min_markers markers, so big faces get big,
     robust markers, and small faces shrink toward the smallest cell the camera can read. A face too
     small for any marker gets speckle instead, so its pattern can still be matched.

Marker numbers run on across faces, and the layout records which face each marker belongs to, so a
marker found in a photo says which face it's on without any guessing.

charuco_layout() describes the plain ChArUco board from fold-map/photo_map.py in the same terms, to
compare the two, and to run this folder's code on photos of that board.

Coordinates: millimeters on the printed side of the sheet as you look at it lying flat, x to the
right and y down from the top-left corner.

Every layout covers both sides of every sheet, drawn as one canvas: a row per sheet, its front on the
left and its back on the right as seen from the back. Sheet j's front is x in [0, S], y in [jS, (j+1)S];
the paper at front point (x, y) is at (2S - x, y) on the back. Each side of a face is its own face:
faces[:N] are the fronts of all sheets, and faces[f + N] is the back of face f, with its own markers
printed the right way round (a mirrored marker wouldn't read). Printing a side nobody sees costs nothing,
and it keeps every model the same.
"""
import json
from dataclasses import dataclass, field

import cv2
import numpy as np

SHEET_MM = 200.0
LETTER_MM = (215.9, 279.4)   # US Letter, 8.5 x 11 in
MARKER_RATIO = 0.75          # marker side / cell side, as in fold-map's board


# ---------------------------------------------------------------------------------------------------
# Faces


def shoelace(P):
    """Twice the signed area. Positive for corners listed clockwise as drawn with y down."""
    P = np.asarray(P, float)
    return float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def clockwise(P):
    P = np.asarray(P, float)
    return P if shoelace(P) > 0 else P[::-1]


def grid_faces(n, sheet_mm=SHEET_MM):
    """An n x n grid of square faces, numbered row by row from the top left. Kasahara's seamless cube
    shows three of the faces of a 4 x 4 grid, and a cube tessellation's faces lie on a grid too."""
    s = sheet_mm / n
    return [np.array([[c * s, r * s], [(c + 1) * s, r * s], [(c + 1) * s, (r + 1) * s], [c * s, (r + 1) * s]])
            for r in range(n) for c in range(n)]


def _fold_mm(cp, sheet_mm, printed_side):
    """A crease pattern's vertices in printed-sheet millimeters (see fold_faces)."""
    V = np.array(cp["vertices_coords"], float)
    lo, hi = V.min(0), V.max(0)
    t = (V - lo) / (hi - lo).max()
    return np.c_[(1 - t[:, 0]) if printed_side == 2 else t[:, 0], t[:, 1]] * sheet_mm


def fold_tabs(cp_path, sheet_mm=SHEET_MM, printed_side=2, width_mm=8.0):
    """Glue tabs, in the same millimeters as fold_faces: a trapezoid width_mm wide with 45-degree ends
    on the outer side of each edge listed in the crease pattern's "any-angle:glue_tabs" (vertex pairs).
    None listed: no tabs."""
    cp = json.load(open(cp_path))
    mm = _fold_mm(cp, sheet_mm, printed_side)
    tabs = []
    for i, j in cp.get("any-angle:glue_tabs", []):
        face = next(f for f in cp["faces_vertices"] if i in f and j in f)
        p, q = mm[i], mm[j]
        u = (q - p) / np.linalg.norm(q - p)
        n = np.array([-u[1], u[0]])
        if n @ (mm[face].mean(0) - p) > 0:          # point away from the face
            n = -n
        tabs.append(clockwise(np.array([p, q, q + width_mm * (n - u), p + width_mm * (n + u)])))
    return tabs


def fold_faces(cp_path, sheet_mm=SHEET_MM, printed_side=2):
    """The faces of a crease pattern from Flat-Folder (a .fold file), in printed-sheet millimeters.
    Side 1 is the side Flat-Folder draws; side 2 is the sheet turned over left to right."""
    cp = json.load(open(cp_path))
    mm = _fold_mm(cp, sheet_mm, printed_side)
    faces = [clockwise(mm[f]) for f in cp["faces_vertices"]]
    for k, f in enumerate(faces):
        if not convex(f):
            raise ValueError(f"face {k} isn't convex; split it into convex pieces first")
    return faces


def convex(P, eps=1e-9):
    P = clockwise(P)
    d = np.roll(P, -1, 0) - P
    cross = d[:, 0] * np.roll(d, -1, 0)[:, 1] - d[:, 1] * np.roll(d, -1, 0)[:, 0]
    return bool((cross >= -eps).all())


def inset(P, m):
    """A convex polygon shrunk by m on every side, or None if nothing is left."""
    P = clockwise(P)
    if m <= 0:
        return P.copy()
    n = len(P)
    lines = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        d = (b - a) / np.linalg.norm(b - a)
        lines.append((a + m * np.array([-d[1], d[0]]), d))        # inward, for clockwise with y down
    out = []
    for i in range(n):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.c_[d1, -d2]
        if abs(np.linalg.det(A)) < 1e-12:
            continue
        out.append(p1 + np.linalg.solve(A, p2 - p1)[0] * d1)
    out = np.array(out)
    if len(out) < 3 or shoelace(out) <= 1e-9 or not inside(out, P).all():
        return None
    return out


def inside(Q, P, eps=1e-9):
    """Which points Q (n, 2) lie in the convex polygon P, boundary included."""
    P = clockwise(P)
    Q = np.atleast_2d(np.asarray(Q, float))
    a, b = P, np.roll(P, -1, 0)
    cross = ((b[:, 0] - a[:, 0])[None] * (Q[:, 1, None] - a[None, :, 1])
             - (b[:, 1] - a[:, 1])[None] * (Q[:, 0, None] - a[None, :, 0]))
    return (cross >= -eps).all(1)


def exit_distance(P, origin, direction):
    """How far a ray from a point inside convex polygon P travels before leaving it."""
    P = clockwise(P)
    best = np.inf
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        e = b - a
        den = direction[0] * (-e[1]) - direction[1] * (-e[0])
        if abs(den) < 1e-12:
            continue
        w = a - origin
        t = (w[0] * (-e[1]) - w[1] * (-e[0])) / den
        s = (direction[0] * w[1] - direction[1] * w[0]) / den
        if t > -1e-9 and -1e-9 <= s <= 1 + 1e-9:
            best = min(best, t)
    return max(best, 0.0)


# ---------------------------------------------------------------------------------------------------
# Tiling one face


def unit_homography(quad):
    """The homography taking the unit square's corners (0,0), (1,0), (1,1), (0,1) to quad."""
    return cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(quad)).astype(float)


def project(H, P):
    P = np.atleast_2d(np.asarray(P, float))
    q = np.c_[P, np.ones(len(P))] @ np.asarray(H).T
    return q[:, :2] / q[:, 2:]


def px_per_mm(H, at):
    """Photo pixels per sheet mm around a sheet point, through homography H (the square root of the
    local area scale)."""
    at = np.asarray(at, float)
    p = project(H, [at, at + [1, 0], at + [0, 1]])
    u, v = p[1] - p[0], p[2] - p[0]
    return float(np.sqrt(abs(u[0] * v[1] - u[1] * v[0])))


def intrinsics(focal_35mm, size):
    """A pinhole camera matrix for a photo of size (width, height) from its 35 mm equivalent focal
    length (from the photo's EXIF)."""
    W, H = size
    f = focal_35mm / np.hypot(36, 24) * np.hypot(W, H)
    return np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])


def min_angle(quad):
    q = np.asarray(quad, float)
    angles = []
    for i in range(4):
        u, v = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        angles.append(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))
    return min(angles)


def smallest_bit_mm(quad, bits):
    """The shortest side of any printed bit when a marker of bits x bits cells (border included) is
    warped into quad: the smallest singular value of the warp's Jacobian over the marker."""
    H = unit_homography(quad)
    a, b = (1 - MARKER_RATIO) / 2, (1 + MARKER_RATIO) / 2
    worst = np.inf
    for u in np.linspace(a, b, 4):
        for v in np.linspace(a, b, 4):
            p0 = project(H, [[u, v], [u + 1e-4, v], [u, v + 1e-4]])
            J = np.c_[p0[1] - p0[0], p0[2] - p0[0]] / 1e-4
            worst = min(worst, np.linalg.svd(J, compute_uv=False)[-1])
    return worst * MARKER_RATIO / bits


@dataclass
class TilingRules:
    min_cell_mm: float = 4.5        # the smallest cell the camera can read: about 4 px per bit
    max_cell_mm: float = 16.0
    min_markers: int = 4            # per face, if the face can hold them
    margin_mm: float = 0.75         # kept clear along every crease
    min_angle: float = 40.0         # sharpest corner allowed for a warped marker
    max_stretch: float = 1.0        # a stretched cell grows by at most this many cells
    bits: int = 6                   # marker side in bits, border included (4x4 dictionaries)
    speckle_mm: float = 1.2         # blob size of the speckle on faces too small for a marker

    @property
    def min_bit_mm(self):
        return self.min_cell_mm * MARKER_RATIO / self.bits


def _grid(Q, origin, ex, ey, cell, offset, rules):
    """Cells of one grid over the convex polygon Q: [(quad mm, slot (i, j), plain square mm)], where
    a cell on the grid's rim is stretched out to the face's edge (one direction per cell)."""
    to_mm = lambda x, y: origin + np.array([[x, y], [x + cell, y], [x + cell, y + cell], [x, y + cell]]) @ np.r_[[ex], [ey]]
    L = (Q - origin) @ np.c_[ex, ey]                  # local coordinates, x along the edge, y inward
    lo, hi = L.min(0), L.max(0)
    slots = {}
    for i in range(int(np.floor((lo[0] - offset) / cell)) - 1, int(np.ceil((hi[0] - offset) / cell)) + 1):
        for j in range(0, int(np.ceil(hi[1] / cell)) + 1):
            sq = to_mm(offset + i * cell, j * cell)
            if inside(sq, Q).all():
                slots[(i, j)] = sq
    claimed, out = set(slots), []
    for (i, j), quad in sorted(slots.items()):
        best = None
        for di, dj, (o1, o2), (n1, _) in [(1, 0, (1, 2), (0, 3)), (-1, 0, (0, 3), (1, 2)),
                                          (0, 1, (3, 2), (0, 1)), (0, -1, (0, 1), (3, 2))]:
            if (i + di, j + dj) in claimed:
                continue
            d = (quad[o1] - quad[n1]) / cell                  # outward along the grid
            t1 = min(exit_distance(Q, quad[o1], d), rules.max_stretch * cell)
            t2 = min(exit_distance(Q, quad[o2], d), rules.max_stretch * cell)
            if min(t1, t2) < 0.02 * cell:
                continue
            new = quad.copy()
            new[o1], new[o2] = quad[o1] + t1 * d, quad[o2] + t2 * d
            if min_angle(new) >= rules.min_angle and (best is None or t1 + t2 > best[0]):
                best = (t1 + t2, new, (i + di, j + dj))
        if best is not None:
            claimed.add(best[2])
        out.append((quad if best is None else best[1], (i, j), quad))
    return out


def _configurations(Q, rules):
    """Grid placements to try, largest cells first: along each edge of the face, at a few offsets,
    with cell sizes spread between the limits plus the ones that divide the edge evenly."""
    out = []
    for a, b in zip(Q, np.roll(Q, -1, 0)):
        length = np.linalg.norm(b - a)
        ex = (b - a) / length
        ey = np.array([-ex[1], ex[0]])                    # inward, for clockwise with y down
        cells = set(np.round(np.geomspace(rules.min_cell_mm, rules.max_cell_mm, 10), 4))
        cells |= {round(length / k, 4) for k in range(1, 200) if rules.min_cell_mm <= length / k <= rules.max_cell_mm}
        out += [(a, ex, ey, float(c), o * c / 3) for c in cells for o in range(3)]
    return sorted(out, key=lambda c: -c[3])


def _readable(quad, rules):
    return smallest_bit_mm(quad, rules.bits) >= rules.min_bit_mm - 1e-9 and min_angle(quad) >= rules.min_angle


def tile_face(polygon, rules=TilingRules()):
    """The cells of one face: dict(cells [dict(quad, kind "marker" | "speckle")], cell_mm).
    The largest cell size that gives min_markers markers wins (then the most area covered). A
    stretched marker too warped to read falls back to its plain square. A face too small for any marker
    gets speckle: random blobs, so its pattern can still be matched (recover.seed_from_color)."""
    Q = inset(polygon, rules.margin_mm)
    if Q is None:
        return dict(cells=[], cell_mm=None)
    best = None
    for origin, ex, ey, cell, offset in _configurations(Q, rules):
        if best is not None and best["cell_mm"] > cell and best["markers"] >= rules.min_markers:
            break                                         # sizes come largest first
        tiles = _grid(Q, origin, ex, ey, cell, offset, rules)
        cells, area = [], 0.0
        for quad, _, square in tiles:
            if not _readable(quad, rules):
                quad = square                           # too warped to read: back to the plain square
            cells.append(dict(quad=clockwise_quad(quad), kind="marker"))
            area += abs(shoelace(quad)) / 2
        enough = len(cells) >= rules.min_markers
        score = (enough, cell if enough else len(cells), area)
        if cells and (best is None or score > best["score"]):
            best = dict(score=score, cell_mm=cell, markers=len(cells), cells=cells)
    if best is None:
        return dict(cells=[dict(quad=Q, kind="speckle")], cell_mm=3 * rules.speckle_mm)
    return dict(cells=best["cells"], cell_mm=best["cell_mm"])


def clockwise_quad(q):
    """Corners in the order a marker image's corners go (top left, top right, bottom right, bottom
    left as drawn with y down), so a marker warped into it isn't mirrored."""
    q = np.asarray(q, float)
    return q if shoelace(q) > 0 else q[[0, 3, 2, 1]]


# ---------------------------------------------------------------------------------------------------
# Marker dictionaries

def aruco_dictionary(name):
    """An OpenCV predefined dictionary ("4X4_1000"), or "4X4_EXT": every face of a modular model needs
    thousands of markers, more than any predefined dictionary has (see _extended_4x4)."""
    if name == "4X4_EXT":
        return _extended_4x4()
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + name))


_EXT = None


def _extended_4x4():
    """Every 4x4 code with an even number of black bits, one per rotation, leaving out codes equal to
    one of their own rotations and codes with fewer than 4 black or white bits (they look like blank
    paper or a black square). Two even codes differ in at least 2 bits, in any rotation, so a single
    misread bit is rejected and never read as another marker, the same guarantee DICT_4X4_1000 gives
    (its minimum distance is also 2, with no error correction). Deterministic: code order is shuffled
    with a fixed seed so neighboring numbers don't look alike."""
    global _EXT
    if _EXT is None:
        bits = lambda c: ((c >> np.arange(16)[::-1]) & 1).reshape(4, 4).astype(np.uint8)
        w = 1 << np.arange(16)[::-1]
        chosen, seen = [], set()
        for c in np.random.default_rng(0).permutation(1 << 16):
            c = int(c)
            if c in seen or bin(c).count("1") % 2 or not 4 <= bin(c).count("1") <= 12:
                continue
            b = bits(c)
            orbit = [int(np.rot90(b, k).reshape(-1) @ w) for k in range(4)]
            seen.update(orbit)
            if len(set(orbit)) == 4:
                chosen.append(b)
        _EXT = cv2.aruco.Dictionary(np.concatenate([cv2.aruco.Dictionary.getByteListFromBits(b) for b in chosen]), 4, 0)
    return _EXT


# ---------------------------------------------------------------------------------------------------
# Layouts


@dataclass
class Layout:
    sheet_mm: float
    dictionary: str                 # "4X4_EXT" (aruco_dictionary) or an OpenCV predefined one, e.g. "4X4_1000"
    faces: list                     # polygons (k, 2) in mm
    cells: list                     # dict(quad mm, kind "marker" | "speckle" | "black" (charuco_layout), id, face)
    cell_mm: list                   # per face, its cell size (None if it has no cells)
    crease_lines: bool = True       # draw the faces' edges in light gray, as folding guides
    marker_ratio: float = MARKER_RATIO
    color_code: float = 0.0         # strength of the u/v color code on white paper (0: plain white)
    speckle_mm: float = 1.2
    seed: int = 0                   # of the speckle
    sheets: int = 1                 # sheet j is row j of the canvas: front | back
    tabs: list = field(default_factory=list)   # glue tabs (k, 2) in canvas mm, fronts and backs: drawn, not tiled
    markers: dict = field(init=False)      # id -> (4, 2) marker corners in mm
    marker_face: dict = field(init=False)   # id -> face

    def __post_init__(self):
        self.markers, self.marker_face = {}, {}
        a, b = (1 - self.marker_ratio) / 2, (1 + self.marker_ratio) / 2
        for c in self.cells:
            if c["kind"] == "marker":
                self.markers[c["id"]] = project(unit_homography(c["quad"]), [[a, a], [b, a], [b, b], [a, b]])
                self.marker_face[c["id"]] = c["face"]

    @property
    def width_mm(self):
        """The canvas: each sheet's front and back side by side."""
        return 2 * self.sheet_mm

    @property
    def height_mm(self):
        return self.sheets * self.sheet_mm

    @property
    def n_front(self):
        """N: faces[:N] are fronts, faces[f + N] the back of face f."""
        return len(self.faces) // 2

    def sheet_of(self, f):
        return int(self.faces[f][:, 1].mean() // self.sheet_mm)

    def to_back(self, xy):
        """Front canvas points to where the same paper is on the back (and back to front)."""
        xy = np.asarray(xy, float)
        return np.stack([2 * self.sheet_mm - xy[..., 0], xy[..., 1]], -1)

    @property
    def aruco(self):
        return aruco_dictionary(self.dictionary)

    @property
    def bits(self):
        return self.aruco.markerSize + 2

    def summary(self):
        per_face = list(self.marker_face.values())
        n = [per_face.count(f) for f in range(len(self.faces))]
        sizes = [c for c in self.cell_mm if c]
        return (f"{len(self.faces)} faces, {len(self.markers)} markers ({self.dictionary}), "
                f"markers per face {min(n)} to {max(n)}, "
                f"{sum(k == 0 for k in n)} faces with none; cells {min(sizes):.1f} to {max(sizes):.1f} mm")

    def to_json(self, path):
        data = dict(sheet_mm=self.sheet_mm, dictionary=self.dictionary, crease_lines=self.crease_lines,
                    marker_ratio=self.marker_ratio, faces=[np.asarray(f).tolist() for f in self.faces],
                    cells=[dict(quad=np.asarray(c["quad"]).tolist(), kind=c["kind"], id=c["id"], face=c["face"])
                           for c in self.cells],
                    cell_mm=self.cell_mm,
                    color_code=self.color_code, speckle_mm=self.speckle_mm, seed=self.seed, sheets=self.sheets,
                    tabs=[np.asarray(t).tolist() for t in self.tabs])
        with open(path, "w") as f:
            json.dump(data, f)

    @staticmethod
    def from_json(path):
        d = json.load(open(path))
        return Layout(sheet_mm=d["sheet_mm"], dictionary=d["dictionary"], faces=[np.array(f) for f in d["faces"]],
                      cells=[dict(quad=np.array(c["quad"]), kind=c["kind"], id=c["id"], face=c["face"]) for c in d["cells"]],
                      cell_mm=d["cell_mm"],
                      crease_lines=d["crease_lines"], marker_ratio=d["marker_ratio"],
                      color_code=d.get("color_code", 0.0), speckle_mm=d.get("speckle_mm", 1.2), seed=d.get("seed", 0),
                      sheets=d.get("sheets", 1), tabs=[np.array(t) for t in d.get("tabs", [])])


def face_layout(faces, rules=TilingRules(), dictionary="4X4_EXT", sheet_mm=SHEET_MM, color_code=0.0, tabs=()):
    """A grid of cells in every face, on both sides of every sheet: nothing assumes which faces or
    sides will show. faces: the polygons of one sheet, or a list of such lists, one per sheet (a
    modular model), each in that sheet's own mm. color_code: tint white paper with the u/v color code
    at this strength (0.35 is a good value; see code_tint). tabs: glue tabs (fold_tabs) on every sheet,
    drawn on both sides but given no cells."""
    per_sheet = list(faces) if np.asarray(faces[0][0]).ndim == 2 else [faces]   # a list per sheet, or one sheet's
    fronts = [np.asarray(f, float) + [0, j * sheet_mm] for j, fs in enumerate(per_sheet) for f in fs]
    all_faces = [clockwise(f) for f in fronts] + [clockwise(np.c_[2 * sheet_mm - f[:, 0], f[:, 1]]) for f in fronts]
    tab_fronts = [np.asarray(t, float) + [0, j * sheet_mm] for j in range(len(per_sheet)) for t in tabs]
    all_tabs = tab_fronts + [np.c_[2 * sheet_mm - t[:, 0], t[:, 1]] for t in tab_fronts]
    cells, cell_mm, next_id, tiled = [], [None] * len(all_faces), 0, {}
    for f, poly in enumerate(all_faces):
        # Tile in the sheet's own mm, once per distinct face (modular models repeat one unit).
        shift = np.array([0, sheet_mm * (np.mean(poly[:, 1]) // sheet_mm)])
        key = np.round(poly - shift, 6).tobytes()
        if key not in tiled:
            tiled[key] = tile_face(poly - shift, rules)
        t = tiled[key]
        cell_mm[f] = t["cell_mm"]
        for c in t["cells"]:
            cid = -1
            if c["kind"] == "marker":
                cid, next_id = next_id, next_id + 1
            cells.append(dict(quad=c["quad"] + shift, kind=c["kind"], id=cid, face=f))
    layout = Layout(sheet_mm=sheet_mm, dictionary=dictionary, faces=all_faces, cells=cells, cell_mm=cell_mm,
                    color_code=color_code, speckle_mm=rules.speckle_mm, sheets=len(per_sheet), tabs=all_tabs)
    size = len(layout.aruco.bytesList)
    if next_id > size:
        raise ValueError(f"{next_id} markers, but the {dictionary} dictionary has {size}: raise min_cell_mm "
                         "or use a bigger dictionary")
    return layout


def charuco_layout(faces=None, squares=44, sheet_mm=SHEET_MM, marker_ratio=MARKER_RATIO, dictionary="4X4_1000"):
    """fold-map's plain ChArUco board (photo_map.make_board) as a Layout. Markers belong to
    the face they lie inside; ones across a crease belong to none (face -1)."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + dictionary))
    s = sheet_mm / squares
    board = cv2.aruco.CharucoBoard((squares, squares), s, marker_ratio * s, d)
    img = board.generateImage((squares * 20, squares * 20), marginSize=0, borderBits=1)
    faces = [np.array([[0, 0], [sheet_mm, 0], [sheet_mm, sheet_mm], [0, sheet_mm]], float)] if faces is None else faces
    faces = [clockwise(f) for f in faces]
    backs = [clockwise(np.c_[2 * sheet_mm - f[:, 0], f[:, 1]]) for f in faces]           # blank

    def face_of(P):
        for k, f in enumerate(faces):
            if inside(P, f, eps=1e-6).all():
                return k
        return -1

    marker_at = {}
    for i, p in zip(np.ravel(board.getIds()), board.getObjPoints()):
        p = np.asarray(p, float)[:, :2]
        c = np.floor(p.mean(0) / s).astype(int)
        marker_at[(c[0], c[1])] = int(i)
    cells = []
    for r in range(squares):
        for c in range(squares):
            quad = np.array([[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]], float) * s
            if (c, r) in marker_at:
                cells.append(dict(quad=quad, kind="marker", id=marker_at[(c, r)], face=face_of(quad)))
            elif img[int((r + 0.5) * 20), int((c + 0.5) * 20)] < 128:
                cells.append(dict(quad=quad, kind="black", id=-1, face=face_of(quad)))
    return Layout(sheet_mm=sheet_mm, dictionary=dictionary, faces=faces + backs, cells=cells,
                  cell_mm=[s] * len(faces) + [None] * len(faces), crease_lines=False, marker_ratio=marker_ratio)


# ---------------------------------------------------------------------------------------------------
# The printed sheet


def render(layout, px_mm=20):
    """The canvas (both sides of every sheet) as a grayscale image in [0, 1], px_mm pixels per mm."""
    side = int(round(layout.sheet_mm * px_mm))                 # pixels across one side of one sheet
    R, Rw = side * layout.sheets, 2 * side
    px_mm = side / layout.sheet_mm
    img = np.full((R, Rw), 255, np.uint8)
    shift = 4                                     # fixed-point bits, for sub-pixel polygons
    # Pixel i covers [i, i + 1) / px_mm mm, so a point at m mm sits at pixel coordinate m * px_mm - 0.5.
    to_px = lambda q: np.round((np.asarray(q) * px_mm - 0.5) * (1 << shift)).astype(np.int32)
    if layout.crease_lines:
        w = max(1, int(round(0.25 * px_mm)))
        for f in layout.faces:
            cv2.polylines(img, [to_px(f)], True, 190, w, cv2.LINE_AA, shift)
    for t in layout.tabs:                         # glue tabs: light gray, outlined
        cv2.fillPoly(img, [to_px(t)], 225, cv2.LINE_AA, shift)
        cv2.polylines(img, [to_px(t)], True, 150, max(1, int(round(0.25 * px_mm))), cv2.LINE_AA, shift)
    d = layout.aruco
    bits = layout.bits
    mk_px = bits * 16
    speckle = None
    for c in layout.cells:
        if c["kind"] == "black":
            cv2.fillPoly(img, [to_px(c["quad"])], 0, cv2.LINE_AA, shift)
            continue
        if c["kind"] == "speckle":
            if speckle is None:
                speckle = speckle_field(layout, R, Rw)
            m = np.zeros((R, Rw), np.uint8)
            cv2.fillPoly(m, [to_px(c["quad"])], 1, cv2.LINE_8, shift)
            img[(m > 0) & speckle] = 0
            continue
        if c["face"] < 0 and c["id"] < 0:
            continue
        corners = layout.markers[c["id"]] * px_mm - 0.5
        x0, y0 = np.maximum(np.floor(corners.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(corners.max(0)).astype(int) + 3, [Rw, R])
        mk = cv2.aruco.generateImageMarker(d, c["id"], mk_px, borderBits=1)
        src = np.float32([[0, 0], [mk_px, 0], [mk_px, mk_px], [0, mk_px]]) - 0.5
        Hm = cv2.getPerspectiveTransform(src, np.float32(corners - [x0, y0]))
        size = (int(x1 - x0), int(y1 - y0))
        warped = cv2.warpPerspective(mk.astype(np.float32), Hm, size, flags=cv2.INTER_AREA, borderValue=255)
        cover = cv2.warpPerspective(np.ones((mk_px, mk_px), np.float32), Hm, size, flags=cv2.INTER_LINEAR)
        roi = img[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] = np.clip(roi * (1 - cover) + warped * cover, 0, 255).astype(np.uint8)
    return img.astype(np.float32) / 255


def speckle_field(layout, R, Rw, base_px_mm=10):
    """Random blobs about speckle_mm across, the same at any resolution: True where black. As in
    digital image correlation, every patch of it looks different, so an alignment can't settle on the
    wrong repeat of a pattern."""
    shape = (int(round(layout.height_mm * base_px_mm)), int(round(layout.width_mm * base_px_mm)))
    rng = np.random.default_rng(layout.seed)
    field_ = np.zeros(shape, np.float32)
    # Blobs at three sizes, so a blurred or distant view still has pattern to match.
    for k in (1.0, 2.5, 6.0):
        f_ = cv2.GaussianBlur(rng.normal(size=shape).astype(np.float32), (0, 0), k * layout.speckle_mm * base_px_mm / 2.5)
        field_ += f_ / f_.std()
    return cv2.resize(field_, (Rw, R), interpolation=cv2.INTER_LINEAR) > 0


# The color code: white paper is tinted so its chromaticity says where on the sheet it is. With u, v in
# [-1, 1] across the sheet, tint = L (1 + a (u E1 + v E2)), where E1 (red - green) and E2 (red + green -
# blue) each sum to zero. So r + g + b doesn't depend on the place (the gray print is unchanged, and so
# are marker detection and ECC), and the chromaticity 3 rgb / (r + g + b) - 1 = a (u E1 + v E2) can be
# read back whatever the brightness: shading cancels out.
E1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
E2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6)


def code_uv(layout, xy):
    """u, v in [-1, 1] at canvas points (mm), across the whole canvas."""
    return np.asarray(xy, float) / [layout.width_mm, layout.height_mm] * 2 - 1


def code_tint(layout, xy):
    a = layout.color_code
    uv = code_uv(layout, xy)
    L_ = 1 / (1 + a * (1 / np.sqrt(2) + 1 / np.sqrt(6)))
    return L_ * (1 + a * (uv[..., :1] * E1 + uv[..., 1:] * E2))


def render_color(layout, px_mm=20):
    """The printed side in color (H, W, 3): the gray print, with white paper tinted by the color code."""
    gray = render(layout, px_mm)
    if not layout.color_code:
        return np.repeat(gray[..., None], 3, -1)
    xx, yy = np.meshgrid((np.arange(gray.shape[1]) + 0.5) / px_mm, (np.arange(gray.shape[0]) + 0.5) / px_mm)
    return (gray[..., None] * code_tint(layout, np.stack([xx, yy], -1))).astype(np.float32)


def sheet_print(layout, px_mm=20, color=False):
    """The canvas rendered and ready to sample (layout.render, or render_color)."""
    return Print(render_color(layout, px_mm) if color else render(layout, px_mm), layout.height_mm)


class Print:
    """A rendered sheet, sampled at sheet points with as much blur as the view needs (an image pyramid),
    so a face seen small in a photo doesn't alias."""

    def __init__(self, image, height_mm):
        self.levels = [np.asarray(image, np.float32)]
        while min(self.levels[-1].shape[:2]) > 64:
            self.levels.append(cv2.pyrDown(self.levels[-1]))
        self.height_mm = height_mm

    @property
    def px_mm(self):
        return self.levels[0].shape[0] / self.height_mm

    @property
    def width_mm(self):
        return self.levels[0].shape[1] / self.px_mm

    def sample(self, xy, px_per_mm=None, outside=np.nan):
        """Values at sheet points xy (..., 2) in mm. px_per_mm: how many output pixels one mm covers;
        the print is blurred to match."""
        k = 0
        if px_per_mm is not None:
            k = int(np.clip(np.floor(np.log2(max(self.px_mm / max(px_per_mm, 1e-6), 1))), 0, len(self.levels) - 1))
        img = self.levels[k]
        s = img.shape[0] / self.height_mm
        xy = np.asarray(xy, float)
        mx = np.nan_to_num(xy[..., 0] * s - 0.5, nan=-1e4).astype(np.float32)
        my = np.nan_to_num(xy[..., 1] * s - 0.5, nan=-1e4).astype(np.float32)
        shape = mx.shape + img.shape[2:]
        n = mx.size
        cols = 1024                              # remap's maps must stay under 32767 rows
        pad = (-n) % cols
        fx = np.r_[mx.ravel(), np.full(pad, -1e4, np.float32)].reshape(-1, cols)
        fy = np.r_[my.ravel(), np.full(pad, -1e4, np.float32)].reshape(-1, cols)
        out = cv2.remap(img, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = out.reshape((-1,) + img.shape[2:])[:n].reshape(shape)
        bad = ~np.isfinite(xy[..., 0]) | (xy[..., 0] < 0) | (xy[..., 1] < 0) | (xy[..., 0] > self.width_mm) | (xy[..., 1] > self.height_mm)
        out[bad] = outside
        return out


def print_pages(canvas, layout, path, dpi, gap_mm=5, margin_mm=6.5, page_mm=LETTER_MM):
    """A US Letter PDF (page_mm=(210, 297) for A4) of a canvas (layout.render, or a picture from
    picture.project_picture), at actual size: as many sheets per page as fit, centered on the page, each
    in a cut line with its number. Pages go front, back, front, back: print double-sided at 100% (not
    "fit to page"), flipping on the long edge; each back page puts the sheets where their fronts are, as
    seen from behind. Returns the pages."""
    from PIL import Image, ImageDraw, ImageFont
    px = lambda mm: int(round(mm / 25.4 * dpi))
    canvas = np.clip(np.asarray(canvas, np.float32), 0, 1)
    rgb = canvas if canvas.ndim == 3 else np.repeat(canvas[..., None], 3, -1)
    S, H = layout.sheet_mm, rgb.shape[0]
    side_px = H // layout.sheets
    W, Hp = px(page_mm[0]), px(page_mm[1])
    label = 6 if layout.sheets > 1 else 0                   # room for each sheet's number under it
    cols = max(1, int((page_mm[0] - 2 * margin_mm + gap_mm) // (S + gap_mm)))
    rows = max(1, int((page_mm[1] - 2 * margin_mm - label + gap_mm) // (S + gap_mm)))
    per = cols * rows
    try:
        font = ImageFont.load_default(size=px(3))
    except TypeError:
        font = None
    x0 = (page_mm[0] - (cols * S + (cols - 1) * gap_mm)) / 2
    pages = []
    for start in range(0, layout.sheets, per):
        used = -(-min(per, layout.sheets - start) // cols)      # rows on this page
        y0 = (page_mm[1] - (used * S + (used - 1) * gap_mm) - label) / 2
        for side in (0, 1):
            page = Image.new("RGB", (W, Hp), "white")
            draw = ImageDraw.Draw(page)
            for k, j in enumerate(range(start, min(start + per, layout.sheets))):
                c, r = k % cols, k // cols
                if side == 1:
                    c = cols - 1 - c                            # flipped on the long edge
                x, y = x0 + c * (S + gap_mm), y0 + r * (S + gap_mm)
                part = rgb[j * side_px:(j + 1) * side_px, side * side_px:(side + 1) * side_px]
                img = Image.fromarray((part * 255).astype(np.uint8)).resize((px(S), px(S)), Image.LANCZOS)
                page.paste(img, (px(x), px(y)))
                draw.rectangle([px(x) - 2, px(y) - 2, px(x + S) + 1, px(y + S) + 1], outline=(110, 110, 110), width=2)
                if layout.sheets > 1:
                    draw.text((px(x), px(y + S) + 3), f"{j + 1}{'' if side == 0 else ' (back)'}", fill=(90, 90, 90), font=font)
            pages.append(page)
    pages[0].save(path, resolution=dpi, save_all=True, append_images=pages[1:])
    return pages


def save_pdf(layout, path, px_mm=12):
    """The calibration sheets as a US Letter PDF (print_pages): every sheet's front and back."""
    return print_pages(render(layout, px_mm), layout, path, px_mm * 25.4)
