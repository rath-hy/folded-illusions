"""Facet-based origami engine: real origami models, not just whole-sheet folds.

`folds.py` can only do folds that go through every layer on one side of a
line.  Real models need folds that move only some flaps (a pleat: fold a
corner down, then fold just that flap's tip back up).  Here the paper is a set
of convex FACETS.  Each facet remembers:

  poly : its outline on the unfolded sheet (sheet coords, unit square)
  A    : the rigid motion (3x3 affine, rotation/reflection + shift) that puts
         it where it currently lies on the table ("plane" coords)
  z    : stacking order (higher = nearer the viewer)
  tags : which folds have moved it (so a later fold can say "only that flap")

A fold reflects every selected facet's part on the moving side of a line.  For
the backlit view we don't need layer order: the light passes through every
facet covering a point, so the view is the product of their transmittances.
`layers()` returns the same arrays as `FoldState.layers()`, so the existing
renderer, sampler and robustifier work unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

S2 = 1.0 / np.sqrt(2.0)


# ----------------------------------------------------------------------------
# small geometry helpers
# ----------------------------------------------------------------------------
def apply(A: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ A[:2, :2].T + A[:2, 2]


def reflection(p, n) -> np.ndarray:
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    p = np.asarray(p, float)
    R = np.eye(3)
    R[:2, :2] = np.eye(2) - 2 * np.outer(n, n)
    R[:2, 2] = 2 * (p @ n) * n
    return R


def clip_halfplane(poly: np.ndarray, nrm: np.ndarray, c: float) -> np.ndarray:
    """Keep the part of a convex polygon with  x . nrm <= c  (Sutherland-Hodgman)."""
    out = []
    d = poly @ nrm - c
    N = len(poly)
    for i in range(N):
        a, b, da, db = poly[i], poly[(i + 1) % N], d[i], d[(i + 1) % N]
        if da <= 0:
            out.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            out.append(a + t * (b - a))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))


def area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


@dataclass
class Facet:
    poly: np.ndarray  # sheet coords
    A: np.ndarray  # sheet -> plane
    z: float = 0.0
    tags: frozenset = frozenset()

    def plane_poly(self) -> np.ndarray:
        return apply(self.A, self.poly)


@dataclass
class OFold:
    """Valley/mountain fold along the line through `p` with normal `n` (plane
    coords).  Facet parts with (x - p).n > 0 move.  `only` = a fold label: if
    set, only facets that fold moved are affected (fold just that flap)."""

    p: tuple
    n: tuple
    label: str
    only: str | None = None
    skip: tuple = ()  # facets moved by any of these folds stay put (e.g. fold the face behind, not the ears)
    note: str = ""
    back: bool = False  # True = fold AWAY from the viewer (mountain): the moved part lands underneath.
    #                     Same picture against the light (layer order does not matter there), but it
    #                     decides which layer is in front, i.e. what you see with no light behind.


# ----------------------------------------------------------------------------
# the model
# ----------------------------------------------------------------------------
@dataclass
class OrigamiModel:
    name: str
    stages: list  # list of stages; each stage = list of OFold done at the same time
    origin: tuple = (0.0, 0.0)  # output frame in plane coords
    ex: tuple = (1.0, 0.0)
    ey: tuple = (0.0, 1.0)
    description: str = ""
    steps: list = field(default_factory=list)  # human instructions, one per stage

    def facets(self, upto: int | None = None) -> list[Facet]:
        fs = [Facet(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), np.eye(3), 0.0, frozenset())]
        for stage in self.stages[: len(self.stages) if upto is None else upto]:
            fs = fold_stage(fs, stage)
        return fs

    # same interface as folds.FoldState --------------------------------------
    def frame_points(self, H: int, W: int) -> np.ndarray:
        a = (np.arange(W) + 0.5 + 1.2345e-4) / W
        b = (np.arange(H) + 0.5 + 2.7183e-4) / H
        A_, B_ = np.meshgrid(a, b)
        o, ex, ey = (np.asarray(v, float) for v in (self.origin, self.ex, self.ey))
        return o + A_[..., None] * ex + B_[..., None] * ey

    def layers(self, H: int, W: int, max_layers: int = 12):
        q = self.frame_points(H, W).reshape(-1, 2)
        coords = np.zeros((max_layers, q.shape[0], 2), np.float64)
        mask = np.zeros((max_layers, q.shape[0]), bool)
        count = np.zeros(q.shape[0], np.int64)
        for f in self.facets():
            P = f.plane_poly()
            inside = inside_convex(P, q)
            if not inside.any():
                continue
            idx = np.nonzero(inside)[0]
            k = count[idx]
            if k.max() >= max_layers:
                raise ValueError(f"more than {max_layers} layers in {self.name}")
            Ainv = np.linalg.inv(f.A)
            s = apply(Ainv, q[idx])
            coords[k, idx] = np.clip(s, 0, 1)
            mask[k, idx] = True
            count[idx] += 1
        L = max(int(count.max()), 1)
        return coords[:L].reshape(L, H, W, 2), mask[:L].reshape(L, H, W)


def inside_convex(P: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Points q (M,2) inside convex polygon P (either winding)."""
    e = np.roll(P, -1, axis=0) - P  # edges
    rel = q[None, :, :] - P[:, None, :]  # (N, M, 2)
    cross = e[:, None, 0] * rel[..., 1] - e[:, None, 1] * rel[..., 0]
    return np.all(cross >= -eps, axis=0) | np.all(cross <= eps, axis=0)


def fold_stage(fs: list[Facet], stage: list[OFold]) -> list[Facet]:
    """Apply the folds of one stage simultaneously (their moving regions are
    disjoint).  A part moved by one fold in this stage is not touched by the
    others."""
    zmax = max(f.z for f in fs)
    zmin = min(f.z for f in fs)
    moved_all, rest = [], fs
    for fd in stage:
        n = np.asarray(fd.n, float)
        n = n / np.linalg.norm(n)
        p = np.asarray(fd.p, float)
        R = reflection(p, n)
        nxt, moved = [], []
        for f in rest:
            if (fd.only is not None and fd.only not in f.tags) or (fd.skip and f.tags & set(fd.skip)):
                nxt.append(f)
                continue
            # the fold line pulled back into this facet's sheet coords
            Al, At = f.A[:2, :2], f.A[:2, 2]
            ns = Al.T @ n
            c = (p - At) @ n
            keep = clip_halfplane(f.poly, ns, c)
            mv = clip_halfplane(f.poly, -ns, -c)
            if len(keep) and area(keep) > 1e-12:
                nxt.append(Facet(keep, f.A, f.z, f.tags))
            if len(mv) and area(mv) > 1e-12:
                moved.append(Facet(mv, R @ f.A, f.z, f.tags | {fd.label}))
        if moved and fd.back:  # folded away from the viewer: moved flaps land underneath, in reversed order
            zl = min(m.z for m in moved)
            for m in moved:
                m.z = zmin - 1 - (m.z - zl)
            zmin = min(m.z for m in moved)
        elif moved:  # moved flaps land on top, in reversed order
            zm = max(m.z for m in moved)
            for m in moved:
                m.z = zmax + 1 + (zm - m.z)
            zmax = max(m.z for m in moved)
        moved_all += moved
        rest = nxt
    return rest + moved_all


# ----------------------------------------------------------------------------
# helpers to build models in "face" coordinates
# ----------------------------------------------------------------------------
class Face:
    """A rotated coordinate system on the table: plane = M + x*ex + y*ey."""

    def __init__(self, M, ex, ey):
        self.M, self.ex, self.ey = (np.asarray(v, float) for v in (M, ex, ey))

    def pt(self, x, y):
        return tuple(self.M + x * self.ex + y * self.ey)

    def vec(self, x, y):
        return tuple(x * self.ex + y * self.ey)

    def line(self, a, b, moving_side_point):
        """Fold line through face points a, b; normal points at the side holding
        `moving_side_point` (face coords)."""
        A, B, C = (np.asarray(self.pt(*v)) for v in (a, b, moving_side_point))
        d = B - A
        n = np.array([-d[1], d[0]])
        if (C - A) @ n < 0:
            n = -n
        return tuple(A), tuple(n / np.linalg.norm(n))

    def frame(self, cx, cy, side, flip=False):
        """Square output frame centred on face point (cx, cy) with given side.
        flip=True turns the view 180 degrees (face upside down)."""
        sgn = -1.0 if flip else 1.0
        ex, ey = sgn * self.ex * side, sgn * self.ey * side
        c = self.M + cx * self.ex + cy * self.ey
        o = c - 0.5 * ex - 0.5 * ey
        return tuple(o), tuple(ex), tuple(ey)


# After the diagonal fold the paper is a triangle with its right-angle corner at
# sheet (1, 0).  APEX_UP puts that corner at the top: origin at the middle of the
# long (folded) bottom edge, x to the viewer's right, y down.  Apex = (0, -H),
# bottom corners = (+-H, 0), H = 1/sqrt(2).
APEX_UP = Face(M=(0.5, 0.5), ex=(S2, S2), ey=(-S2, S2))
FOX_FACE = APEX_UP
