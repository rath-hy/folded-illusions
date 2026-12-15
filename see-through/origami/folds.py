"""
Fold geometry + differentiable backlit renderer for origami illusions.

Coordinate convention
---------------------
The sheet lives in the unit square, (u, v) in [0, 1]^2, with u = column
(left -> right) and v = row (top -> bottom), same as image coordinates.

A fold is a reflection across a line.  Every point on the "moving" side of
the line is reflected onto the "keep" side; points already on the keep side
stay put.  A *fold state* is a sequence of folds plus an output frame (the
square you look at after folding).

Physics (backlit translucent paper)
-----------------------------------
When the folded stack is held over a light, light passes through every
layer, so the transmittance you see at a point is the PRODUCT of the
transmittance of every layer of paper stacked there.  Multiplication is
commutative, so we don't need to track which layer is on top - only which
sheet locations are stacked over each output point.  A flipped flap is
mirrored geometrically, which the reflection already accounts for.
"""
from __future__ import annotations

import os

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
@dataclass
class Fold:
    """Reflection across the line through `point` with unit normal `normal`.

    Points with (x - point) . normal > 0 are on the moving side and get
    folded over onto the other side.
    """

    point: tuple[float, float]
    normal: tuple[float, float]
    label: str = ""

    def __post_init__(self):
        n = np.asarray(self.normal, dtype=np.float64)
        self._n = n / np.linalg.norm(n)
        self._p = np.asarray(self.point, dtype=np.float64)

    def signed_dist(self, x: np.ndarray) -> np.ndarray:
        return (x - self._p) @ self._n

    def reflect(self, x: np.ndarray) -> np.ndarray:
        d = self.signed_dist(x)[..., None]
        return x - 2.0 * d * self._n


@dataclass
class FoldState:
    """A sequence of folds and the square output frame you view afterwards.

    The output frame maps output pixel coords (a, b) in [0,1]^2
    (a = column, b = row) to sheet coords   origin + a * ex + b * ey.
    """

    name: str
    folds: list[Fold]
    origin: tuple[float, float] = (0.0, 0.0)
    ex: tuple[float, float] = (1.0, 0.0)
    ey: tuple[float, float] = (0.0, 1.0)
    description: str = ""

    def frame_points(self, H: int, W: int) -> np.ndarray:
        """Sheet coordinates of the centre of every output pixel, (H, W, 2)."""
        # Tiny irrational jitter so no pixel centre lands exactly on a seam
        # where two flaps meet (measure-zero, but it double-counts a layer).
        a = (np.arange(W) + 0.5 + 1.2345e-4) / W
        b = (np.arange(H) + 0.5 + 2.7183e-4) / H
        A, B = np.meshgrid(a, b)  # (H, W)
        o, ex, ey = (np.asarray(v, dtype=np.float64) for v in (self.origin, self.ex, self.ey))
        return o + A[..., None] * ex + B[..., None] * ey

    def layers(self, H: int, W: int, eps: float = 1e-9):
        """Enumerate the sheet locations stacked over each output pixel.

        Returns
        -------
        coords : (L, H, W, 2) float array of sheet (u, v) for each layer
        mask   : (L, H, W) bool, True where that layer exists
        L is the max number of layers anywhere in the view.
        """
        pts = self.frame_points(H, W)
        # Each branch = (current point, still-valid mask).  Undo folds in
        # reverse order: a point p after fold k came either from p itself
        # (if p was on the keep side) or from reflect_k(p).
        branches = [(pts, np.ones(pts.shape[:2], dtype=bool))]
        for fold in reversed(self.folds):
            new = []
            for x, valid in branches:
                d = fold.signed_dist(x)
                on_keep = d <= eps  # point must lie on keep side after fold
                v_id = valid & on_keep
                v_ref = valid & on_keep & (np.abs(d) > eps)  # on-the-line -> no duplicate
                new.append((x, v_id))
                new.append((fold.reflect(x), v_ref))
            branches = new
        coords, masks = [], []
        for x, valid in branches:
            inside = (x[..., 0] >= -eps) & (x[..., 0] <= 1 + eps) & (x[..., 1] >= -eps) & (x[..., 1] <= 1 + eps)
            m = valid & inside
            if m.any():
                coords.append(np.clip(x, 0.0, 1.0))
                masks.append(m)
        coords = np.stack(coords)  # (B, H, W, 2)
        masks = np.stack(masks)  # (B, H, W)
        # Compact: move valid layers to the front of the layer axis.
        order = np.argsort(~masks, axis=0, kind="stable")
        coords = np.take_along_axis(coords, order[..., None], axis=0)
        masks = np.take_along_axis(masks, order, axis=0)
        L = int(masks.sum(0).max())
        return coords[:L], masks[:L]


# ----------------------------------------------------------------------------
# Fold library (square sheet)
# ----------------------------------------------------------------------------
S2 = 1.0 / math.sqrt(2.0)


def flat() -> FoldState:
    return FoldState("flat", [], description="Unfolded sheet (1 layer).")


def blintz() -> FoldState:
    """All four corners folded to the centre.  Result is a diamond of half the
    area, covered everywhere by exactly 2 layers.  We view it rotated 45
    degrees so it reads as an upright square."""
    folds = [
        Fold((0.25, 0.25), (-S2, -S2), "top-left corner to centre"),
        Fold((0.75, 0.25), (S2, -S2), "top-right corner to centre"),
        Fold((0.75, 0.75), (S2, S2), "bottom-right corner to centre"),
        Fold((0.25, 0.75), (-S2, S2), "bottom-left corner to centre"),
    ]
    return FoldState(
        "blintz",
        folds,
        origin=(0.0, 0.5),  # left vertex of the diamond -> top-left of view
        ex=(0.5, -0.5),
        ey=(0.5, 0.5),
        description="Fold all 4 corners to the centre (2 layers); turn 45 deg.",
    )


def quarter() -> FoldState:
    """Fold in half (left onto right), then in half again (top onto bottom)."""
    folds = [
        Fold((0.5, 0.0), (-1.0, 0.0), "left half onto right half"),
        Fold((0.0, 0.5), (0.0, -1.0), "top half onto bottom half"),
    ]
    return FoldState(
        "quarter",
        folds,
        origin=(0.5, 0.5),
        ex=(0.5, 0.0),
        ey=(0.0, 0.5),
        description="Fold in half, then in half again (4 layers).",
    )


def cupboard2() -> FoldState:
    """'Cupboard' fold both ways: left & right edges to the centre line, then
    top & bottom edges to the centre line.  Same size as `quarter` (4 layers)
    but it stacks completely different parts of the sheet."""
    folds = [
        Fold((0.25, 0.0), (-1.0, 0.0), "left edge to centre"),
        Fold((0.75, 0.0), (1.0, 0.0), "right edge to centre"),
        Fold((0.0, 0.25), (0.0, -1.0), "top edge to centre"),
        Fold((0.0, 0.75), (0.0, 1.0), "bottom edge to centre"),
    ]
    return FoldState(
        "cupboard2",
        folds,
        origin=(0.25, 0.25),
        ex=(0.5, 0.0),
        ey=(0.0, 0.5),
        description="Fold all 4 edges to the centre lines (4 layers).",
    )


def half_book() -> FoldState:
    """Fold left half onto right half; view the right half (1:2 portrait),
    exposed here as a square crop of its middle for square diffusion models."""
    folds = [Fold((0.5, 0.0), (-1.0, 0.0), "left half onto right half")]
    return FoldState(
        "half_book_crop",
        folds,
        origin=(0.5, 0.25),
        ex=(0.5, 0.0),
        ey=(0.0, 0.5),
        description="Fold in half like a book; middle square of the result (2 layers).",
    )


LIBRARY = {f().name: f for f in (flat, blintz, quarter, cupboard2, half_book)}


def _register_origami():
    # real origami models (facet engine) share the same interface
    from .fox import fox_diamond, fox_face, fox_face2, fox_face3, fox_mountain, fox_unfolded

    for f in (fox_unfolded, fox_mountain, fox_diamond, fox_face, fox_face2, fox_face3):
        LIBRARY[f().name] = f
    from .whale import whale, whale_unfolded

    for f in (whale, whale_unfolded):
        LIBRARY[f().name] = f


_register_origami()


def get_states(names: list[str]) -> list[FoldState]:
    return [LIBRARY[n]() for n in names]


# ----------------------------------------------------------------------------
# Differentiable renderer
# ----------------------------------------------------------------------------
class FoldRenderer(torch.nn.Module):
    """Renders the backlit view of a sheet for a list of fold states.

    sheet: (1, 3, Hs, Ws) transmittance in [0, 1]
    returns list of (1, 3, H, W) views (product over stacked layers).

    `supersample` renders at k x resolution then box-filters, which mimics
    the eye/camera integrating over each pixel (anti-aliasing).
    `paper_t` is the bare paper's transmittance per layer (1.0 = ideal).
    """

    def __init__(self, states: list[FoldState], out_size: int = 512, supersample: int = 1, paper_t: float | None = None, jitter: float = 0.0):
        if paper_t is None:  # set per run by use_run_paper(); 1.0 = perfectly clear paper
            paper_t = float(os.environ.get("ORIGAMI_PAPER_T", "1.0"))
        super().__init__()
        self.states = states
        # Hand folds are never exact.  jitter = std-dev of a random offset of each
        # stacked layer, as a fraction of the sheet width (0.005 ~ 1 mm on a
        # 19 cm sheet).  Applied only while optimising (self.training).
        self.jitter = jitter
        # value shown where there is NO paper (direct light = 1.0).  Generation can
        # use 0.0 (black) so the model sees the paper's outline instead of losing
        # thin paper regions into a white background.
        self.background = 1.0
        self.out_size = out_size
        self.ss = supersample
        self.paper_t = paper_t
        R = out_size * supersample
        self.n_layers = []
        self.eff_layers = []  # mean layer count over the paper (sets exposure for shaped views)
        for i, st in enumerate(states):
            coords, mask = st.layers(R, R)
            cnt = mask.sum(0)
            self.eff_layers.append(float(cnt[cnt > 0].mean()) if (cnt > 0).any() else 1.0)
            grid = torch.from_numpy(coords * 2.0 - 1.0).float()  # grid_sample wants [-1, 1]
            self.register_buffer(f"grid_{i}", grid, persistent=False)
            self.register_buffer(f"mask_{i}", torch.from_numpy(mask).float()[:, None], persistent=False)
            self.register_buffer(f"paper_{i}", torch.from_numpy(mask.any(0)).float()[None, None], persistent=False)
            self.n_layers.append(coords.shape[0])

    def render_one(self, sheet: torch.Tensor, i: int) -> torch.Tensor:
        grid = getattr(self, f"grid_{i}")  # (L, R, R, 2)
        mask = getattr(self, f"mask_{i}")  # (L, 1, R, R)
        L = grid.shape[0]
        if self.jitter > 0 and self.training and L > 1:
            off = torch.randn(L, 1, 1, 2, device=grid.device) * (2.0 * self.jitter)
            off[0] = 0.0  # first layer is the reference; the others are misaligned relative to it
            grid = grid + off
        samp = F.grid_sample(sheet.expand(L, -1, -1, -1), grid, mode="bilinear", padding_mode="border", align_corners=False)
        layer_t = samp * self.paper_t
        layer_t = mask * layer_t + (1.0 - mask)  # missing layer = clear (lets all light through)
        view = layer_t.prod(dim=0, keepdim=True)
        if self.background != 1.0:
            paper = getattr(self, f"paper_{i}")
            view = view * paper + self.background * (1.0 - paper)
        if self.ss > 1:
            view = F.avg_pool2d(view, self.ss)
        return view

    def forward(self, sheet: torch.Tensor) -> list[torch.Tensor]:
        return [self.render_one(sheet, i) for i in range(len(self.states))]


def coverage_report(states: list[FoldState], res: int = 256) -> dict:
    """How many layers each view has, and how much of the sheet each view uses."""
    out = {}
    for st in states:
        coords, mask = st.layers(res, res)
        counts = mask.sum(0)
        out[st.name] = dict(min_layers=int(counts.min()), max_layers=int(counts.max()), mean_layers=float(counts.mean()))
    return out


def use_run_paper(cfg: dict) -> float:
    """Make every FoldRenderer built after this use the run's paper transmittance
    (pixel-value units, per layer; 1.0 for old runs that ignored the paper)."""
    t = float(cfg.get("paper_t", 1.0))
    os.environ["ORIGAMI_PAPER_T"] = str(t)
    return t
