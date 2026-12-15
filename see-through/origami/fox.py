"""The origami fox face, as fold states the renderer can use.

Folding sequence (every crease checked foldable by scripts/design_fox2.py):
  1. Fold the square in half along the diagonal -> a triangle.
     Stood on its point (apex up) this is the MOUNTAIN view (2 layers).
  2. Turn it point-down.  Fold both top corners down to the bottom point -> a diamond.
  3. Fold each flap's tip back up so it pokes out at the top -> the EARS.
  4. Fold the top point down behind (the ears stay in front) -> flat forehead.
     This is the FOX view.
"""
from __future__ import annotations

import numpy as np

from .facets import Face, OFold, OrigamiModel, S2

H = float(np.sqrt(0.5))
CHIN_DOWN = Face(M=(0.5, 0.5), ex=(-S2, -S2), ey=(S2, -S2))  # forehead edge on top, chin = (0, H)
_C = np.array([0.0, H])
_ER = np.array([H / 2, H / 2])

# chosen design (scripts/design_fox2.py, candidate f0)
EAR_UY, EAR_T, FOREHEAD_H = 0.225, 0.05, 0.112


def _stages(uy=EAR_UY, t=EAR_T, h=FOREHEAD_H):
    F = CHIN_DOWN
    diag = OFold((0.5, 0.5), (-1, 1), "diagonal", note="Fold the square in half along the diagonal.")
    corners, ears = [], []
    for side, tag in ((+1, "r"), (-1, "l")):
        q, n = F.line((0.0, 0.0), (side * H / 2, H / 2), (side * H, 0.0))
        corners.append(OFold(q, n, f"corner_{tag}"))
        u = np.array([0.0, uy])
        w = _ER + t * (_C - _ER)
        q, n = F.line((side * u[0], u[1]), (side * w[0], w[1]), (0.0, H))
        ears.append(OFold(q, n, f"ear_{tag}", only=f"corner_{tag}"))
    q, n = F.line((-1.0, h), (1.0, h), (0.0, 0.0))
    forehead = [OFold(q, n, "forehead", skip=("ear_r", "ear_l"))]
    return [[diag], corners, ears, forehead]


def _auto_frame(model: OrigamiModel, face: Face, flip: bool, margin: float = 1.10):
    """Square frame around the folded paper's outline, in face coordinates."""
    pts = np.concatenate([f.plane_poly() for f in model.facets()])
    rel = pts - face.M
    x, y = rel @ face.ex, rel @ face.ey
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    side = max(x.max() - x.min(), y.max() - y.min()) * margin
    return face.frame(cx, cy, side, flip=flip)


def fox_mountain() -> OrigamiModel:
    st = _stages()[:1]
    m = OrigamiModel("fox_mountain", st, description="Fold in half on the diagonal; stand it on its long edge, point up (2 layers).",
                     steps=["Fold the square in half along the diagonal. Stand the triangle point-up."])
    m.origin, m.ex, m.ey = _auto_frame(m, CHIN_DOWN, flip=True)
    return m


def fox_diamond() -> OrigamiModel:
    st = _stages()[:2]
    m = OrigamiModel("fox_diamond", st, description="Triangle point-down, both top corners folded to the bottom point (4 layers).")
    m.origin, m.ex, m.ey = _auto_frame(m, CHIN_DOWN, flip=False)
    return m


def fox_face() -> OrigamiModel:
    st = _stages()
    m = OrigamiModel("fox_face", st, description="The origami fox face: ears up, pointed chin, forehead folded behind.",
                     steps=[
                         "Fold the square in half along the diagonal.",
                         "Turn it point-down. Fold both top corners down to the bottom point (a diamond).",
                         "Fold each flap's tip back up along the marked crease so it pokes out at the top: the ears.",
                         "Fold the top point down behind along the marked crease (keep the ears in front).",
                     ])
    m.origin, m.ex, m.ey = _auto_frame(m, CHIN_DOWN, flip=False)
    return m


def fox_face2() -> OrigamiModel:
    """Fox face WITHOUT the forehead fold: pointed forehead between the ears.
    Removes the 8-layer (nearly black) forehead triangle; max 6 layers."""
    st = _stages()[:3]
    m = OrigamiModel("fox_face2", st, description="The origami fox face (3 folds): ears up, pointed chin and forehead.",
                     steps=[
                         "Fold the square in half along the diagonal.",
                         "Turn it point-down. Fold both top corners down to the bottom point (a diamond).",
                         "Fold each flap's tip back up along the marked crease so it pokes out at the top: the ears.",
                     ])
    m.origin, m.ex, m.ey = _auto_frame(m, CHIN_DOWN, flip=False)
    return m


def fox_face3() -> OrigamiModel:
    """Fox face, 3 folds, gentler ear crease (uy=0.175, t=0.02): thinner 6-layer
    bands over the eyes than fox_face2 (about 13% of the face vs 18%)."""
    st = _stages(uy=0.175, t=0.02)[:3]
    m = OrigamiModel("fox_face3", st, description="The origami fox face (3 folds), thinner dark bands.",
                     steps=[
                         "Fold the square in half along the diagonal.",
                         "Turn it point-down. Fold both top corners down to the bottom point (a diamond).",
                         "Fold each flap's tip back up along the marked crease so it pokes out at the top: the ears.",
                     ])
    m.origin, m.ex, m.ey = _auto_frame(m, CHIN_DOWN, flip=False)
    return m


def fox_unfolded() -> OrigamiModel:
    """The unfolded sheet held as a DIAMOND, turned the way the fox will face.
    The fox fold makes the sheet mirror-symmetric about the anti-diagonal; in this
    view that mirror line is vertical, so a left-right symmetric scene fits it."""
    m = OrigamiModel("fox_unfolded", [], description="The unfolded sheet, held as a diamond.",
                     steps=["Hold the unfolded sheet as a diamond, printed side facing you."])
    m.origin, m.ex, m.ey = CHIN_DOWN.frame(0.0, 0.0, float(np.sqrt(2.0)) * 1.0)
    return m
