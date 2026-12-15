"""The origami whale (side view, head left, tail up).

  1. Kite base: fold two adjacent edges of the square in to the diagonal (2 folds).
  2. Fold the blunt corner in (the head).
  3. Fold in half along the diagonal (the whale's back).
  4. Fold the corner of each flap down so it pokes out below the belly: the fins (2 folds).
  5. Fold the tail tip up.
7 folds; 2 to 8 layers of paper.
All folds are simple folds; each fin crease crosses only its flap's two free edges.
"""
from __future__ import annotations

import math

import numpy as np

from .facets import Face, OFold, OrigamiModel, S2

C22, S22 = math.cos(math.radians(22.5)), math.sin(math.radians(22.5))
# whale coordinates: tail tip at the origin, belly along -X (head to the left), up = -Y
WHALE = Face(M=(0.0, 0.0), ex=(-C22, -S22), ey=(S22, -C22))
WHALE_DIAG = Face(M=(0.5, 0.5), ex=(-C22, -S22), ey=(S22, -C22))  # same turn, centred on the sheet (for diagrams)
UNFOLDED = Face(M=(0.5, 0.5), ex=(S2, -S2), ey=(S2, S2))  # diamond, tail corner on top, fold-symmetry line vertical

# design parameters, picked by eye from renders of the folded outline
HEAD_K, FIN_A, FIN_B, TAIL_T, TAIL_TH = 1.707, 0.40, 0.38, 0.45, 42.0


def _stages(head_k=HEAD_K, fin_a=FIN_A, fin_b=FIN_B, tail_t=TAIL_T, tail_th=TAIL_TH):
    W = WHALE
    kite = [OFold((0.0, 0.0), (S22, -C22), "kite_a"), OFold((0.0, 0.0), (-C22, S22), "kite_b")]
    head = [OFold((head_k / 2, head_k / 2), (1.0, 1.0), "head")]
    half = [OFold((0.5, 0.5), (-1.0, 1.0), "half", back=True)]  # folded backward so the flaps stay outside
    # fins: corner of each kite flap (on the back) folded down across a crease joining its two free edges
    cf = np.array([-C22, -S22])  # flap corner in whale coords (sheet point (0.707, 0.707))
    hb = np.array([-(C22 + (math.sqrt(2) - 1) * S22), 0.0])  # head-belly corner
    p1 = cf + fin_a * np.array([C22, S22])  # along the back toward the tail
    p2 = cf + fin_b * (hb - cf) / np.linalg.norm(hb - cf)
    q, n = W.line(tuple(p1), tuple(p2), tuple(cf))
    fins = [OFold(q, n, "fin_a", only="kite_a"), OFold(q, n, "fin_b", only="kite_b", back=True)]  # this flap is on the far side
    th = math.radians(tail_th)
    bt = np.array([-tail_t, 0.0])
    q2, n2 = W.line(tuple(bt), tuple(bt + np.array([math.cos(th), -math.sin(th)])), (0.0, 0.0))
    tail = [OFold(q2, n2, "tail", skip=("fin_a", "fin_b"))]  # the fins hang free; only the tail is folded
    return [kite, head, half, fins, tail]


STEPS = [
    "Fold the two edges that meet at the tail corner in to the diagonal crease (a kite shape).",
    "Fold the blunt corner in to where the two flaps meet: the head.",
    "Fold the kite in half along the diagonal, flaps on the outside. The fold is the whale's back.",
    "Fold the top corner of each flap down along the marked crease so it pokes out below the belly: the fins (one each side).",
    "Fold the tail tip up along the marked crease.",
]


def _decorate(m: OrigamiModel) -> OrigamiModel:
    m.steps = STEPS[: len(m.stages)] if m.stages else ["Hold the unfolded sheet as a diamond, printed side facing you."]
    m.face = WHALE_DIAG
    m.diag_frame = (0.0, 0.0, 1.5)
    m.unfolded_frame = UNFOLDED.frame(0.0, 0.0, math.sqrt(2.0))
    m.subject = "the whale"
    m.step_names = ["1 kite base", "2 head", "3 fold in half", "4 fins", "5 tail"]
    return m


def _auto_frame(m: OrigamiModel, margin=1.08):
    W = WHALE
    pts = np.concatenate([f.plane_poly() for f in m.facets()])
    x, y = pts @ W.ex, pts @ W.ey
    side = max(x.max() - x.min(), y.max() - y.min()) * margin
    return W.frame((x.min() + x.max()) / 2, (y.min() + y.max()) / 2, side)


def whale(**kw) -> OrigamiModel:
    m = OrigamiModel("whale", _stages(**kw), description="The origami whale: kite base, head, half fold, fins, tail (7 folds).")
    m.origin, m.ex, m.ey = _auto_frame(m)
    return _decorate(m)


def whale_unfolded() -> OrigamiModel:
    m = OrigamiModel("whale_unfolded", [], description="The unfolded sheet, held as a diamond (tail corner on top).")
    m.origin, m.ex, m.ey = UNFOLDED.frame(0.0, 0.0, math.sqrt(2.0))
    return _decorate(m)
