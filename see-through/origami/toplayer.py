"""Front-lit view of a folded model: only the frontmost layer's print is visible.

This is what folding ALONE gives you (opaque paper, or no light behind).  Used
 - by scripts/ablation.py to show it next to the backlit view, and
 - by the sampler (--top_w) to push the folded image OFF the front layer, so it
   only exists as the product of the stack.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .facets import OrigamiModel, apply, inside_convex


def top_grid(model: OrigamiModel, N: int, back: bool = False, return_index: bool = False):
    """(grid (1,N,N,2) in [-1,1] sheet coords, mask (1,1,N,N)) of the frontmost facet per pixel.
    back=True: the rearmost facet instead (what you see from behind; mirror the frame yourself)."""
    q = model.frame_points(N, N).reshape(-1, 2)
    g = np.zeros((N * N, 2), np.float32)
    topz = np.full(N * N, -1e9)
    hit = np.zeros(N * N, bool)
    idx = np.full(N * N, -1)
    for i, f in enumerate(model.facets()):
        z = -f.z if back else f.z
        upd = inside_convex(f.plane_poly(), q) & (z > topz)
        if not upd.any():
            continue
        g[upd] = apply(np.linalg.inv(f.A), q[upd]) * 2 - 1
        topz[upd] = z
        idx[upd] = i
        hit |= upd
    if return_index:
        return torch.from_numpy(g.reshape(1, N, N, 2)), torch.from_numpy(hit.reshape(1, 1, N, N)).float(), idx.reshape(N, N)
    return torch.from_numpy(g.reshape(1, N, N, 2)), torch.from_numpy(hit.reshape(1, 1, N, N)).float()


def render_top(sheet: torch.Tensor, grid: torch.Tensor, mask: torch.Tensor, background: float = 1.0) -> torch.Tensor:
    s = F.avg_pool2d(sheet, 2) if sheet.shape[-1] >= 2 * grid.shape[1] else sheet  # anti-alias
    v = F.grid_sample(s, grid, mode="bilinear", align_corners=False)
    return v * mask + background * (1 - mask)


def _lp(x, k):
    return F.avg_pool2d(torch.log(x.mean(1, keepdim=True) + 1e-3), k)


def top_penalty(grid, mask, target, scales=(4, 16)):
    """Returns f(sheet) = mean squared correlation between the front layer and the
    folded target (low-passed log luminance, inside the paper)."""
    tq = [(_lp(target, k), F.avg_pool2d(mask, k) > 0.99) for k in scales]

    def f(S):
        top = render_top(S, grid, mask)
        tot = 0.0
        for k, (b, m) in zip(scales, tq):
            a = _lp(top, k)[m]
            bb = b[m]
            a, bb = a - a.mean(), bb - bb.mean()
            c = (a * bb).mean() / (a.std() * bb.std() + 1e-6)
            tot = tot + c**2
        return tot / len(scales)

    return f
