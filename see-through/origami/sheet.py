"""The printable sheet: parameterisation + projection solver.

The sheet is a transmittance image S in [s_min, 1] (s_min > 0 because even the
darkest ink lets some light through, and it keeps 4-layer views from going
pitch black).  We optimise unconstrained logits z with S = s_min + (1-s_min)*sigmoid(z).

`project()` finds the sheet whose folded renders best match a set of target
images (one per fold state).  This is the step that couples all the views
together through one physical piece of paper.
"""
from __future__ import annotations

import torch

from .folds import FoldRenderer


class Sheet(torch.nn.Module):
    def __init__(self, size: int, s_min: float = 0.05, init: float = 0.75, device: str = "cpu"):
        super().__init__()
        self.s_min = s_min
        p = (init - s_min) / (1 - s_min)
        z0 = torch.logit(torch.tensor(p)).item()
        self.z = torch.nn.Parameter(torch.full((1, 3, size, size), z0, device=device))

    def forward(self) -> torch.Tensor:
        return self.s_min + (1 - self.s_min) * torch.sigmoid(self.z)


def exposure_gains(views: list[torch.Tensor], mode: str, target_mean: float = 0.45, max_gain: float = 6.0) -> list[float]:
    """Per-view exposure (camera auto-exposure / brighter lightbox).

    'none' : physical brightness, no compensation
    'auto' : scale each view so its mean brightness ~ target_mean (never darken)
    """
    if mode == "none":
        return [1.0 for _ in views]
    gains = []
    for v in views:
        m = v.detach().mean().item()
        gains.append(float(min(max(target_mean / max(m, 1e-4), 1.0), max_gain)))
    return gains


def project(
    sheet: Sheet,
    renderer: FoldRenderer,
    targets: list[torch.Tensor],
    gains: list[float],
    weights: list[float] | None = None,
    iters: int = 30,
    lr: float = 0.08,
    opt: torch.optim.Optimizer | None = None,
    extra=None,
) -> torch.optim.Optimizer:
    """Update the sheet so  gain_k * render_k(sheet) ~ target_k  for all k.

    Warm-started from the current sheet; returns the optimiser so its moment
    estimates carry over between diffusion steps.
    """
    K = len(targets)
    weights = weights or [1.0] * K
    if opt is None:
        opt = torch.optim.Adam(sheet.parameters(), lr=lr, betas=(0.9, 0.99))
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        S = sheet()
        loss = 0.0
        for k in range(K):
            v = renderer.render_one(S, k) * gains[k]
            # what you see saturates at white, but keep the gradient (straight-through):
            # an over-bright spot that should be darker can still get darker
            v = v - (v - 1.0).clamp(min=0).detach()
            loss = loss + weights[k] * ((v - targets[k]) ** 2).mean()
        if extra is not None:  # extra(sheet) -> scalar penalty (e.g. keep the folded image off the front layer)
            loss = loss + extra(S)
        loss.backward()
        opt.step()
    return opt


@torch.no_grad()
def render_views(sheet_img: torch.Tensor, renderer: FoldRenderer, gains: list[float] | None = None) -> list[torch.Tensor]:
    views = renderer(sheet_img)
    if gains is None:
        return views
    return [(v * g).clamp(0, 1) for v, g in zip(views, gains)]


def load_sheet(run_dir, robust: bool = False) -> torch.Tensor:
    """Load a run's sheet: full-precision sheet.pt if present, else sheet.png.
    robust=True prefers sheet_robust.* (misfold-robust version from scripts/robustify.py)."""
    from pathlib import Path

    import numpy as np
    from PIL import Image

    run_dir = Path(run_dir)
    if robust:
        if (run_dir / "sheet_robust.pt").exists():
            return torch.load(run_dir / "sheet_robust.pt")
        if (run_dir / "sheet_robust.png").exists():
            arr = np.asarray(Image.open(run_dir / "sheet_robust.png").convert("RGB")).astype(np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)[None]
    if (run_dir / "sheet.pt").exists():
        return torch.load(run_dir / "sheet.pt")
    arr = np.asarray(Image.open(run_dir / "sheet.png").convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)[None]
