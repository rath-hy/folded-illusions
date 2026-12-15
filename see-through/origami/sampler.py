"""Joint diffusion sampling for origami illusions ("fold-projected DDIM").

Each fold state k gets its own prompt and its own noisy latent x_t^k.  At every
denoising step:

  1. The frozen diffusion model predicts the clean image for every view
     (Tweedie / x0 estimate), P_k.
  2. PROJECT: solve for the single physical sheet S whose backlit folded
     renders best match all P_k at once (sheet.project).
  3. Re-render every view from S, encode, and use THAT as the clean-image
     estimate in the DDIM update, so every view's trajectory is pulled toward
     something one real piece of paper can produce.

Why not Visual Anagrams' noise averaging?  That trick needs each view to be an
orthogonal pixel permutation.  Folding stacks several sheet pixels into one
output pixel and multiplies them, which is not orthogonal, so we project in
image space instead.

mode="independent" is the BASELINE: sample each prompt on its own with no
projection, then solve for the best sheet once at the end.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .folds import FoldRenderer
from .models import Prior
from .sheet import Sheet, exposure_gains, project, render_views


@dataclass
class SampleConfig:
    prompts: list[str]
    negative: str = "picture frame, frame, border, framed, canvas edge, mat, text, letters, watermark, signature, blurry, low quality, collage, grid, split screen"
    steps: int = 30
    guidance: float = 7.5
    res: int = 512  # image size the diffusion model sees per view
    sheet_mult: int = 2  # sheet resolution = res * sheet_mult
    s_min: float = 0.05
    exposure: str = "fixed"  # "fixed": gain = expo_base^-(layers-1); "auto"; "none"
    expo_base: float = 0.75
    solve_iters: int = 25
    final_solve_iters: int = 300
    lr: float = 0.08
    weights: list[float] | None = None
    mode: str = "joint"  # "joint" or "independent" (baseline)
    proj_start: float = 1.0  # fraction of steps (from the start) during which projection is applied
    proj_skip: int = 0  # let the first N steps run unprojected (each view picks a layout)
    rho_min: float = 1.0  # projection strength ramps linearly rho_min -> 1 over the projected steps
    latent_delta: bool = True  # apply projection as enc(render) - enc(pred) in latent space
    warm_iters: int = 150  # solver iterations on the first projected step (sheet starts blank)
    eps_mode: str = "model"  # "model": keep UNet eps; "recompute": eps from (x_t, projected x0)
    jitter: float = 0.0  # random misfold (fraction of sheet width) used while solving -> robust to hand folding
    strength: float = 1.0  # <1: REFINE an existing sheet (init_sheet): re-noise its views to this level and denoise again
    init_gray: float = -1.0  # >=0: before sampling, set the sheet so EVERY view starts this uniform gray (layer-aware)
    background: float = 1.0  # what no-paper pixels show the model (1 = white light, 0 = black)
    anchor_gamma: float = 1.0  # <1 compresses the locked image's contrast (log domain): it then hides better in the unfolded sheet
    paper_t: float = 1.0  # bare paper transmittance per layer in pixel-value units (luminance^(1/2.2)); recorded for the other scripts
    gains: list | None = None  # explicit display gain per view (overrides `exposure`); 1/paper_t**Lmin shows the thinnest blank stack as white
    anchor_scale: float = 1.0  # multiply the locked picture (keeps it inside what the paper can pass)
    anchor_floor: float = 0.0  # lift the locked image's blacks: a' = floor + (1-floor)*a (deep blacks are what leak most)
    top_w: float = 0.0  # >0: penalise correlation between the FRONT layer and the locked image (folding alone must not show it)
    anchor_view: int = -1  # >=0: this view's target is FIXED to the image at anchor_path (no diffusion for it)
    anchor_path: str = ""
    init_sheet: str = ""  # warm-start the sheet from a saved sheet.pt
    eta: float = 0.0  # DDIM stochasticity (0 = deterministic, 1 = DDPM-like); noise helps recover from bad projections
    seed: int = 0
    snapshot_every: int = 5


@dataclass
class SampleResult:
    sheet: torch.Tensor  # (1,3,Hs,Ws) transmittance
    gains: list[float]
    model_x0: list[torch.Tensor]  # final x0 predictions per view (what the model "wanted")
    snapshots: list[tuple[int, list[torch.Tensor]]] = field(default_factory=list)
    seconds: float = 0.0


def _gains(sheet, renderer, cfg):
    """Exposure per view.  'fixed' = a set brightness per fold (like turning the
    lightbox up for thicker stacks); stable, unlike auto-exposure feedback."""
    if cfg.gains:
        return list(cfg.gains)
    if cfg.exposure == "fixed":
        return [cfg.expo_base ** -(L - 1) for L in getattr(renderer, "eff_layers", renderer.n_layers)]
    with torch.no_grad():
        return exposure_gains(renderer(sheet()), cfg.exposure)


def sample(prior: Prior, renderer: FoldRenderer, cfg: SampleConfig, log=print) -> SampleResult:
    dev = prior.device
    K = len(cfg.prompts)
    assert K == len(renderer.states), "one prompt per fold state"
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    lat = cfg.res // 8
    # anchored mode: one view's target is a fixed image; only the others are sampled
    free = [k for k in range(K) if k != cfg.anchor_view]
    anchor = None
    if cfg.anchor_view >= 0:
        import numpy as np
        from PIL import Image

        a = Image.open(cfg.anchor_path).convert("RGB").resize((cfg.res, cfg.res), Image.LANCZOS)
        anchor = torch.from_numpy(np.asarray(a).astype("float32") / 255.0).permute(2, 0, 1)[None].to(dev)
        import torch.nn.functional as Fnn

        paper = getattr(renderer, f"paper_{cfg.anchor_view}")
        paper = (Fnn.adaptive_avg_pool2d(paper, cfg.res) > 0.5).float().to(dev)
        if cfg.anchor_scale != 1.0:
            anchor = anchor * cfg.anchor_scale * paper + anchor * (1 - paper)
        if cfg.anchor_floor > 0:
            anchor = (cfg.anchor_floor + (1 - cfg.anchor_floor) * anchor) * paper + anchor * (1 - paper)
        if cfg.anchor_gamma != 1.0:
            la = torch.log(anchor.clamp(min=0.02))
            mu = (la * paper).sum() / (paper.sum() * 3)
            anchor = torch.exp(mu + cfg.anchor_gamma * (la - mu)) * paper + anchor * (1 - paper)
    if anchor is not None and cfg.gains:
        # a stack of L blank layers is the brightest that spot can be: keep the locked picture under it
        with torch.no_grad():
            cap = renderer.render_one(torch.ones(1, 3, 8, 8, device=dev), cfg.anchor_view) * cfg.gains[cfg.anchor_view]
        pm = (Fnn.adaptive_avg_pool2d(getattr(renderer, f"paper_{cfg.anchor_view}"), cfg.res) > 0.5).float().to(dev)
        over = float(((anchor > 0.97 * cap) * pm).sum() / pm.sum() / 3)
        log(f"locked picture brighter than the paper allows on {100 * over:.1f}% of it (clipped there)")
        anchor = torch.minimum(anchor, 0.97 * cap) * pm + anchor * (1 - pm)
    extra = None
    if anchor is not None and cfg.top_w > 0:
        from .toplayer import top_grid, top_penalty

        tg, tm = top_grid(renderer.states[cfg.anchor_view], cfg.res)
        pen = top_penalty(tg.to(dev), tm.to(dev), anchor)
        extra = lambda S: cfg.top_w * pen(S)  # noqa: E731
    x = torch.randn(len(free), 4, lat, lat, generator=g).to(dev)

    def full(pred):  # (len(free),3,H,W) -> (K,3,H,W) with the anchor slotted in
        if anchor is None:
            return pred
        parts = [pred[free.index(k) : free.index(k) + 1] if k in free else anchor for k in range(K)]
        return torch.cat(parts)

    cond = prior.embed([cfg.prompts[k] for k in free])
    uncond = prior.embed([cfg.negative])
    sch = prior.scheduler
    sch.set_timesteps(cfg.steps)
    ts = sch.timesteps.tolist()

    renderer.background = cfg.background
    sheet = Sheet(cfg.res * cfg.sheet_mult, s_min=cfg.s_min, device=dev)
    if cfg.init_sheet:
        import torch.nn.functional as Fnn

        s0 = torch.load(cfg.init_sheet).to(dev)
        if s0.shape[-1] != sheet.z.shape[-1]:
            s0 = Fnn.interpolate(s0, size=sheet.z.shape[-2:], mode="bilinear", align_corners=False)
        with torch.no_grad():
            sheet.z.copy_(torch.logit(((s0 - cfg.s_min) / (1 - cfg.s_min)).clamp(1e-4, 1 - 1e-4)))
    opt = None
    gains = [1.0] * K
    if cfg.init_gray >= 0:
        # each sheet point sits under some layer count L in each view; uniform paper
        # would render thick stacks dark and thin ones blown out, which the model
        # then copies.  Solve for a sheet whose views all start flat gray instead.
        g0 = _gains(sheet, renderer, cfg)
        res_ = renderer.out_size
        gray = [torch.full((1, 3, res_, res_), cfg.init_gray, device=dev) for _ in range(K)]
        renderer.eval()
        project(sheet, renderer, gray, g0, cfg.weights, iters=300, lr=0.05)
    snaps = []
    t_start = time.time()
    x0_imgs = None
    if cfg.strength < 1.0:
        # img2img-style refinement: start partway down the schedule from the
        # current sheet's own renders (noised), so composition is kept and detail sharpened
        start = int(round((1.0 - cfg.strength) * len(ts)))
        ts = ts[start:]
        g0 = _gains(sheet, renderer, cfg)
        with torch.no_grad():
            v0 = torch.cat(render_views(sheet(), renderer, g0))[free]
            z_init = prior.encode(v0)
        a0 = prior.alphas[ts[0]]
        x = a0.sqrt() * z_init + (1 - a0).sqrt() * x
    n_proj = int(round(cfg.proj_start * len(ts)))

    for i, t in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else -1
        a_t = prior.alphas[t]
        a_prev = prior.alphas[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=dev)

        eps = prior.eps(x, t, cond, uncond, cfg.guidance)
        x0_lat = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        pred = prior.decode(x0_lat)  # (free,3,res,res)
        x0_imgs = full(pred)  # (K,3,res,res)

        if cfg.mode == "joint" and cfg.proj_skip <= i < n_proj:
            targets = [x0_imgs[k : k + 1] for k in range(K)]
            first = opt is None
            gains = _gains(sheet, renderer, cfg)
            iters = cfg.warm_iters if first else cfg.solve_iters
            renderer.jitter = cfg.jitter
            renderer.train()
            opt = project(sheet, renderer, targets, gains, cfg.weights, iters=iters, lr=cfg.lr, opt=opt, extra=extra)
            renderer.eval()
            views = torch.cat(render_views(sheet().detach(), renderer, gains))[free]
            if cfg.latent_delta:
                # enc(render) - enc(prediction): TAESD round-trip error cancels out
                z_proj = x0_lat + (prior.encode(views) - prior.encode(pred))
            else:
                z_proj = prior.encode(views)
            span = max(n_proj - cfg.proj_skip - 1, 1)
            rho = cfg.rho_min + (1 - cfg.rho_min) * min((i - cfg.proj_skip) / span, 1.0)
            z0 = rho * z_proj + (1 - rho) * x0_lat
            if cfg.eps_mode == "recompute":
                eps = (x - a_t.sqrt() * z0) / (1 - a_t).sqrt()
        else:
            z0 = x0_lat

        if cfg.eta > 0 and t_prev >= 0:
            sigma = cfg.eta * ((1 - a_prev) / (1 - a_t)).sqrt() * (1 - a_t / a_prev).sqrt()
            noise = torch.randn(x.shape, generator=g).to(dev)
            x = a_prev.sqrt() * z0 + (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps + sigma * noise
        else:
            x = a_prev.sqrt() * z0 + (1 - a_prev).sqrt() * eps

        if (i + 1) % cfg.snapshot_every == 0 or i == len(ts) - 1:
            snaps.append((i + 1, [im.detach().cpu() for im in x0_imgs]))
        el = time.time() - t_start
        log(f"step {i + 1:3d}/{len(ts)}  t={t:4d}  gains={[round(v, 2) for v in gains]}  {el / 60:.1f} min")

    # Final: solve the sheet carefully against the model's final images.
    final = full(prior.decode(x))  # x at t=0 is the clean latent
    targets = [final[k : k + 1] for k in range(K)]
    gains = _gains(sheet, renderer, cfg)
    opt2 = torch.optim.Adam(sheet.parameters(), lr=0.05, betas=(0.9, 0.99))
    for rnd in range(3):  # re-estimate exposure a few times as the sheet changes
        renderer.jitter = cfg.jitter
        renderer.train()
        project(sheet, renderer, targets, gains, cfg.weights, iters=cfg.final_solve_iters // 3, opt=opt2, extra=extra)
        renderer.eval()
        gains = _gains(sheet, renderer, cfg)
    return SampleResult(
        sheet=sheet().detach().cpu(),
        gains=gains,
        model_x0=[x0_imgs[k : k + 1].detach().cpu() for k in range(K)],
        snapshots=snaps,
        seconds=time.time() - t_start,
    )
