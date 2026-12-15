"""Generate an origami illusion.

Example:
  python scripts/run.py --name fox_demo \
      --folds flat blintz quarter \
      --prompts "an oil painting of a mountain village" \
                "an oil painting of a red fox" \
                "an oil painting of a bouquet of flowers"

Outputs go to outputs/<name>/ :
  sheet.png            the thing you print (transmittance image)
  sheet.pt             same, as a tensor (for re-rendering)
  views.png            row 1: physical backlit view of each fold
                       row 2: same with camera auto-exposure
                       row 3: what the diffusion model was aiming for
  progress.png         x0 predictions during sampling
  config.json          everything needed to reproduce
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from origami.folds import FoldRenderer, get_states  # noqa: E402
from origami.models import Prior  # noqa: E402
from origami.sampler import SampleConfig, sample  # noqa: E402
from origami.sheet import render_views  # noqa: E402

FONT = str(Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")


def to_np(t):
    return (t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def grid(rows, row_labels, col_labels, tile=384):
    H = len(rows) * tile + 40
    W = len(rows[0]) * tile + 220
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    try:
        f = ImageFont.truetype(FONT, 18)
    except OSError:
        f = ImageFont.load_default()
    for j, c in enumerate(col_labels):
        d.text((220 + j * tile + 6, 10), c[:38], fill="black", font=f)
    for i, (row, lab) in enumerate(zip(rows, row_labels)):
        d.text((8, 40 + i * tile + tile // 2), lab, fill="black", font=f)
        for j, im in enumerate(row):
            canvas.paste(Image.fromarray(im).resize((tile, tile), Image.LANCZOS), (220 + j * tile, 40 + i * tile))
    return canvas


def save_outputs(out: Path, res, renderer_hi, states, prompts, cfg):
    out.mkdir(parents=True, exist_ok=True)
    sheet = res.sheet
    Image.fromarray(to_np(sheet)).save(out / "sheet.png")
    torch.save(sheet, out / "sheet.pt")
    phys = render_views(sheet, renderer_hi)
    expo = render_views(sheet, renderer_hi, res.gains)
    rows = [[to_np(v) for v in phys], [to_np(v) for v in expo], [to_np(v) for v in res.model_x0]]
    cols = [f"{s.name}: {p.replace('an oil painting of ', '')}" for s, p in zip(states, prompts)]
    grid(rows, ["physical", "auto-exposed", "model target"], cols).save(out / "views.png")
    for s, v, t in zip(states, expo, res.model_x0):
        Image.fromarray(to_np(v)).save(out / f"view_{s.name}.png")
        Image.fromarray(to_np(t)).save(out / f"target_{s.name}.png")
    if res.snapshots:
        prow = [[to_np(im[None]) for im in imgs] for _, imgs in res.snapshots]
        grid(prow, [f"step {n}" for n, _ in res.snapshots], cols, tile=192).save(out / "progress.png")
    meta = asdict(cfg) | {"folds": [s.name for s in states], "gains": res.gains, "seconds": res.seconds}
    (out / "config.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--folds", nargs="+", default=["flat", "blintz", "quarter"])
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--mode", default="joint", choices=["joint", "independent"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--solve_iters", type=int, default=25)
    ap.add_argument("--s_min", type=float, default=0.05)
    ap.add_argument("--exposure", default="fixed", choices=["fixed", "auto", "none"])
    ap.add_argument("--proj_start", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", type=float, nargs="*")
    ap.add_argument("--expo_base", type=float, default=0.75)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--supersample", type=int, default=1, help="render views anti-aliased while optimising (2 stops the sheet hiding a view in sub-pixel patterns)")
    ap.add_argument("--background", type=float, default=1.0)
    ap.add_argument("--init_gray", type=float, default=-1.0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--anchor_gamma", type=float, default=1.0)
    ap.add_argument("--anchor_floor", type=float, default=0.0)
    ap.add_argument("--anchor_scale", type=float, default=1.0)
    ap.add_argument("--paper_t", type=float, default=1.0, help="bare paper transmittance per layer, pixel-value units")
    ap.add_argument("--gains", type=float, nargs="*", help="explicit display gain per view")
    ap.add_argument("--top_w", type=float, default=0.0)
    ap.add_argument("--anchor_view", type=int, default=-1)
    ap.add_argument("--anchor_path", default="")
    ap.add_argument("--init_sheet", default="")
    ap.add_argument("--negative", default=None)
    ap.add_argument("--proj_skip", type=int, default=0)
    ap.add_argument("--rho_min", type=float, default=1.0)
    ap.add_argument("--no_latent_delta", action="store_true")
    ap.add_argument("--eps_mode", default="model", choices=["model", "recompute"])
    ap.add_argument("--warm_iters", type=int, default=150)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    assert len(args.prompts) == len(args.folds)

    import os

    os.environ["ORIGAMI_PAPER_T"] = str(args.paper_t)
    states = get_states(args.folds)
    prior = Prior()
    renderer = FoldRenderer(states, out_size=args.res, supersample=args.supersample).to(prior.device).eval()
    cfg = SampleConfig(
        prompts=args.prompts, steps=args.steps, res=args.res, guidance=args.guidance, solve_iters=args.solve_iters,
        s_min=args.s_min, exposure=args.exposure, mode=args.mode, proj_start=args.proj_start, seed=args.seed,
        proj_skip=args.proj_skip, rho_min=args.rho_min, latent_delta=not args.no_latent_delta,
        eps_mode=args.eps_mode, warm_iters=args.warm_iters,
        weights=args.weights or None, expo_base=args.expo_base, eta=args.eta, jitter=args.jitter,
        background=args.background, init_gray=args.init_gray, strength=args.strength, anchor_gamma=args.anchor_gamma, anchor_floor=args.anchor_floor, anchor_scale=args.anchor_scale, paper_t=args.paper_t, gains=args.gains or None, top_w=args.top_w, anchor_view=args.anchor_view, anchor_path=args.anchor_path, init_sheet=args.init_sheet,
        **({"negative": args.negative} if args.negative else {}),
    )
    res = sample(prior, renderer, cfg, log=lambda s: print(s, flush=True))
    renderer_hi = FoldRenderer(states, out_size=512, supersample=2).eval()
    save_outputs(ROOT / "outputs" / args.name, res, renderer_hi, states, args.prompts, cfg)
    print("done in", round(res.seconds / 60, 1), "min ->", ROOT / "outputs" / args.name, flush=True)


if __name__ == "__main__":
    main()
