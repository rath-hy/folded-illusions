"""Make a generated sheet robust to hand-folding error (post-processing).

The generated sheet can contain pixel-level checkerboard detail that only
helps a folded view if the layers line up to ~0.2 mm, which no hand fold
achieves.  This re-optimises the sheet so that, with the stacked layers
randomly misaligned (default 0.4 mm on a 19 cm sheet), every fold still
reproduces the sheet's current perfect-fold views.  No diffusion model is
needed - targets are the run's own renders.

Writes sheet_robust.png / sheet_robust.pt / views_robust.png and reports
misfold PSNR + high-frequency energy before vs after.

Usage: python scripts/robustify.py outputs/<run> [--mm 0.4] [--iters 400]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from origami.folds import FoldRenderer, get_states  # noqa: E402
from origami.sheet import Sheet, load_sheet  # noqa: E402


def hf_energy(s):
    low = F.interpolate(F.avg_pool2d(s, 2), scale_factor=2, mode="bilinear", align_corners=False)
    return (s - low).abs().mean().item()


def misfold_psnr(sheet, states, gains, refs, jit, n=4):
    out = {}
    for k, st in enumerate(states):
        if st.name == "flat":
            continue
        r = FoldRenderer([st], out_size=384, supersample=2, jitter=jit).train()
        vals = []
        with torch.no_grad():
            for _ in range(n):
                v = (r.render_one(sheet, 0) * gains[k]).clamp(0, 1)
                vals.append((10 * torch.log10(1 / ((v - refs[k]) ** 2).mean())).item())
        out[st.name] = round(float(np.mean(vals)), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--mm", type=float, default=0.4)
    ap.add_argument("--sheet_cm", type=float, default=19.0)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--tv", type=float, default=0.0, help="smoothness weight: suppresses pixel-scale crosshatch on the printed sheet")
    ap.add_argument("--suffix", default="", help="write sheet_robust<suffix>.* instead of overwriting")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    from origami.folds import use_run_paper

    use_run_paper(cfg)
    states = get_states(cfg["folds"])
    gains = cfg["gains"]
    s0 = load_sheet(run)
    jit = (args.mm / 10) / args.sheet_cm
    torch.manual_seed(0)

    # targets = the run's own perfect-fold views (what we want to keep)
    ref_r = FoldRenderer(states, out_size=384, supersample=2).eval()
    with torch.no_grad():
        refs = [(ref_r.render_one(s0, k) * gains[k]).clamp(0, 1) for k in range(len(states))]

    sheet = Sheet(s0.shape[-1], s_min=cfg.get("s_min", 0.05))
    with torch.no_grad():
        p = ((s0 - sheet.s_min) / (1 - sheet.s_min)).clamp(1e-4, 1 - 1e-4)
        sheet.z.copy_(torch.logit(p))
    r = FoldRenderer(states, out_size=384, supersample=2, jitter=jit).train()
    opt = torch.optim.Adam(sheet.parameters(), lr=0.03)
    w = cfg.get("weights") or [1.0] * len(states)
    for it in range(args.iters):
        opt.zero_grad(set_to_none=True)
        S = sheet()
        loss = sum(w[k] * (((r.render_one(S, k) * gains[k]).clamp(max=1) - refs[k]) ** 2).mean() for k in range(len(states)))
        if args.tv > 0:
            loss = loss + args.tv * ((S[..., 1:, :] - S[..., :-1, :]).abs().mean() + (S[..., :, 1:] - S[..., :, :-1]).abs().mean())
        loss.backward()
        opt.step()
    s1 = sheet().detach()

    before = misfold_psnr(s0, states, gains, refs, (1.0 / 10) / args.sheet_cm)
    after = misfold_psnr(s1, states, gains, refs, (1.0 / 10) / args.sheet_cm)
    rep = dict(mm=args.mm, hf_before=round(hf_energy(s0), 4), hf_after=round(hf_energy(s1), 4),
               misfold_1mm_psnr_before=before, misfold_1mm_psnr_after=after)
    print(run.name, json.dumps(rep))
    (run / f"robustify{args.suffix}.json").write_text(json.dumps(rep, indent=2))
    torch.save(s1, run / f"sheet_robust{args.suffix}.pt")
    Image.fromarray((s1[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(run / f"sheet_robust{args.suffix}.png")
    with torch.no_grad():
        vr = [(ref_r.render_one(s1, k) * gains[k]).clamp(0, 1) for k in range(len(states))]
    strip = np.concatenate([np.concatenate([(v[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for v in row], 1) for row in (refs, vr)], 0)
    Image.fromarray(strip).save(run / f"views_robust{args.suffix}.png")


if __name__ == "__main__":
    main()
