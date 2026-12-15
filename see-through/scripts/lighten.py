"""Make a finished sheet let more light through WITHOUT regenerating its pictures.

Raising every sheet value to a power p < 1 scales every layer's ink density by p, so the
unfolded picture becomes the same picture, lighter (scene^p), and the folded picture becomes
(folded)^p: several times brighter, with less contrast.  A short re-solve then puts the real
paper into the model (thick parts of the fold lose more light, so their layers are printed
a little lighter still).  No diffusion.

usage: python scripts/lighten.py <src run> <new name> --p 0.6 --paper_t 0.877
  <src run> is a run folder (runs/sailwhale_calm) or a name under outputs/.
  paper_t = (luminance one blank sheet passes)^(1/2.2).  0.877 was our first guess for the vellum
            (75% per sheet).  Measured later: one sheet passes 52%, so 0.743.  Clear film: 0.963
            (92% per sheet, a datasheet-style guess, not measured).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def img(path, n):
    a = Image.open(path).convert("RGB").resize((n, n), Image.LANCZOS)
    return torch.from_numpy(np.asarray(a).astype("float32") / 255.0).permute(2, 0, 1)[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("name")
    ap.add_argument("--p", type=float, default=0.6)
    ap.add_argument("--paper_t", type=float, default=0.877)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.02)
    args = ap.parse_args()
    os.environ["ORIGAMI_PAPER_T"] = str(args.paper_t)
    from origami.folds import FoldRenderer, get_states
    from origami.sampler import SampleConfig, SampleResult
    from origami.sheet import Sheet, load_sheet, project
    from run import save_outputs

    src = Path(args.src) if (Path(args.src) / "config.json").exists() else ROOT / "outputs" / args.src  # a path, or a name under outputs/
    c = json.loads((src / "config.json").read_text())
    res, k, T, p = c["res"], c["anchor_view"], args.paper_t, args.p
    states = get_states(c["folds"])
    r = FoldRenderer(states, out_size=res, supersample=2).eval()
    r.background = c["background"]
    Lmin = [int(getattr(r, f"mask_{i}").sum(0).clamp(min=1)[getattr(r, f"paper_{i}")[0] > 0.5].min()) for i in range(len(states))]
    gains = [T ** -L for L in Lmin]  # the thinnest blank stack of each view shows as white
    old = [img(src / f"target_{s.name}.png", res) for s in states]
    targets = []
    for i, s in enumerate(states):
        paper = (F.adaptive_avg_pool2d(getattr(r, f"paper_{i}"), res) > 0.5).float()
        t = (old[i].clamp(min=1e-3) / c["gains"][i]) ** p  # same picture, ink density scaled by p
        with torch.no_grad():
            cap = r.render_one(torch.ones(1, 3, 8, 8), i) * gains[i]
        t = torch.minimum(t, 0.97 * cap.clamp(min=1e-3))
        targets.append(t * paper + old[i] * (1 - paper) * 0 + c["background"] * (1 - paper))
        over = float(((t >= 0.969 * cap) * paper).sum() / paper.sum() / 3)
        print(f"{s.name}: thinnest stack {Lmin[i]} layers, gain {gains[i]:.2f}, at the paper's limit on {100 * over:.1f}% of the picture")
    s0 = load_sheet(src)
    sheet = Sheet(s0.shape[-1], s_min=c["s_min"])
    q = ((s0.clamp(min=c["s_min"]) ** p - c["s_min"]) / (1 - c["s_min"])).clamp(1e-4, 1 - 1e-4)
    sheet.z.data = torch.logit(q)
    project(sheet, r, targets, gains, c["weights"], iters=args.iters, lr=args.lr)
    with torch.no_grad():
        S = sheet().detach()
    cfg = SampleConfig(**{f: c[f] for f in SampleConfig.__dataclass_fields__ if f in c})
    cfg.paper_t, cfg.gains, cfg.init_sheet = T, gains, str(src / "sheet.pt")
    out = ROOT / "outputs" / args.name
    save_outputs(out, SampleResult(sheet=S, gains=gains, model_x0=targets, seconds=0.0), FoldRenderer(states, out_size=512, supersample=2).eval(), states, c["prompts"], cfg)
    meta = json.loads((out / "config.json").read_text())
    meta["lighten_p"], meta["lightened_from"] = p, args.src
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    # how bright is the folded picture, as a share of the bare backlight?
    pm = (F.adaptive_avg_pool2d(getattr(r, f"paper_{k}"), res) > 0.5)[0, 0].numpy()
    with torch.no_grad():
        lum = r.render_one(S, k)[0].mean(0).clamp(0, 1).numpy() ** 2.2
    print("folded picture, %% of the backlight: mean %.1f, light parts (90th pct) %.1f" % (100 * float(lum[pm].mean()), 100 * float(np.percentile(lum[pm], 90))))


if __name__ == "__main__":
    main()
