"""Swap the locked folded picture of a finished run for an edited one (e.g. a repainted eye)
and re-solve the sheet.  No diffusion: the unfolded scene keeps its own target, so only the
parts of the sheet that the edit touches change.

usage: python scripts/retarget.py <src run> <new name> <edited folded picture.png> [--iters 300]
  <src run> is a run folder (runs/sailwhale_calm) or a name under outputs/.  The result goes to outputs/<new name>/.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from origami.folds import FoldRenderer, get_states  # noqa: E402
from origami.sampler import SampleConfig, SampleResult  # noqa: E402
from origami.sheet import Sheet, load_sheet, project  # noqa: E402
from run import save_outputs  # noqa: E402


def img(path, n):
    a = Image.open(path).convert("RGB").resize((n, n), Image.LANCZOS)
    return torch.from_numpy(np.asarray(a).astype("float32") / 255.0).permute(2, 0, 1)[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("name"); ap.add_argument("anchor")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--grow", type=int, default=6, help="px to grow the edited region by")
    args = ap.parse_args()
    src = Path(args.src) if (Path(args.src) / "config.json").exists() else ROOT / "outputs" / args.src  # a path, or a name under outputs/
    c = json.loads((src / "config.json").read_text())
    res, k = c["res"], c["anchor_view"]
    states = get_states(c["folds"])
    r = FoldRenderer(states, out_size=res, supersample=2).eval()
    r.background = c["background"]
    # targets: every free view keeps what the model wanted; the locked view gets the edited picture
    targets = [img(src / f"target_{s.name}.png", res) for s in states]
    old = targets[k].clone()
    anchor = img(args.anchor, res)
    paper = (F.adaptive_avg_pool2d(getattr(r, f"paper_{k}"), res) > 0.5).float()
    fl, gm = c.get("anchor_floor", 0.0), c.get("anchor_gamma", 1.0)
    if fl > 0:
        anchor = (fl + (1 - fl) * anchor) * paper + anchor * (1 - paper)
    if gm != 1.0:
        la = torch.log(anchor.clamp(min=0.02))
        mu = (la * paper).sum() / (paper.sum() * 3)
        anchor = torch.exp(mu + gm * (la - mu)) * paper + anchor * (1 - paper)
    targets[k] = anchor
    print("locked picture changed on %.2f%% of its pixels" % (100 * ((anchor - old).abs().max(1)[0] > 0.08).float().mean()))
    s0 = load_sheet(src)
    sheet = Sheet(s0.shape[-1], s_min=c["s_min"])
    p = ((s0 - c["s_min"]) / (1 - c["s_min"])).clamp(1e-4, 1 - 1e-4)
    sheet.z.data = torch.logit(p)
    # only sheet pixels that land on the edited spot may move; everything else stays bit-identical
    ch = ((anchor - old).abs().max(1, keepdim=True)[0] > 0.04).float()
    ch = F.max_pool2d(ch, 2 * args.grow + 1, 1, args.grow)
    probe = s0.clone().requires_grad_(True)
    (F.avg_pool2d(r.render_one(probe, k), 1) * ch).sum().backward() if r.render_one(probe, k).shape[-1] == res else (F.adaptive_avg_pool2d(r.render_one(probe, k), res) * ch).sum().backward()
    mask = (probe.grad.abs().sum(1, keepdim=True) > 0).float()
    mask = F.max_pool2d(mask, 5, 1, 2)
    print("free sheet pixels: %.2f%%" % (100 * mask.mean()))
    sheet.z.register_hook(lambda g: g * mask)
    project(sheet, r, targets, c["gains"], c["weights"], iters=args.iters, lr=args.lr)
    with torch.no_grad():
        S = sheet().detach()
    print("sheet changed (>0.05) on %.2f%% of its pixels" % (100 * ((S - s0).abs().max(1)[0] > 0.05).float().mean()))
    cfg = SampleConfig(**{f: c[f] for f in SampleConfig.__dataclass_fields__ if f in c})
    cfg.anchor_path = str(args.anchor)
    cfg.init_sheet = str(src / "sheet.pt")
    resu = SampleResult(sheet=S, gains=c["gains"], model_x0=targets, seconds=0.0)
    save_outputs(ROOT / "outputs" / args.name, resu, FoldRenderer(states, out_size=512, supersample=2).eval(), states, c["prompts"], cfg)


if __name__ == "__main__":
    main()
