"""How much of the folded image comes from TRANSLUCENCY rather than just folding?

Renders the same sheet three ways and scores each with CLIP against the folded
subject:
  A  unfolded, backlit                       (should NOT show the subject)
  B  folded, front-lit: top layer only       (what folding alone gives: the outline, no image)
  C  folded, backlit: all layers multiply    (the reveal)
Also reports the linear "leak": correlation between the unfolded sheet and the
folded image pulled back onto the sheet (0 = no trace, 1 = printed outright).

Usage: python scripts/ablation.py outputs/<run> "a whale" ["a sailboat"]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from origami.facets import OrigamiModel, apply, inside_convex  # noqa: E402
from origami.folds import LIBRARY, FoldRenderer, get_states  # noqa: E402
from origami.sheet import load_sheet  # noqa: E402
from origami.toplayer import render_top, top_grid  # noqa: E402

FONT = str(Path(__import__("matplotlib").get_data_path()) / "fonts" / "ttf" / "DejaVuSans")


def top_layer(model: OrigamiModel, sheet, N):
    """Front-lit view: only the frontmost facet's print is visible."""
    g, m = top_grid(model, N)
    return render_top(sheet, g, m)[0].permute(1, 2, 0).numpy()


def pullback(model: OrigamiModel, img, S):
    """Folded image mapped back onto the sheet (each sheet point -> its folded position)."""
    yy, xx = np.meshgrid((np.arange(S) + 0.5) / S, (np.arange(S) + 0.5) / S, indexing="ij")
    pts = np.stack([xx, yy], -1).reshape(-1, 2)
    out = np.zeros((S * S, 3), np.float32)
    Minv = np.linalg.inv(np.array([[model.ex[0], model.ey[0], model.origin[0]], [model.ex[1], model.ey[1], model.origin[1]], [0, 0, 1]]))
    t = torch.from_numpy(img).permute(2, 0, 1)[None]
    for f in model.facets():
        inside = inside_convex(f.poly, pts)
        if not inside.any():
            continue
        ab = apply(Minv, apply(f.A, pts[inside]))
        g = torch.from_numpy(ab * 2 - 1).float()[None, None]
        out[inside] = F.grid_sample(t, g, align_corners=False)[0, :, 0].T.numpy()
    return out.reshape(S, S, 3)


def lowpass_lum(a, k=8):
    t = torch.from_numpy(a.mean(-1))[None, None]
    return F.avg_pool2d(t, k)[0, 0].numpy()


def main():
    run = Path(sys.argv[1])
    subject = sys.argv[2]
    scene = sys.argv[3] if len(sys.argv) > 3 else None
    cfg = json.loads((run / "config.json").read_text())
    from origami.folds import use_run_paper

    use_run_paper(cfg)
    states = get_states(cfg["folds"])
    model = [s for s in states if isinstance(s, OrigamiModel) and s.stages][-1]
    k = [s.name for s in states].index(model.name)
    sheet = load_sheet(run, robust=True)
    N = 512
    r = FoldRenderer(states, out_size=N, supersample=2).eval()
    with torch.no_grad():
        views = [(v * g).clamp(0, 1)[0].permute(1, 2, 0).numpy() for v, g in zip(r(sheet), cfg["gains"])]
    A, C = views[0], views[k]
    B = top_layer(model, sheet, N)
    # leak: sheet vs folded image pulled back to the sheet (log domain, low-passed luminance)
    S = 384
    sh = F.interpolate(sheet, size=(S, S), mode="area")[0].permute(1, 2, 0).numpy()
    G = pullback(model, C, S)
    a, b = np.log(lowpass_lum(sh) + 1e-3).ravel(), np.log(lowpass_lum(G) + 1e-3).ravel()
    leak = float(np.corrcoef(a, b)[0, 1])
    tl = np.log(lowpass_lum(B) + 1e-3).ravel()
    cc = np.log(lowpass_lum(C) + 1e-3).ravel()
    paper = lowpass_lum(B).ravel() < 0.999
    top_corr = float(np.corrcoef(tl[paper], cc[paper])[0, 1])
    # match to the INTENDED folded picture (the locked target), if this run has one
    tpath = run / f"target_{model.name}.png"
    pm = (F.adaptive_avg_pool2d(getattr(r, f"paper_{k}"), N)[0, 0].numpy()[..., None] > 0.5).astype(np.float32)
    if tpath.exists():
        tg = np.asarray(Image.open(tpath).convert("RGB").resize((N, N), Image.LANCZOS)).astype(np.float32) / 255.0
        tg = tg * pm + (1 - pm)
        tt = np.log(lowpass_lum(tg) + 1e-3).ravel()
        m_front = float(np.corrcoef(tl[paper], tt[paper])[0, 1])
        m_back = float(np.corrcoef(cc[paper], tt[paper])[0, 1])
    else:
        tg, m_front, m_back = C, top_corr, 1.0

    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    scene = scene or "a landscape"
    # zero-shot: which of these does CLIP think each view is?
    texts = [f"a photo of {subject}", f"a photo of {scene}", "a piece of folded paper with random colorful patches"]
    ims = [Image.fromarray((x * 255).astype(np.uint8)) for x in (A, B, C, tg)]
    with torch.no_grad():
        o = clip(**proc(text=texts, images=ims, return_tensors="pt", padding=True))
    ie = o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True)
    te = o.text_embeds / o.text_embeds.norm(dim=-1, keepdim=True)
    sim = (ie @ te.T).numpy()
    prob = torch.softmax(torch.from_numpy(sim) * 100.0, -1).numpy()
    names = ["unfolded", "folded_frontlit", "folded_backlit"]
    rep = dict(subject=subject, scene=scene,
               clip_subject={n: float(sim[i, 0]) for i, n in enumerate(names)},
               clip_scene={n: float(sim[i, 1]) for i, n in enumerate(names)},
               p_subject={n: float(prob[i, 0]) for i, n in enumerate(names)},
               clip_image_sim_to_target={n: float(ie[i] @ ie[3]) for i, n in enumerate(names)},
               match_r2_to_target=dict(folded_frontlit=m_front**2, folded_backlit=m_back**2),
               leak_corr_unfolded=leak, top_layer_corr=top_corr, top_layer_r2=top_corr**2)
    (run / "ablation.json").write_text(json.dumps(rep, indent=2))
    print(run.name, json.dumps(rep))

    T = 520
    fb, fs, fm = ImageFont.truetype(FONT + "-Bold.ttf", 24), ImageFont.truetype(FONT + ".ttf", 17), ImageFont.truetype(FONT + "-Bold.ttf", 18)
    can = Image.new("RGB", (3 * T + 40, T + 150), "white")
    d = ImageDraw.Draw(can)
    short = subject.replace("a ", "").replace("an ", "")
    labs = [("1. Unfolded, light behind", f"what you see first: {scene}", f"CLIP says {prob[0, 0]:.0%} {short}"),
            ("2. Folded, NO light behind", "folding alone: only the front layer shows", f"match to the {short} picture: r\u00b2 = {m_front**2:.2f}"),
            ("3. Folded, light behind", "all layers multiply", f"match to the {short} picture: r\u00b2 = {m_back**2:.2f}")]
    for i, (im, (t1, t2, t3)) in enumerate(zip(ims[:3], labs)):
        x = 10 + i * (T + 10)
        can.paste(im.resize((T, T), Image.LANCZOS), (x, 44))
        d.text((x + T // 2, 22), t1, fill="black", font=fb, anchor="mm")
        d.text((x + T // 2, T + 70), t2, fill=(70, 70, 70), font=fs, anchor="mm")
        d.text((x + T // 2, T + 100), t3, fill=(20, 20, 20), font=fm, anchor="mm")
    can.save(run / "ablation.png")


if __name__ == "__main__":
    main()
