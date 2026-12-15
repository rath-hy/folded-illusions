#!/bin/bash
# The commands that made runs/sailwhale_calm, start to finish. Run from anywhere.
# Each diffusion stage took about five minutes on a two-core CPU. Results land in outputs/.
set -e
cd "$(dirname "$0")/.."

WHALE="an oil painting of a blue whale swimming underwater, side view, facing left, deep blue body, pale grooved belly, small dark eye, soft light rays, visible brushstrokes, on a plain black background"
SCENE="an oil painting of a small sailboat on the ocean at sunset, dramatic sky, low sun on the horizon, golden reflections on dark blue water, high contrast, visible brushstrokes"

# 1. The whale alone, in its folded shape.
python3 scripts/run.py --name whale_s0 --seed 0 --res 384 --steps 30 --guidance 7.5 \
  --proj_skip 4 --rho_min 0.0 --eta 0.3 --expo_base 0.65 --supersample 2 \
  --folds whale --background 0 --init_gray 0.55 --prompts "$WHALE"

# 2. Lock that whale and generate the sailboat around it, on the flat sheet held as a diamond.
python3 scripts/run.py --name whalescene_a --seed 0 --res 384 --steps 30 --guidance 8.5 \
  --proj_skip 9 --rho_min 0.0 --eta 0.3 --expo_base 0.65 --supersample 2 --background 0 \
  --weights 1 1.5 --anchor_gamma 0.6 --folds whale_unfolded whale \
  --anchor_view 1 --anchor_path outputs/whale_s0/view_whale.png --init_sheet outputs/whale_s0/sheet.pt \
  --prompts "$SCENE" "$WHALE"

# 3. Swap in the whale with the repainted eye and re-solve only where it lands (no diffusion).
#    The edited picture is committed; the calm_eye.py arguments that made it were not saved.
python3 scripts/retarget.py whalescene_a sailwhale_calm runs/sailwhale_calm/whale_after_eye_repaint.png

# 4. Make it survive hand folding, score it, and write the print files.
python3 scripts/robustify.py outputs/sailwhale_calm --iters 300
python3 scripts/ablation.py outputs/sailwhale_calm "a whale" "a sailboat at sunset"
python3 scripts/make_origami_printables.py outputs/sailwhale_calm
python3 scripts/make_easy_steps.py outputs/sailwhale_calm
