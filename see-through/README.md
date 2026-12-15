# One see-through sheet, two pictures

**Started:** 2026-11-18

## What sparked it

The rotation overlays in [Diffusion Illusions](https://diffusionillusions.com/) (Burgert et al.) use two printed transparencies. Stack them one way and you get one picture, rotate the top one and you get another. I wanted the origami version: one sheet instead of two. Print on see-through paper, fold it, and the sheet stacks on top of itself. Light coming through picks up the print on every layer, so the folded model can show a picture that no single layer carries.

Flat, the sheet is a sailboat at sunset. Folded into an origami whale and held to a light, it should be a whale.

## Where it stands

It works in simulation. It did not work on real paper.

- **Simulation:** the folded whale reads as a whale with light behind it and as coloured patches without.
- **Real paper, vellum:** printed, folded and photographed once. The flat sheet barely shows the sailboat and the folded whale is a dark shape. Brightened 20 times, the photo does show the designed stripes and eye on the head.
- **Real paper, clear film:** printed, folded and photographed once. The flat sailboat looks good. The folded whale shows bands of colour and no whale.
- **Squeeze tube (black and clear, no diffusion):** printed on clear film and folded once. Both hidden pictures show up, faintly: about 1.3 and 1.6 to 1.8 times brighter than their background, where I predicted 3.5.

![Three simulated views of the sheet](../docs/img/whale_sim.jpg)

*Simulation. Left: flat, light behind. Middle: folded, no light behind, so only the front layer shows. Right: folded, light behind, with the brightness turned up.*

![The clear film print folded into the whale on a lit screen](../docs/img/whale_film_folded.jpg)

*Real photo: the clear film print, folded, on a lit screen.*

## Running it

Everything below runs from this folder. The fold geometry, the squeeze tube and the paper measurements need only the repo's `requirements.txt`. The renderer and the solver also need PyTorch, and generating a new sheet needs the diffusion model:

```bash
pip install torch diffusers transformers
python scripts/download_models.py        # Stable Diffusion 1.5 and the small TAESD decoder, about 2 GB
```

**Look at the design I printed** (no diffusion model needed):

```bash
# the three views and their scores -> runs/sailwhale_calm/ablation.png and ablation.json
python scripts/ablation.py runs/sailwhale_calm "a whale" "a sailboat at sunset"

# print files: the sheet at actual size, a crease guide, and the folding steps
python scripts/make_origami_printables.py runs/sailwhale_calm
python scripts/make_easy_steps.py runs/sailwhale_calm
```

**Generate it again from nothing.** [`scripts/whale_recipe.sh`](scripts/whale_recipe.sh) has the exact commands for `runs/sailwhale_calm`: the whale alone, then the sailboat around it, then the print files. On a two-core CPU each of the two diffusion stages took about five minutes at 384 pixels. It has only ever run on a CPU; the GPU path is untested.

**The squeeze tube:**

```bash
python scripts/squeeze_box.py            # -> outputs/squeeze_box/: the print sheet and previews
python scripts/photo_enhance.py          # one real photo of each picture, straightened and scored
python scripts/photo_stack.py            # all 14 real photos, lined up and averaged (takes a few minutes)
```

`squeeze_box.py` with its fixed seed gives back exactly the pattern in [`prints/squeeze_box_clear_film.pdf`](prints/squeeze_box_clear_film.pdf).

New runs go to `outputs/`, which isn't committed.

## How it works

- **[`origami/facets.py`](origami/facets.py): the paper.** The sheet is a set of flat pieces. A fold reflects the pieces, or parts of pieces, on one side of a line. Each piece remembers which folds have moved it, so a later fold can move one flap and leave the others (`only=`, `skip=`). `back=True` folds away from the viewer, which changes which layer is in front.
- **[`origami/whale.py`](origami/whale.py): the model.** Kite base (2 folds), head, fold in half backward, two fins, tail. 7 folds, 12 pieces, 2 to 8 layers of paper, 3.5 on average. `whale_unfolded` is the flat sheet held as a diamond. [`origami/fox.py`](origami/fox.py) is the earlier 5-fold fox face.
- **[`origami/folds.py`](origami/folds.py): the renderer.** For every pixel of a view, find every spot of the flat sheet stacked there and multiply how much light each one lets through. It's a `grid_sample` lookup, so it can be differentiated. `paper_t` is how much light blank paper passes per layer.
- **[`origami/sheet.py`](origami/sheet.py): the solver.** Finds the one sheet whose views come closest to a set of target pictures.
- **[`origami/sampler.py`](origami/sampler.py): the sampler.** Each view has its own prompt and its own noisy latent. At every denoising step, Stable Diffusion 1.5 guesses each view's finished picture, the solver finds one sheet for all of them, the sheet is rendered back, and each view is pulled toward what the sheet can really show. Nothing is trained. One view can be locked to a fixed picture (`--anchor_view`), which is how the whale is made first and the sailboat is built around it.
- **[`origami/toplayer.py`](origami/toplayer.py): no light behind.** Renders only the front layer's print. That is what folding alone gives you.
- **[`scripts/robustify.py`](scripts/robustify.py): sloppy folds.** Re-solves the sheet so the views survive layers that are off by 0.4 mm.
- **[`scripts/squeeze_box.py`](scripts/squeeze_box.py): the squeeze tube.** Visual cryptography (Naor and Shamir, 1994), after [Schrödinger's box](../schrodingers-box/README.md). See the Dec 5 entry below.
- **[`scripts/make_calibration_screens.py`](scripts/make_calibration_screens.py), [`calib_tools.py`](scripts/calib_tools.py), [`vellum_model.py`](scripts/vellum_model.py): measuring real paper.** See the Dec 7 entry.

## Results

**How I know:** each line says simulation or real paper. Real paper means one print, folded once by hand, photographed with a phone.

**Is it the folding or the light?** (Simulation, measured.) [`scripts/ablation.py`](scripts/ablation.py) renders the sheet three ways and compares each folded render with the picture the fold was aiming for (r² on blurred log brightness):

| | fox (earlier) | whale (`runs/sailwhale_calm`) |
| --- | --- | --- |
| folded, no light behind | 0.72 | 0.42 |
| folded, light behind | 0.98 | 0.88 |
| CLIP picks "a whale" out of three captions, flat / no light / light | | 9% / 4% / 63% |

The fox run isn't in this folder. For the fox, folding alone already gave most of the picture. For the whale the light does more of the work, but the front layer still gives away more than I wanted. The flat sheet also carries a trace of the whale: its brightness correlates 0.62 with the whale picture mapped back onto the sheet.

**Sloppy folds.** (Simulation, measured.) With layers off by 1 mm on a 19 cm sheet, the folded whale matches its perfect-fold render at 17.3 dB before `robustify.py` and 22.4 dB after.

**Vellum print.** (Real paper, one print, measured from one dark-room photo with grey squares of known brightness in the frame.)

- Blank vellum passes 52% of the light through one layer, 23.5% through two and 11.8% through four.
- The darkest print still passes about an eighth of what blank paper passes.
- The folded whale passes a median of 1.8% of the light behind it (10th to 90th percentile: 1.0% to 4.3%). The screen around it wasn't masked, so some of that is probably glare.
- By eye: a dark folded shape with the front layer's colours. Brightened 20 times, the head's stripes and eye are where the design put them ([`../docs/img/whale_vellum_bright.jpg`](../docs/img/whale_vellum_bright.jpg)).

**Clear film print.** (Real paper, one print, by eye plus one rough number.) The flat sailboat looks good. The folded whale is bands of colour. In the photo the folded film passes roughly 22% of the light, where the design counted on the stack dropping to 2 to 4%.

**Squeeze tube on clear film.** (Real paper, one print, 14 photos on a lit screen in a dark room, measured.) Picture brightness over background brightness, after blurring to about 1.3 cells:

| | one photo | photos averaged | predicted |
| --- | --- | --- | --- |
| whale tail | 1.78 (r = 0.70) | 1.61 (4 photos, r = 0.74) | 3.5 |
| sailboat | 1.36 (r = 0.50) | 1.33 (10 photos, r = 0.57) | 3.5 |

r is the correlation with the intended picture. Each photo's crop was nudged by up to 3% of the photo's size to line up best with the intended picture, so these lean high. Before nudging, the two single photos gave r = 0.57 and 0.42. Up close a photo looks like static with a patch of sharper black and white.

## Diary

### Square folds first (Nov 18)

The first version folded the whole sheet: corners to the centre, or in quarters. Three prompts on one sheet (flat, corners in, quarters) worked to a point, but the pictures fight each other: the solver's fit to the three stalled at 12.5, 16.9 and 19.6 dB. One sheet can't carry three independent pictures, because paper only removes light. Those runs aren't in this folder.

### Four bugs that made the folded view faint (Dec 2)

1. **Background was light.** Thin parts of the fold rendered as white as the light around them, and the model treated them as background. Fix: black outside the paper while generating (`--background 0`).
2. **Uneven start.** A blank sheet renders thin stacks blown out and thick stacks dark. Fix: start from a sheet whose views are all flat grey (`--init_gray`).
3. **Clamped gradient.** Spots brighter than white could never get darker. Fix: a straight-through clamp in the solver.
4. **Sub-pixel cheating.** The sheet hid one view in checkerboards smaller than a pixel. Fix: render at twice the size and average (`--supersample 2`).

### A real origami model, and the diamond (Dec 1 to 3)

Folding a square in quarters isn't really origami, and the folded thing should be something. So I built the piece-based engine and a fox face. Generating both pictures together gave mush. Generating the fox alone, locking it, and then generating the scene around it worked.

The flat scene was still blurry. The fold forces the sheet to be mirror-symmetric, and with the sheet held square those mirror lines are diagonals that cut across any normal scene. Held as a diamond, the mirror line is vertical, and a left-right symmetric subject fits it.

### Four criticisms, and the whale (Dec 3)

A teammate's review of the fox: (1) it isn't clear how much comes from folding and how much from light, (2) the model is 5 folds at most, (3) why two foxes and one fox, (4) the fox's face is visible before folding. All four were fair. The ablation above came out of (1) and showed the fox was mostly folding. The 7-fold whale answers (2). A crane was out because another piece in this project already uses one.

For the flat picture I tried a realistic sailboat first. Three runs collapsed into bands or lost the boat. It held together as an oil painting. A butterfly also worked, because the whale's forced pattern (stripes fanning from a centre line, two eye spots) already looks like wing veins and eyespots. The team liked the sailboat better.

Then a teammate said the whale looked goofy: it had a white-ringed eye that seemed to be rolling. I repainted the eye on the locked whale picture ([`scripts/calm_eye.py`](scripts/calm_eye.py)) and re-solved only the part of the sheet that lands there ([`scripts/retarget.py`](scripts/retarget.py)), which is about 1% of it. Before and after are in [`runs/sailwhale_calm/eye_before_after.png`](runs/sailwhale_calm/eye_before_after.png). I didn't save the exact `calm_eye.py` arguments, so the edited picture itself is committed as `whale_after_eye_repaint.png`.

### Corrections (Dec 5)

- I had been calling the whale 8 folds. It's 7.
- The "no light behind" numbers from Dec 3 used the wrong layer order. The engine folded everything toward the viewer, but the real fold in half goes backward and the far fin folds away. `back=True` fixed it. Pictures with light behind didn't change, since order doesn't matter there. The butterfly's no-light score went from a reported 0.16 to 0.47, so it was never as good as I had said.

### First print: vellum (Dec 5)

Printed [`prints/whale_vellum.pdf`](prints/whale_vellum.pdf) on 93 gsm vellum with an Epson inkjet and folded it. No whale, on a tablet or against the sky ([`photos/vellum/`](photos/vellum/)). What shows is the front layer.

What was wrong:

- The simulator treated blank paper as perfectly clear.
- The design makes greys by stacking strong opposite colours, like blue over yellow. My renders turned the brightness up 1.5 to 3 times so I could see them, and that hid how dark the result was: about half a percent of the light behind it.
- With that little coming through, I think room light bouncing off the front layer is most of what you see. I haven't measured that.
- It isn't blur between layers: in simulation the whale survives 1 mm of blur per layer.

I tried a lighter design for the vellum (`scripts/lighten.py` and a regenerated one). The whale came out about six times brighter in simulation, but the flat sheet had to be so pale that the sailboat washed out. Not printed.

### The squeeze tube (Dec 5)

A teammate pointed me at [Schrödinger's box](../schrodingers-box/README.md): black and clear cells, and a picture shows only where two layers stack. I built a version from one strip. It folds into a square tube with no floor or lid. Squash it flat one way and each wall lands on a neighbour (walls 1 and 2, 3 and 4). Squash it the other way and the pairs change (2 and 3, 4 and 1). So every wall is used in both pictures and the stack is exactly two layers everywhere.

Going round the loop, the four stacking rules only close if both pictures have the same left-right asymmetry, so both are drawn mirror-symmetric: a sailboat seen head-on and a whale's tail. Checked in code: each squash shows exactly its picture, and any one layer alone is 50% clear inside and outside both pictures.

A crease that's off moves a layer sideways about three times more than lengthwise. So the blocks only use two patterns, top half clear or bottom half clear, which don't care about a sideways slip. Cells are 1.95 mm, pictures are 32 by 46 blocks, walls are 62 by 179 mm.

### Measuring the paper (Dec 7)

[`scripts/make_calibration_screens.py`](scripts/make_calibration_screens.py) makes two full-screen images for a tablet, each with a row of grey squares of known brightness. Photograph the paper on the screen and the squares give the scale, whatever the phone does to the tones. The numbers are in Results. Two things I had wrong: my guess of 75% per sheet (it's 52%), and treating layers as a simple power (the first layer costs half, each later one passes about 70%).

With those numbers, a shaded folded whale on this vellum tops out at a few percent of the light with a washed-out flat picture. Not worth another vellum print. The squeeze tube on vellum should give about 11% against 3% with a perfect fold, 10% against 5% with the fold off by 1 mm (simulation).

### Clear film (Dec 7)

A print shop put [`prints/whale_clear_film.pdf`](prints/whale_clear_film.pdf) and [`prints/squeeze_box_clear_film.pdf`](prints/squeeze_box_clear_film.pdf) on transparency film. The whale sheet is the same design lightened a little (`runs/film_p08`). I assumed film passes 92% per layer and never measured the shop's printer.

The whale failed the other way round: too much light gets through, so the stack never gets dark enough to draw anything. The squeeze tube worked, faintly. The two layers of film bow apart, so they don't line up everywhere.

For the classroom I also estimated the tube with room lights on ([`scripts/box_room_light.py`](scripts/box_room_light.py)): about 3.5 times on film at any room light, and 1.6 times on vellum at 300 lux. That uses guessed values for the tablet's brightness and how much the paper reflects, and the real film result came out at half of it.

### The website (Dec 14)

Wrote the piece up on the project site as the one that didn't work.

## Files

```text
origami/            fold geometry, renderer, solver, sampler
scripts/            generate, score, make print files, squeeze tube, paper measurements
runs/sailwhale_calm the design printed on vellum: sheet, saved views, scores, settings
runs/film_p08       the lightened design printed on clear film
prints/             every PDF that was printed, the folding steps, the calibration screens
photos/vellum       blank layers, the flat sheet and the folded whale on the calibration screen; the whale against the sky
photos/film         the flat sheet and the folded whale on a lit screen
photos/box          the squeeze tube: the strip, 10 sailboat photos, 4 whale tail photos
```

The photos are my own, re-saved without location data. `sheet_robust.png` is what was printed; `sheet.png` is the sheet before `robustify.py`.

## Not done yet

- **A print that works.** Measure the paper and the printer first, put those numbers into the renderer (`--paper_t`, and an ink curve the renderer doesn't have yet), and only then generate. I did it in the opposite order.
- **Front light.** The renderer has no light bouncing off the front of the paper. On vellum I think that's most of what you see.
- **The squeeze tube's missing contrast.** Something stiff to hold the two film layers together should close some of the gap between 1.6 and 3.5.
- **The front layer still leaks the whale** (0.42). A penalty for that exists (`--top_w`) but its one run used the wrong layer order and was never redone.
- **Only one seed and 384 pixels.** Everything ran on a two-core CPU.
