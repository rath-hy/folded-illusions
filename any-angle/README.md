# A picture on folded paper, from any angle

**Started:** 2026-11-19

## What sparked it

The cube anamorphosis (`fold-map/cube_anamorphosis.ipynb`) works from one photo of a folded ChArUco board: find where each face is, then print the picture so it lines up from where the photo was taken. We want anyone to be able to do that with any fold, from whatever angle they like. The plain board gets in the way:
- markers are cut in half by creases;
- a face too small for a whole marker has none;
- its 3.4 mm markers stop reading once the paper is small in the photo or seen at a slant.

The idea: give every face of the crease pattern its own small grid of markers, sized to that face, so no marker crosses a crease, and a marker's number says which face it's on.

## Running it

[`make_print.py`](make_print.py) runs the whole thing. Models: `sonobe`, `kaleidocycle`, `crane`, `fortune-teller`, or any `.fold` crease pattern (with `--sheets`, `--sheet-mm`, `--printed-side`).

```bash
# 1. The calibration sheet: markers on every face, both sides of every sheet, on US Letter pages.
python make_print.py calibrate sonobe              # -> out/sonobe/calibration.pdf

# 2. Print it at 100%, double-sided (flip on the long edge), cut, fold, assemble any way you like,
#    and photograph the model from where it will be seen. Then, per viewpoint, the photo and the
#    picture to show from there (one --view, or several of the same model):
python make_print.py picture sonobe --view side_a.jpg person_a.jpg --view side_b.jpg person_b.jpg
```

Step 2 writes, to `out/<model>/`:
- `picture.pdf`: the print, every sheet's number on its back;
- `guide_A.png`, …: each photo with every face labeled by its sheet's number, so each picture sheet goes where its calibration sheet was;
- `render_A.png` and `compare_A.png`: the photo repainted from the print, what you should see from there.

It works on the full photo (no cropping), about 25 s per view. The picture's colors are printed as they are: faces in shadow come out darker. The picture is centered on the model and sized to the middle 90% of it; `--zoom 1.25` makes it bigger, for thin tips that would otherwise fall past its edge (the kaleidocycle's hexagon points). Color runs `--bleed` mm (default 3) past what the photo shows, but only within each face: never across a crease, onto a tab or over a cut line. [`figures.py`](figures.py) remakes the step-by-step simulation figures in `gallery/`.

## Building the kaleidocycle

A ring of 6 tetrahedra that rolls inside out. Each sheet carries 3 tetrahedra, one per row of 4 triangles. Light gray trapezoids on the sheet are glue tabs. You'll need scissors, a ruler, an empty ballpoint pen for scoring, and double-sided tape or a glue stick.

**Print** `python make_print.py calibrate kaleidocycle` (4 Letter pages):
- double-sided, flipping on the long edge, at 100%, not "fit to page" (the gray square around each sheet must measure 200 mm);
- on matte paper, ideally 100–120 gsm (28–32 lb). Card stock is too thick.

**1. Cut each sheet.** Cut along the outer outline, tabs included. The front (pages 1 and 3) has the tabs on the right and at the bottom. Cut by the front's lines: duplex printing shifts the back by a millimeter or two.

**2. Score and pre-fold.** Score every line, including the tab lines, with the pen against the ruler. Then, with the front facing you:
- **slanted lines:** fold away from you (mountain folds), so the front ends up outside;
- **horizontal lines between rows:** these are the hinges. Fold them hard both ways, several times;
- **tabs:** fold back, behind the sheet.

**3. Join the sheets into one strip.** Lay sheet 2 below sheet 1, both fronts up. Sheet 2's top edge lies exactly on sheet 1's bottom edge, so the staircase carries on. Tape sheet 1's two bottom tabs to the back of sheet 2. You now have one strip of 6 rows; sheet 2's bottom tabs are still free.

**4. Close each row into a tetrahedron.** Start at one end and work row by row. Put tape on the printed side of the row's right-hand tab. Bring the row's left slanted edge over to it and press, with the tab inside under the leftmost triangle. The strip becomes a twisted tube; let it pinch flat along the hinges.

**5. Close the ring.**
- Bend the tube round until sheet 2's bottom end meets sheet 1's top end, which is still open.
- Tape the two free tabs and slide them inside that opening. The left tab goes under the first triangle of sheet 1's top row, the right tab under its third triangle: the two that point down.
- Press the opening flat into a hinge like the others, pressing the tabs from outside (a pencil helps).
- If the ring won't close without twisting, the tabs are swapped.

**6. Break it in.** Roll the ring inward through several slow full turns. It starts stiff and loosens. At its most closed point the center is a pinhole.

**Calibrate.** The faces come round in 4 groups, a new group facing up each quarter turn.
- For each picture: roll the ring to a position, let it settle on the table, and photograph it from where it will be watched (usually above, at a slight angle).
- The underside shows other faces, so one position can also give a second picture, from below.
- Use soft, even light (a window, overcast daylight) and no lamp straight on: glare on toner hides markers.

Then:

```bash
python make_print.py picture kaleidocycle --view pos1.jpg picture1.jpg --view pos2.jpg picture2.jpg
```

Check `render_*.png`, then print `out/kaleidocycle/picture.pdf` the same way. Build it the same way, but cut and fold by the gray lines on the **back** (the inside), and keep the same assembly: sheet 1 above sheet 2 (the numbers are on the backs), the same edges joined. Each picture shows when the ring is rolled to its position.

## How it works

- **[`layout.py`](layout.py): the calibration sheet.**
  - **Faces:** from a Flat-Folder `.fold` crease pattern, or from a grid. The seamless cube's visible faces are 50 mm squares of a 4 x 4 grid.
  - **Margin:** each face is shrunk by a 0.75 mm margin.
  - **Grid:** a grid of square cells is laid along one of the face's edges, each holding a marker with a white gap around it. (It started as ChArUco, alternating black cells and markers; see the Nov 19 entry on patterns.)
  - **Rims:** cells on the rim are stretched out to the face's edge. A stretched marker is warped into its quad with a homography, and it's kept only if its smallest printed bit stays above the readable minimum and no corner is sharper than 40°.
  - **Cell size:** each face takes the largest cell (up to 16 mm) that still gives it 4 markers.
  - **Faces too small for any marker:** they get speckle (random blobs), so their pattern can still be matched.
  - **Records:** marker numbers run on across faces, and the layout records each one's face. `charuco_layout` describes fold-map's plain board the same way, for comparisons and for reading old photos.
- **[`recover.py`](recover.py): photo to map.**
  1. Detect markers, and look up their face.
  2. Fit one homography per face. Grouping is loose, since bowed faces miss a single homography by several pixels.
  3. Refine with ECC (enhanced correlation coefficient), which aligns the face's whole printed pattern to the photo. It grows out from the markers that were read: first near them, then the whole face. This matters when only one small marker was read, whose corners extrapolate badly.
  4. For paper that bows, align patches of the face the same way, in rounds of shrinking size. Fit a thin-plate spline through the patches, plus the marker corners where no patch reached, such as a curled rim. Patches that lock onto the wrong spot of the repeating pattern are dropped.
  5. Assign every pixel to a face. A face covers its outline mapped into the photo, but only near where its pattern matched. Where two outlines overlap, the face whose pattern matches better over the whole overlap wins it, since paper doesn't pass through paper.
- **[`recover.py`](recover.py): 3D.**
  - **`face_poses`:** each face's pose, given the camera matrix (from the EXIF focal length).
  - **`calibrate_focal`:** the focal length from the photo itself, treating each face as a view of a flat target. It needs faces at clearly different angles, and it's rough with bowed paper.
- **[`picture.py`](picture.py): map to print.**
  - **`project_picture`:** colors every visible sheet point with the picture's color where it lands, plus 3 mm of bleed (within the same side of the same sheet).
  - **`merge_prints`:** one print from several viewpoints. A face seen from two goes to the photo that shows it larger.
  - **`number_sheets`, `assembly_guide`:** each sheet's number on its back, and each photo with its faces labeled by sheet number.
  - **`predicted_view`, `fill_seams`:** shows what you should see from the camera, with the thin seams between faces given to the nearest face, as the bleed does on paper.
  - **`compare_folds`:** measures how far two folds of the same sheet differ, seen from one tripod spot.
- **[`simulate.py`](simulate.py): testing without paper.**
  - **Models:** folds the sheet in 3D: the cube's corner, a zigzag of parallel creases, or any flat Flat-Folder model with its layers stacked. Faces can bow.
  - **Rendering:** renders from any camera, with shading, blur and noise, and keeps the true sheet point behind every pixel.
  - **Errors:** in photo pixels, which is how far off a picture would land.
- **[`any_angle.ipynb`](any_angle.ipynb):** the walkthrough. It runs on a CPU in about two minutes, and its outputs are saved.

## Results

**How we know:** simulation for the per-face sheet, which hasn't been printed or folded yet. The recovery pipeline also ran on one real photo: fold-map's ChArUco cube, `holbein_cube.JPG`. Numbers are measured.

**Accuracy comes from the pattern, not the marker corners.**
- **Marker corners:** blur shifts detected corners by up to about a pixel (0.5–1.2 px on the simulated cube), and the checker corners by 0.2–0.7 px. Fitting to them adds that error back.
- **ECC on flat faces:** on simulated flat faces, ECC brought each face to within 0.02–0.06 px. All views were 100% within 1 px, with a median of 0.01–0.04 px.
- **Bowed faces:** with up to 1 mm of bow on a 50 mm face, markers alone put about half the paper within 1 px (median 1.0 px). Patches and the spline raise that to 83–89% (median 0.3 px), with 95–99% within 2 px.

**A real photo.** The new pipeline ran on fold-map's real cube photo, with fold-map's board described as a layout. fold-map's pipeline measures checker corners there, and the new pipeline never uses them, so they test points it wasn't fitted to:

| face | median | 95th percentile |
| --- | --- | --- |
| left | 0.03 mm | 0.09 mm |
| right | 0.04 mm | 0.07 mm |
| top | 0.10 mm | 0.47 mm |

- **The top face:** it's the most foreshortened and the most curled at its rim, and errors grow toward its edges.
- **What it took:** the first version grouped markers strictly, as for a flat face. It kept only 20 of the top face's 42 markers and missed by up to 100 px. Grouping loosely and starting the patches from a spline through all the marker corners fixed it. The simulation hadn't caught this, because its bows were too gentle.

**A picture appears from the camera.**
- **The check:** recover from a simulated photo of the bowed cube, project a test picture, then fold the print in simulation and photograph it from the same spot.
- **Result:** the picture comes back with a mean color error of 0.025–0.03 (out of 1), after correcting for each face's lighting. Only 2–5% of pixels are off by more than 0.15, along sharp edges. Rings and grid lines run straight across the cube's edges.

**Per-face sheet vs. the plain board.** Twelve random views per model, at 1600 x 1200 pixels and 0.9 to 4 model sizes away. All three sheets ran through this folder's pipeline, so this compares sheets, not fold-map's own pipeline. Each cell shows paper within 1 px / paper missing:

| model (views within) | per-face, 16 mm cells | per-face, 12 mm cells | ChArUco 44 x 44 |
| --- | --- | --- | --- |
| cube corner, faces bowed up to 0.8 mm (30° of its diagonal) | 91% / 4% | 93% / 4% | 74% / 26% |
| zigzag of four strips, bowed up to 0.5 mm (35°) | 90% / 10% | 64% / 36% | 31% / 68% |
| crane, flat-folded (55° of straight on) | 61% / 29% | 59% / 29% | 29% / 69% |

In the farther half of the views (under 2 to 3.3 px per mm of paper), the plain board recovered nothing on the zigzag or the crane and 55% of the cube; the 16 mm sheet kept 82%, 47% and 95%.

- **Small or slanted paper:** the plain board's markers stop reading, and whole faces are lost.
- **Cell size:** 12 mm cells beat 16 mm when the paper is close, because more markers means more starting points. They lose when it's far, because the markers become too small.
- **The crane** is the hardest case:
  - **Seen from an angle,** many of its faces show only a sliver, with every marker under another layer.
  - **`fill_untagged`** recovers a few of those faces, given the camera's focal length. On three crane views it found 1–2 faces each and barely changed the totals.
  - **Its first version** invented faces on the backdrop: a smooth color gradient there correlated 0.69 with a face's big black cells. Scoring candidates by local, windowed correlation fixed that.

**3D.** On the simulated cube:
- **Face poses:** within 1° and 1% of the true distance.
- **Focal length:** with three flat faces in view, it comes out within 0.1% of the truth, from the photo alone. With only two bowed faces in view it was 4% off.
- **Fill:** a zigzag face whose markers were all dropped was found again at a fold of 90.0°, with 99.9% of the paper within 2 px.

**No fractal markers.** OpenCV doesn't have them (they're in the separate ArUco library), and per-face sizing plus ECC already reads faces across the distances tested.

## A color code for faces with no readable marker (Nov 19, later)

**The idea.** The crane's slivers and far, foreshortened walls are often visible but carry no readable marker. ECC can align them precisely, but only from a start within a few mm. So the white paper is tinted with a u/v color code: each place on the sheet has its own color, and a pixel's chromaticity says roughly where on the sheet it is.
- **Brightness cancels:** the code keeps r + g + b constant, so shading divides out.
- **The gray print is unchanged:** marker detection and ECC don't see the tint. A test checks this.
- **Speckle for small faces:** faces too small for a marker get speckle (random blobs at three sizes, as in digital image correlation) instead of a checker. Every patch of it is different, so a search can't settle on the wrong repeat.

**How it runs** (`recover.seed_from_color`, after `recover`):
1. **Calibrate:** fit the colors from the paper already found by markers. If too little was found to fit, use the colors as printed.
2. **Decode:** read a rough sheet position for each unclaimed pixel that has the print's texture.
3. **Rough map:** fit an affine map per face, with RANSAC.
4. **Search:** try every shift within 10 mm by masked correlation.
5. **Refine:** ECC, with the kind of fit set by the visible shape: shifts, then rotation, then affine, then homography.
6. **Validate:** keep a face only if its printed pattern then matches.

**Results.** Simulation, 8 random views per model. Degraded means light bounced between facing paper, white balance off by up to 10%, and JPEG at quality 85.

| model | condition | paper missing: coded sheet, then with seeding | within 2 px | color alone, median |
| --- | --- | --- | --- | --- |
| deep zigzag, 10 strips at 120° | clean | 16.9% → 2.3% | 83% → 92% | 3.8 mm |
| deep zigzag | degraded | 15.3% → 13.4% | 84% → 85% | 10.4 mm |
| flat crane | clean | 27.8% → 24.8% | 66% → 68% | 7.7 mm |
| flat crane | degraded | 26.1% → 25.1% | 66% → 67% | 10.5 mm |
| cube | either | nothing to find | | 2.3 / 4.6 mm |

- **The coded sheet alone changes nothing,** as intended.
- **Where seeding helps:** faces that are big but far or steep, with marker bits under 1.5 px across. On the zigzag at 42 cm, it found 5 walls the markers missed, taking missed paper from 34% to 5% (the test checks this view).
- **Its cost:** some seeded faces land 2–3 px off, which raised the share off by more than 3 px from 0.1% to 3.2% on the clean zigzag.
- **The crane gains about one face per view.** Its missing paper is mostly faces too small or too thin to align even from a perfect start.

**What hurts the color, one effect at a time** (zigzag; paper missing after seeding):

| condition | paper missing |
| --- | --- |
| clean | 2.3% |
| interreflection | 4.5% |
| white balance off by up to 10% | 9.0% |
| JPEG at quality 85 | 14.6% |
| JPEG at quality 95 | 2.6% |

JPEG halves color resolution, and a far face is only a few pixels of color. So the lighting worry is real but smaller than compression: **photograph at high quality or in RAW.** The simulated interreflection is crude: one bounce, no occlusion, and it errs high.

**Two bugs found on the way:**
- **The backdrop decoded as paper.** A smooth colored backdrop decodes into a smooth, consistent field of sheet positions. It outvoted the real slivers: only 1–17% of the pixels decoded onto an unfound face were really on it. Decoding only where there's printed texture fixed it (78–97%).
- **Fits ran off on slivers.** A full homography fitted to a thin sliver runs off even from the true answer. Matching the kind of fit to the visible shape fixed that.

**How we know:** simulation only. Real interreflection, real printer colors and real phone processing are untested. It's off by default: pass `color_code=0.35` to `face_layout`.

## Fitting each face to its own pixels (Nov 19, later)

**What showed it:** a stage-by-stage view of the crane. ECC made a wing tip worse than the markers alone: up to 6.7 px off, where the markers had 1.0 px.

**The cause:** paper from other layers lying on top of the face. Its black cells look enough like the face's own print to pass the agreement test, so 11.7% of the pixels ECC fitted belonged to another layer. They tilted the homography slightly. The tip is 25 mm of plain paper with no pattern, so its position is pure extrapolation, and the tilt grew to 6 px there. Run on only the truly visible pixels, the same ECC was within 0.19 px.

**The fix:** `recover` now runs twice (`passes=2`). The first pass fits and shares the pixels out; overlaps go to whichever face matches better over the whole overlap. The second pass refits each face's ECC and bending to only the pixels it won.

**Results:**

| | before | after |
| --- | --- | --- |
| crane view, within 1 px | 86% | 90% |
| that face's worst point | 6.7 px | 0.13 px after the second ECC, 0.8 px after bending (on a flat face the spline adds a little noise) |
| crane sweep (12 views, 16 mm cells), within 1 px | 60.8% | 62.9% |
| cube and zigzag sweeps | | unchanged |

Another face in the same view (23) still reaches 4.4 px at its worst point.

**How we know:** simulation.

## Plain paper at the tips (Nov 19, later)

**The symptom:** the crane's tail and wing tips printed white in the simulated result, even though their faces had been found.

**The cause:** to stay off the backdrop, the face-assignment step only kept a face's pixels near places where its printed pattern matched. A tip past its last cell is plain white paper, with nothing to match, so it was dropped, and the print leaves unassigned paper white.

**The fix:** plain paper is now checked by brightness instead. It should be as bright as the face's white (or black) print measured where the pattern did match. Such pixels count if they connect to matched pixels of the same face, which keeps a backdrop of the right brightness out.

**Results:**

| | before | after |
| --- | --- | --- |
| crane view, paper missed | 8.5% | 4.5% |
| crane view, within 1 px | 90% | 93% |
| crane view, picture error | 0.056 | 0.040 |
| crane sweep (16 mm cells), missing | 29.0% | 26.1% |
| crane sweep (16 mm cells), within 1 px | 62.9% | 64.6% |
| cube sweep, missing | 3.5% | 2.5% |

False paper is unchanged. What still prints white on the crane is faces that were never found: the big triangle at the base of the neck and the beak tip.

**How we know:** simulation.

## A bug in the crane's simulation, and specks on the print (Nov 19, later)

**The crane numbers above were too low.** Flat-Folder's crease pattern and folded state list the crane's faces in different orders for 19 of its 72 faces. The simulator numbered its truth by the folded state, while everything else numbers faces by the crease pattern. The rendered photos were right, but scores on those faces were computed against the wrong face. `from_flat_folder` now numbers faces as the crease pattern does.

Re-measured on 8 random views with 16 mm cells:

| crane | before the fix | after |
| --- | --- | --- |
| within 1 px | 64.6% | 68.1% |
| off by over 3 px | 6.5% | 6.4% |
| missing | 26.1% | 22.7% |

The other crane figures in this README predate the fix. They're pessimistic, but each comparison within a section used the same scoring.

**Specks on the print.** Single photo pixels along creases sometimes map to isolated sheet points, and the bleed grew each one into a 6 mm blob on the print. `project_picture` now drops visible pieces under 2 mm² first (`min_piece_mm2`). On the crane view, that left only the 9 real pieces, each 96–100% truly visible.

**Paper claimed by the face underneath.** When a face on top is never found (on the crane, the triangle at the base of the neck: all 4 of its markers unreadable), the face under it can claim some of its pixels. The claimed pixels only weakly match the lower face's print, with a local correlation around 0.35 against 0.8–1.0 for real matches. Raising `assign`'s `reject_ncc` turns this wrong paper into missing paper:

| reject_ncc | off by over 3 px | missing | within 1 px |
| --- | --- | --- | --- |
| 0.2 (default) | 6.4% | 22.7% | 68% |
| 0.35 | 3.9% | 25.7% | 68% |
| 0.45 | 2.7% | 27.6% | 69% |

The cube and zigzag don't change at any of these settings. The real fix is finding the face on top.

## Simplified (Nov 19, later)

The code went from 2,210 lines to 1,969, with the same results on the step-by-step check:

| | before | after |
| --- | --- | --- |
| cube, within 1 px | 94.9% | 94.9% |
| cube, picture error | 0.029 | 0.029 |
| crane, within 1 px | 93.0% | 93.3% |
| crane, missing | 4.5% | 4.3% |
| crane, picture error | 0.040 | 0.042 |

- **Removed:**
  - **Checker corners:** nothing used them once ECC replaced the corner refit.
  - **The checker texture:** faces too small for a marker always get speckle now.
  - **`fill_untagged`:** finding a face by folding it about a crease. It found 1–2 crane faces per view, needed the focal length and was in no default path. The color code covers the same need, and fitting the whole known shape would replace it properly.
- **Merged:**
  - **`refine_ecc` and `refine_from_guess` became one `align_face`.** It starts either from markers (growing out from them, always a homography) or from a rough guess (shift search, then coarse to fine, with the kind of fit set by the visible shape). Applying the shape rule to marker-started faces too cost the crane 2.6 points within 1 px, so they keep homographies.
  - **Three ways of flattening a face through a warp became `_flatten`.**
- **Restructured:** `assign` is now three named steps (`_claim`, `_front_faces`, `assign`), with the same rules. The simulator's interreflection is a helper that takes each face's area from the sheet (faces are rigid).

**How we know:** the step-by-step figures (one simulated view each of the bowed cube and the crane). The tests and sweeps weren't rerun after this change.

## A marker in every cell (Nov 19, later)

**Why the black cells went.** ChArUco's black cells exist for its checker corners, and nothing has used those since ECC replaced the corner fit. Two ways to put information there were tested against the current layout, all through this pipeline, on 12 random views per model:
- **grid:** every cell a marker.
- **nested:** ChArUco, with a small marker inside each black cell.

| | ChArUco (old) | grid, cells ≤ 16 mm | grid, cells ≤ 25 mm | nested |
| --- | --- | --- | --- | --- |
| cube (bowed): within 1 px / missing | 92.1% / 2.5% | **95.2% / 0.9%** | 90.6% / 1.4% | 93.6% / 2.4% |
| zigzag: within 1 px / missing | 90.0% / 9.9% | **95.6% / 4.3%** | 94.7% / 5.0% | 84.4% / 15.6% |
| crane: within 1 px / missing | 64.7% / 26.1% | **70.4% / 19.9%** | 70.7% / 19.3% | 65.4% / 22.7% |

- **The grid wins near and far.** On far zigzag views it went from 81% to 92.5% within 1 px; on near crane views, from 82% to 90%.
- **Bigger cells didn't help.** With cells up to 25 mm, a cube face gets 4 markers instead of 9, and close views got worse (84% within 1 px against 92.5%). More starting points matter more than marker size, as long as markers stay readable.
- **Nested was worse far away.** On far zigzag views it was 70% within 1 px, likely because the small markers blur to gray and lose the contrast the alignment relies on (not verified).
- **The grid's costs:** a little more wrong and false paper on the crane (over 3 px: 6.5% to 7.0%; false: 0.2% to 0.5%), and more marker numbers (cube 144, crane 220, of 1,000).

The grid with cells up to 16 mm is now the only pattern. `charuco_layout` still describes fold-map's board, black cells and all, for its photos.

**How we know:** simulation, 12 views per model.

## Simplified again (Nov 19, later)

- **Shared helpers:** `px_per_mm` and `intrinsics` each had a copy in `recover.py` and in `simulate.py`; there's now one copy each, in `layout.py`.
- **One scoring routine:** color seeding validated candidate faces with its own copy of the pattern scoring. It now uses `_claim`, the same scoring face assignment uses.
- **Dropped:** a few one-use helpers and parameters.
- **Tried and kept as it was:** letting RANSAC handle a face with a single marker, instead of solving its four corners exactly, cost one crane view 1.2 points within 1 px. The exact solve stays.

The step-by-step figures match the previous run (cube 98.4%, zigzag 74.8% plain and 97.3% with color, crane 97.7% and 96.2%), and the tests pass.

## Both sides of the paper (Dec 1)

For models that show both sides, `face_layout(..., sides=2)` put markers on the back too. (Since Dec 3 every layout is two-sided and `sides` is gone; see "Several sheets, always both sides".)

**How it's laid out:**
- **The back isn't a mirrored copy.** A mirrored marker reads as an invalid code, so each back face gets its own grid of ordinary markers, readable from that side, with new marker numbers.
- **Coordinates:** the back is drawn beside the front, as one sheet twice as wide. The back is x in [S, 2S], seen from the back, so front point (x, y) is at (2S − x, y). The back of face f is face f + N.
- **Recovery is unchanged:** "face 2, back side" is simply another face.
- **What does change:** the things that assumed a square sheet. Rendering, the color code and the `Print` sampler now handle the wider sheet. `save_pdf` and `save_print` write one page per side; print them double-sided, flipping on the long edge.

**Printer alignment:** front and back won't line up exactly, typically by a millimeter or two. That doesn't matter for calibration, since each side is measured by its own markers. It does matter for the picture print, whose back may sit a little off. Bleed covers part of that.

**Results:** a staircase seen from below its steps shows 48% front and 52% back (simulation, one view):

| | one-sided sheet | two-sided sheet |
| --- | --- | --- |
| paper within 1 px | 48% (the back is blank and can't be mapped) | 100% |
| picture error | 0.118 | 0.030 |

**How we know:** simulation, one view, plus a test on that view. The simulator now prints the back of a two-sided sheet (then `photograph(..., back_offset=N)`; since Dec 3, `photograph(model, layout, ...)`).

## The fortune teller (Dec 1)

**It shows only one side of the paper.** I first said it shows both, and I was wrong. Following the folds:
- **Step 1:** the corners fold to the center onto side A.
- **Step 2:** turn the sheet over; the corners fold to the center again, onto side B.

The toy's inside and outside both show side B, the side facing down at the start, and side A ends up pressed against itself. That's why instructions say to start colored side down. A one-sided sheet does, printed on the side that faces down when you start folding.

**The crease pattern** is [`models/fortune_teller_cp.fold`](models/fortune_teller_cp.fold), written by hand:
- **Geometry:** a 4 × 4 grid of 50 mm squares plus both diagonals of each quadrant, which is 25 vertices, 56 creases and 32 right-triangle faces.
- **Where the creases come from:** corners to center (the diamond through the edge midpoints), corners to center again from the other side (the quarter lines), then folds in half both ways (the midlines and long diagonals).
- **Checks:** every interior vertex meets Kawasaki's condition (a test checks this).
- **Left open:** mountain and valley aren't assigned (`U`). The layout only needs the faces.
- **Its sheet:** every triangle gets 4 markers in 12.1 mm cells, 128 markers in all.

**A 3D model for the simulator,** `simulate.fortune_teller`:
- **Its shape:** folded, the fortune teller is the sheet's middle 100 mm square in 8 rigid triangles. Each runs from the center C through an edge midpoint M to a corner K. Each has an inside surface (where the numbers go) and an outside (the finger pockets).
- **Which faces show:** the model follows the folds by composing reflections, which finds the crease-pattern face showing on each surface: 8 inside and 8 outside. The other 16 stay hidden in the base.
- **Its pose:** partly open, as a corrugated bowl. C is at the bottom, each M at height `open_mm`, the corners up and out. Every edge keeps its true length (to 1e-11 mm).
- **What it leaves out:** the pockets' thickness and the paper's curl.

Step-by-step figures (simulation, one view each):

| view | faces found | within 1 px | unmapped | picture error |
| --- | --- | --- | --- | --- |
| above, looking in | 7 | 94.7% | 2.1% | 0.040 |
| above, color-coded | 7 | 92.3% | 2.3% | 0.040 |
| low, from the side | 6 | 82.6% | 8.6% | 0.055 |
| side, color-coded | 6 | 81.0% | 9.0% | 0.056 |

From the side, one face is nearly edge-on and none of its markers read, and a steep sliver stays over 3 px off. The color code doesn't help at that angle.

**Figures:** regenerate them with `simulate.fortune_teller` (they aren't in `gallery/`).

## How much bending recovery can take (Dec 3)

Paper that bends instead of folding flat (pulled petals, curls) isn't a problem for recovery as such. Recovery never uses the folding sequence. It assumes only that each face of the crease pattern is close to a plane, plus a smooth deviation (a homography and a thin-plate spline). The question is how far a face can bow before that breaks.

**Test:** the cube with every 50 mm face bulging out of its plane by a given amount, largest in the middle, from 4 views (simulation).

| bow | within 1 px | within 2 px | missing | markers read |
| --- | --- | --- | --- | --- |
| 0 | 100% | 100% | 0% | 27 |
| 1 mm (2% of the face) | 86% | 97% | 0.9% | 26 |
| 3 mm (6%) | 63% | 78% | 2.5% | 20 |
| 6 mm (12%) | 33% | 49% | 16% | 11 |
| 10 mm (20%) | 7% | 19% | 49% | 4 |

Past a few mm, the markers themselves bend and stop reading, and the spline has too few points to follow the shape.

**A fix this test turned up:**
- **The regression:** since every cell got a marker, a spline through the marker corners follows a bow better than the patch alignment, which was tuned for the sparse ChArUco markers. Bending was making bowed faces worse than skipping it (1 mm: 80% within 1 px, against 95% for the marker spline alone).
- **The fix:** `refine` now builds up to three candidates per face: the ECC homography, the marker spline, and patches. It keeps the one whose print lines up best with the photo (`_alignment`, the mean local correlation).
- **Results:** within 1 px at 1, 3, 6 and 10 mm went from 80, 46, 31 and 6% to 86, 63, 33 and 7%. Flat faces stay at 100%.
- **Cost:** the crane figure slipped from 96.7% to 95.1% (and 95.2% to 93.4% color-coded), because the score sometimes keeps the slightly worse candidate.
- **Simplified:** the "bowed face" special case and the marker corners mixed into bending are gone (dropping the corners made no difference).

## Several sheets, always both sides (Dec 3)

Models made of several sheets (modular origami) need one layout across all of them, so the canvas changed:
- **Rows are sheets, columns are sides.** Sheet j's front is x in [0, S], y in [jS, (j+1)S]; its back is beside it, x in [S, 2S], mirrored as before (front (x, y) is back (2S − x, y)). `face_layout` takes one sheet's faces or a list of them, one per sheet.
- **Every layout is two-sided.** Even when a model shows one side, the other side is laid out and printed. It costs nothing but ink and makes every model work the same way. `sides` and `back_offset` are gone. Face numbering: `faces[:N]` are the fronts of all sheets in order, and the back of face f is f + N (`layout.n_front`, `layout.to_back`, `layout.sheet_of`).
- **Marker budget.** DICT_4X4_1000 has 1,000 markers, and `face_layout` now raises if a layout needs more. (A `use=` option to mark only some faces was added here and removed on Dec 4: every face gets markers.)
- **Printing.** `print_pages` (used by `save_pdf` and `save_print`) packs as many sheets onto each page as fit (A4 then; US Letter since Dec 4), each with a cut line and its number, then a back page with every sheet where its front is, seen from behind. Print double-sided at 100%, flipping on the long edge.
- **Simulator:** `photograph(model, layout, print, camera, ...)` reads the side each pixel shows from the layout.

Regenerated on the new canvas (simulation, one view each), the earlier figures match or slightly beat the last run: cube 98.5%, zigzag 74.9% plain and 97.6% color-coded, crane 95.5% and 94.5% (from 95.1% and 93.4%: the 1% of the crane that shows its back now has markers), staircase 99.9%.

## The Sonobe icosahedron (Dec 3)

**Why it:** 30 identical units, each folded flat, assembled into an icosahedron with a three-sided pyramid on each of its 20 faces. Every visible face is a flat triangle in a known 3D pose, which is what recovery wants, and the model has faces at many angles.

**The crease pattern,** [`models/sonobe_unit.fold`](models/sonobe_unit.fold) (supplied, then checked):
- **Fold angles:** the flap creases are 67.66°, which is the icosahedron's dihedral angle (138.19°) plus twice the angle a pyramid face makes with its base (54.74°), minus 180°. The pyramid's own creases are 90°. Both are what an icosahedron of cube-corner pyramids needs.
- **Rigid folding:** folding the pattern face by face from one face, with those angles, puts every vertex in the same place whichever path reaches it, to 5e-16.
- **Visible faces:** the four flap triangles that show (crease-pattern faces 13, 14, 15, 19 / 5, 6, 7, 20, two per flap) cover the four quarters of the unit's central square.

**The 3D model,** `simulate.sonobe_icosahedron`: unit j lies along the icosahedron's edge j, its center diagonal on the edge (edge length S/2), its four visible triangles going to the two pyramid apexes beside that edge. Each unit is turned so its colored side (the back of the sheet, which starts face down) faces out. 120 faces, every edge its true length (to 1e-6 mm; a test checks this, the colored side out, and the layout).

**Its sheets:** 30 sheets of 75 mm. At first only the 120 faces this model shows got markers (480 markers), to stay under DICT_4X4_1000's 1,000. That was a mistake, corrected the next day: the method must not assume which faces show, and the real assembly showed different ones (see Dec 4 and 5).

**Analysis** (simulation, one view at 190 mm, 75 mm units, with that 480-marker sheet):

| | faces found | within 1 px | unmapped | picture error |
| --- | --- | --- | --- | --- |
| plain | 27 of 48 | 90.2% | 9.8% | 0.052 |
| color-coded | 25 of 48 | 88.0% | 12.0% | 0.057 |

- **What's missed:** the 21 faces it misses are the partly hidden ones, tucked between neighboring pyramids or nearly edge-on (under about 2,000 px each). Together they're 9% of the paper in view. Faces it finds are almost all within 1 px.
- **Color didn't help here**, as with the fortune teller at a slant: the missed faces are small and steep, not just short of markers.
- **Small markers:** 4.6 mm cells are near the limit at this distance. Bigger units (or a closer photo) would read more of them.

**Not simulated:** the units' thickness and the small gaps where the tabs tuck into pockets.

## Markers on every face (Dec 4)

Every face of every sheet now gets markers on both sides, with no exceptions: the method shouldn't need to know which faces will show. For the Sonobe that's 1,440 faces and 5,760 markers (4 per face, 4.6–6.8 mm cells), more than any OpenCV dictionary has.

**A bigger marker set, `4X4_EXT`** (`layout.aruco_dictionary`, now the default):
- **What's in it:** every 4×4 code with an even number of black bits, one per rotation, skipping codes that equal one of their own rotations and codes with fewer than 4 black or white bits. That's 8,072 markers.
- **Why it's as safe as DICT_4X4_1000:** two even codes always differ in at least 2 bits, in any rotation, so a single misread bit is rejected rather than read as another marker. DICT_4X4_1000's own minimum distance is also 2, with no error correction. A test checks this for all pairs.
- **The cost:** half of all 4×4 codes are now valid, so random patterns pass as markers more often.

**Also:** pages are US Letter, 6 Sonobe units per page; identical sheets are tiled once (the 30-sheet layout builds in 5 s).

**A check of the printed sheet** (one phone photo of a flat page at a steep angle; real paper, real printer):

| part of the page | small markers (4.6 mm) | large markers (6.8 mm) |
| --- | --- | --- |
| near, in focus (15–20 px/mm) | 96% | 100% |
| middle, softer and steeper (10–12 px/mm) | 59% | 83% |
| far, out of focus | 0% | 0% |

- **Focus, not size:** the far units are about as many px/mm as the middle ones; depth of field lost them.
- **False reads:** 4 of 320 reads (1.25%), all in the half-blurred band.

## The real Sonobe (Dec 5)

All 30 units folded from the printed sheets, assembled at random, and photographed with a phone. Recovery ran on the photos as they are (real paper, real light):

| photo | markers | faces | paper in view mapped |
| --- | --- | --- | --- |
| partial model, 6 units | 36 | 16 | most (not measured) |
| assembled, at a slant | 50 | 21 | 75% |
| from above, along a 5-fold vertex | 64 | 29 | 83% |
| from the side, hard side light | 60 | 25 | 72% |
| side A of a two-view pair | 52 | 27 | 82% |
| side B (opposite) | 46 | 22 | 79% |

"Mapped" counts bright pixels near the model as paper, so a white cable in one photo lowers its figure a little.

- **No false reads on the models.** Every marker read on the partial model came from the 6 units on it.
- **The real fold shows different faces than the simulation.** The real units show crease-pattern faces 3, 7, 9, 11, 16 and 19 on the front of the sheet; the simulated assembly assumed 13–15, 19 and 5–7, 20 on the back. With markers only on the simulated ones, these photos would have found almost nothing. Marking every face is what made this work. (`simulate.sonobe_icosahedron` is unchanged and still assumes the other faces.)
- **What's missed:** faces nearly edge-on to the camera, and faces in deep shadow. Many markers aren't found at all because their black border runs into a flap edge or crease shadow and no closed square is seen. One marker plus the printed pattern is enough to map a face, so this costs little.
- **What helps:** a head-on view (from above along a vertex was best), soft even light, the model filling the frame.

**Two viewpoints, two pictures.** Photos from opposite sides of the same assembled model share no faces at all, so each side can show its own picture with no conflict (`merge_prints`; `make_print.py picture` with two `--view`s). With two portraits, both faces came out recognizable, with thin cracks along some seams and white wedges at the rim (`gallery/two_people/`).

**Assembly order needn't be tracked.** A marker's number says which sheet it's on and which face of it, so each photo records where every visible unit sits. The picture print puts each sheet's number on its back, and the assembly guide labels the photo: swap each picture unit in for the same-numbered calibration unit.

**Fixed along the way:**
- **Bleed crossed sheets:** the 3 mm bleed ran past a sheet's edge onto its back and into the next sheet on the canvas. It now stays within one side of one sheet.
- **`predicted_view` failed on large photos** (OpenCV's remap is limited to 32,767 px per side; it was given every paper pixel as one column).

**Lighting compensation removed.** The print used to darken faces that were brighter in the calibration photo, to cancel the lighting. Since print can only darken, one face in deep shadow darkened the whole picture, and it only helps under the same light as the photo. The picture's colors are now printed as they are; the point is the mask, where each face shows.

**One command.** The scripts that ran all this lived in a scratch folder; they're now [`make_print.py`](make_print.py) (see "Running it") and [`figures.py`](figures.py).

## Framing, a real crane, and seeding faces from neighbors (Dec 5, later)

**Framing.** The picture used to be centered on the bounding box of all mapped paper. On a crane photographed with one wing mapped and the other not, that put the picture's center beside the body, and half the portrait fell on the gap between wing and body. `picture_frame` now centers on the mapped paper's centroid and sizes the picture to the box holding the middle 90% of it each way, so a long thin flap can't pull it off the main body.

**A real crane**, both sides photographed, one portrait each: 8 faces per side (the two halves of the body, a wing on one side, the small flaps at its base), with the face continuous across the body's center crease. The other wing, the neck and the tail weren't mapped: they're thin, often at a slant, and on one wing the toner's glare washed out the markers. The Sonobe looked better and is the one being taken forward.

**Seeding faces from their neighbors: tried and removed.** Two faces that share a crease meet along it in 3D, so a face with no readable marker is its neighbor's plane turned about the crease. Each fold angle predicts its homography (from the neighbor's homography and the phone's focal length), the best-matching angles were refined with ECC, and a face was kept only if markers read on the photo flattened through its new map belonged to it and its pattern matched.
- **It works where it applies.** On the simulated cube with one face's markers deleted, it found that face every time: 69–75% of paper within 1 px became 100%, with no wrong faces.
- **The pattern alone isn't enough.** Faces' marker grids look alike, so the first version accepted a hidden face folded into a visible face's place. Reading markers on the flattened photo is what tells them apart.
- **It found almost nothing on the real photos:** 1 face in 7 photos (5 Sonobe, 2 crane). On the Sonobe a unit shows two pairs of crease-sharing faces (3 and 19, 9 and 11); when one of a pair is found and the other isn't, the other is usually turned away at the rim. The real misses are whole units at the rim with no face read, whose only neighbors are on other sheets. On the crane, flat folds put a face's crease-pattern neighbors underneath it.
- **What the misses point to instead:** fewer, bigger markers with more white around them (rim faces read nothing at all; needs a reprint), and soft light or several shots with the light moved (glare and shadow).

## The kaleidocycle (Dec 6)

A ring of 6 tetrahedra that rolls inside out endlessly. Each tetrahedron's 4 faces take turns facing up, so up to 4 pictures, one per quarter turn, can come from one model. All of its faces are large, flat and the same shape, with nothing tucked over them. The preset is `kaleidocycle`, from [`models/kaleidocycle.fold`](models/kaleidocycle.fold): 2 sheets of 3 tetrahedra, joined end to end.

- **Not regular tetrahedra.** The first draft used equilateral triangles. A ring of 6 regular tetrahedra can be assembled but collides partway round (published, and confirmed by tracing the linkage's motion with collision tests). The ring turns freely while hinge length ≤ 2/√3 × the distance between a tetrahedron's two hinges.
- **The ratio is 1.12.** The center closes completely only at that limit. At 1.0 the smallest center opening is 8 mm across; at 1.12 it's under 2 mm, and the 3% of clearance before collisions leaves room for paper thickness.
- **Faces are 53 × 60 × 60 mm triangles**, each with 4 markers of 12.6 mm cells, front and back.
- **Glue tabs and fold lines.** A `.fold` can list edges that get glue tabs (`"any-angle:glue_tabs"`; `layout.fold_tabs`), drawn on both prints in light gray. The picture print now also carries every face's outline (`picture.fold_lines`) in thin gray wherever nothing is painted, mostly the backs. The kaleidocycle has to be cut and scored along exact lines; the Sonobe never needed them.

**Real paper: two pictures that swap by rolling.** One calibration print, folded, photographed in 2 poses one roll apart (12 faces each, together all 24 outside faces). Markers read: 40 and 46 per photo, and every visible face was found. A spring wreath and a winter wreath were placed on them (`--zoom 1.25 --bleed 15`), printed, folded and photographed once in each pose. Judged by eye: both wreaths are continuous across the creases, with jogs of about 1 mm.
- **Same way up matters.** A first pair of poses that needed the ring flipped over between them gave a scrambled winter until the print was turned over too. Poses one roll apart avoid that.
- **Bleed of 3 mm left a white triangle** at a tip near the center hole that neither photo showed; 15 mm filled it.
- The prints are [`prints/kaleidocycle_calibration.pdf`](prints/kaleidocycle_calibration.pdf) and [`prints/kaleidocycle_wreaths.pdf`](prints/kaleidocycle_wreaths.pdf).

## Not done yet

- **Measure how far a folded picture lands from the render.** The kaleidocycle's has only been judged by eye, and no Sonobe picture print has been folded yet.
- **Fewer, bigger markers** (2 per face, more white around them) for rim faces at steep angles, and **several shots** from the same spot with the light moved, for glare and shadow.
- **Guard single-marker faces.** A face found from one marker whose pattern doesn't match should be dropped; the larger marker set makes false reads likelier (none seen on models so far).
- **Measure how well a fold repeats** (notebook section 6, with two tripod photos). The picture only lands where the calibration says if the second fold matches the first, and nothing here measures that yet.
- **Get a `.fold` crease pattern for the cube tessellation** (cubism), the model this is most meant for.
- **Steep, small crane faces are still missed.** On the crane, 29% of visible paper is missing on average, and the color code recovers about one face per view.
- **Print the color-coded sheet** and check how a real printer and phone treat the code.
- **Update the simulated Sonobe** to show the faces the real assembly shows.
