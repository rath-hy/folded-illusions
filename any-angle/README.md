# A picture on folded paper, from any angle

**Started:** 2026-11-19

## What sparked it

The cube anamorphosis (`fold-map/cube_anamorphosis.ipynb`) works from one photo of a folded ChArUco board: find where each face is, then print the picture so it lines up from where the photo was taken. We want anyone to be able to do that with any fold, from whatever angle they like. The plain board gets in the way:
- markers are cut in half by creases;
- a face too small for a whole marker has none;
- its 3.4 mm markers stop reading once the paper is small in the photo or seen at a slant.

The idea: give every face of the crease pattern its own small grid of markers, sized to that face, so no marker crosses a crease, and a marker's number says which face it's on.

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
  - **`project_picture`:** colors every visible sheet point with the picture's color where it lands, plus 3 mm of bleed.
  - **`white_levels`:** measures each face's lighting, to even it out.
  - **`predicted_view`:** shows what you should see from the camera.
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

## Not done yet

- **Print a per-face sheet and fold it.** The calibration sheet for the seamless cube is `out/calibration_a4.pdf` after running the notebook; print at 100%.
- **Measure how well a fold repeats** (notebook section 6, with two tripod photos). The picture only lands where the calibration says if the second fold matches the first, and nothing here measures that yet.
- **Get a `.fold` crease pattern for the cube tessellation** (cubism), the model this is most meant for.
- **Steep, small crane faces are still missed.** On the crane, 29% of visible paper is missing on average, and the color code recovers about one face per view.
- **Print the color-coded sheet** and check how a real printer and phone treat the code.
