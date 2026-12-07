# Exhibition prints

**Started:** 2026-12-07

**What sparked it.** We have three finished pieces (the crane, the cubist Obama, the fortune teller) and access to a print shop that prints on 13 x 19 in paper, so we're printing each as large as that allows.

## How it works

- **Size:** every piece folds from a square, so the 13 in side sets the limit. The square is 12 in (304.8 mm), which leaves 12.7 mm on each long side, clear of a digital press's unprintable margin (usually 3-6 mm).
- **Page:** [`print_13x19.py`](print_13x19.py) lays out one square per page. Each page has a cut line, short ticks outside it where creases meet the edge, and a 100 mm ruler to check the shop printed at 100%.
- **The three sheets:** [`make_prints.py`](make_prints.py) makes them from each piece's own code. The square is 5400 pixels (450 dpi).
  - **Obama:** the oil faces through `cubism/fold_map/obama_print.py`, with the fold map read from the label sheet.
  - **Fortune teller:** `fortune-teller/fold_map/preview.py --print`, drawn alone at full size. That code is on the `fortune-teller/fold-map` branch, so pass its folder as the last argument until the branches are merged.
  - **Crane:** the final 1024-pixel sheet from `koi_crane_a4_1024.pdf`, upscaled 4x to 4096 pixels (about 340 dpi at 12 in).
- **The crane's upscale:** I used Real-ESRGAN (`realesrgan-x4plus`, the official macOS ncnn build v0.2.5.0). It sharpens edges without inventing content, but it smooths some of the finest brush texture.

The PDFs are 19-41 MB, too big for this repo, so they live outside it, in `~/Desktop/folded_illusions_prints/`. The 4096-pixel crane is `~/Desktop/selected_works/crane/koi_flat_4096.png`.

## Results

Not printed yet.
