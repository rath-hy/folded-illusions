# Fortune teller

**Started:** 2026-11-29

## What sparked it

The proposal lists a fortune teller drawn entirely from one image's pixels. Flat-Folder has no fortune teller among its examples, and in any case it only solves flat-folded states, while the views a player sees are the open, 3D ones. So the first step is to measure the fold map by folding a labeled sheet, as with the cube.

## The label sheet

[`fold_map/label_sheet.py`](fold_map/label_sheet.py) makes [`fold_map/label_sheet_a4.pdf`](fold_map/label_sheet_a4.pdf): a 190 mm square on A4 with an 8 × 8 grid, cells A1 to H8.
- Each cell is split by its diagonals into four tinted triangles (top red, right yellow, bottom blue, left green), each labeled upright, so a folded face shows where its paper came from and how it turned.
- Every crease of the fortune teller lies on a grid line or a cell diagonal: the midlines, the quarter lines, the two diagonals and the diamond from edge midpoint to edge midpoint. They're drawn in purple to fold along.
- Page 2 is the mirrored back, with gray tints and labels starting with '. The fortune teller shows both sides of the paper, so print double-sided (flip on long edge).

## Status

- **Nov 29:** label sheet made. Next: fold it, photograph it closed and open both ways, and read off which cells show in each view.
- **Nov 29, regions:** Rath folded the sheet and drew the picture regions on it, with an arrow for "up" in each. All sixteen are on the front and together they tile the sheet. [`fold_map/regions.py`](fold_map/regions.py) records them, and draws [`fold_map/candle_test_a4.pdf`](fold_map/candle_test_a4.pdf): the label sheet with a candle in each region, pointing its way up, and the regions outlined in teal.
  - **Outside squares**, the four 2 × 2 corners: up points toward the center.
  - **Inside squares**, the diamond from edge midpoint to edge midpoint, split by the diagonals into four: up points away from the center.
  - **Triangles**, the eight right triangles left between them, two cells each: up runs along the edge of the sheet, toward the nearer midline.
- **Nov 30, the sheet:** [`fold_map/preview.py`](fold_map/preview.py) puts the pictures on the regions. The four sights go in the outside squares and the four noble truths in the inside squares. Each picture is placed counterclockwise from the top-left, so turning the sheet clockwise brings them to the top in order.
  - **Fitting:** every square's drawn "up" runs along a diagonal, so a picture standing that way loses its corners. Each picture is instead turned 45° clockwise from its arrow, the same in every square, and fills its square whole.
  - **Triangles:** they carry the eightfold path in Khmer, in the same counterclockwise order: សម្មាទិដ្ឋិ, សម្មាសង្កប្បៈ (wisdom); សម្មាវាចា, សម្មាកម្មន្តៈ, សម្មាអាជីវៈ (ethics); សម្មាវាយាមៈ, សម្មាសតិ, សម្មាសមាធិ (concentration).
  - **Look:** the words are white, in Moul, on one color per training: vermilion, green and teal, all sampled from the paintings.
  - **Rendering:** [`fold_map/words.py`](fold_map/words.py) renders the words with PyMuPDF, because Khmer's stacked subscripts need a text shaper and matplotlib has none. Moul's marks reach far outside its line box and got clipped (the tops of ិ), so each word is rendered on a line three sizes tall.
  - **Font:** Moul is SIL OFL, from github.com/google/fonts/tree/main/ofl/moul. It isn't in the repo; only the rendered words are.
  - **To print:** [`fold_map/fortune_teller_print_a4.pdf`](fold_map/fortune_teller_print_a4.pdf), one side only, at 100%. It has no outlines over the art, just the cut line with crease ticks outside it.
- **Nov 30, lining up the label sheet:** printed double-sided, the back was a few mm off the front. The layout is mirror-symmetric, so the cause is the printer's duplex registration. [`fold_map/duplex_alignment_test_a4.pdf`](fold_map/duplex_alignment_test_a4.pdf) measures it: print it double-sided, hold it to a light, and read where the front's crosses fall on the back's rulers. Then `python label_sheet.py OUT.pdf DX DY` moves the back by that much.
