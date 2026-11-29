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
