"""The eight parts of the noble eightfold path in Khmer, rendered as masks for the fortune teller's triangles.

Khmer stacks subscript consonants and vowels above and below the line, so it needs a text shaper. Matplotlib and
this Pillow have none, so PyMuPDF (which shapes with HarfBuzz) renders each word. The font is Moul, the ornate
Khmer display face (SIL Open Font License, from github.com/google/fonts/tree/main/ofl/moul); without FONT.ttf it
falls back to the macOS system font Khmer MN.
All eight share one line box (the union of their ink rows) so they come out at one size when placed.

usage: python words.py OUT_DIR [FONT.ttf]     (writes 1.png .. 8.png: white with the word in the alpha channel)
"""
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

PATH = [   # in order: wisdom (2), ethics (3), concentration (3)
    ("សម្មាទិដ្ឋិ", "right view"),
    ("សម្មាសង្កប្បៈ", "right intention"),
    ("សម្មាវាចា", "right speech"),
    ("សម្មាកម្មន្តៈ", "right action"),
    ("សម្មាអាជីវៈ", "right livelihood"),
    ("សម្មាវាយាមៈ", "right effort"),
    ("សម្មាសតិ", "right mindfulness"),
    ("សម្មាសមាធិ", "right concentration"),
]
FONT = Path("/System/Library/Fonts/Supplemental/Khmer MN.ttc")


def render(word, font, size=160):
    # Moul's marks above and below reach well outside its line box, and PyMuPDF clips to the line box, so the line
    # is made three sizes tall.
    doc = pymupdf.open(); page = doc.new_page(width=size * 10, height=size * 5)
    css = (f"@font-face {{font-family: K; src: url('{font.name}');}} "
           f"p {{font-family: K; font-size: {size}px; line-height: 3; margin: 0;}}")
    page.insert_htmlbox(pymupdf.Rect(size / 2, size / 2, size * 9.5, size * 4.5), f"<p>{word}</p>", css=css,
                        archive=pymupdf.Archive(str(font.parent)))
    pix = page.get_pixmap(dpi=144, alpha=True)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 4)[..., 3]


def main(out, font=FONT):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    masks = [render(w, Path(font)) for w, _ in PATH]
    rows = np.flatnonzero(np.any([m.any(1) for m in masks], axis=0))
    assert rows[0] > 0 and rows[-1] < masks[0].shape[0] - 1, "ink touches the render's edge: something is clipped"
    for i, m in enumerate(masks, 1):
        cols = np.flatnonzero(m.any(0))
        a = m[rows[0] - 4:rows[-1] + 5, cols[0] - 4:cols[-1] + 5]
        rgba = np.dstack([np.full(a.shape + (3,), 255, np.uint8), a])
        Image.fromarray(rgba).save(out / f"{i}.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
