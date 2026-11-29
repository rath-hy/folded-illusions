# The four sights

**Started:** 2026-11-26

## What sparked it

The [same-pixels](../same-pixels/) method paints a new picture from a prompt using exactly the pixels of another image. Pointed at a painting of Manjushri, the bodhisattva of wisdom, it can paint the four sights that set Siddhartha on his path, **an old man, a sick man, a dead man and an ascetic**, each out of the same pixels. Four paintings, one set of pixels, rearranged: impermanence in arithmetic.

## How it works

[`four_sights.ipynb`](four_sights.ipynb) (Colab, GPU) is the same-pixels notebook adapted:

- **Square**, 1440 × 1440 by default.
- **The source is [`manjushri.jpeg`](manjushri.jpeg)**, fetched from this repo.
- **One prompt per sight plus a shared thangka style.** A shared negative prompt steers away from photographs and deity iconography, and each sight has its own negative for its particular failure. The palette is forced to Manjushri's anyway, which does much of the work of matching the style.
- Every result is snapped to the source's exact pixels and checked: every exact RGB color appears exactly as many times as in the source.

## The source

Manjushri seated on a lotus, Rubin Museum of Himalayan Art, object F1997.40.6 (https://rubinmuseum.org/collection/f1997-40-6/). [`manjushri.jpeg`](manjushri.jpeg) is a square crop of the museum's web image, the box (130, 467)–(1708, 2045): from the halo and the flaming sword down to the lotus and leaves, leaving out the brocade border and most of the water. The Rubin's terms for reusing its images haven't been checked yet.

## Status

- **Nov 26:** notebook written; the loading, the projection and the exact snap were tested locally without a GPU (the snap gives an identical histogram).
- **Nov 26, first run:** it worked, but the sights weren't harrowing enough. The style prompt (lotuses, haloes, ornament) pulled every figure toward a serene deity: the old man looked untroubled, the sick man sat calmly, and the dead man was a standing angel in white. The ascetic stood holding a bowl.
- **Nov 26, new prompts**, after a set of Thai temple murals of the four sights: the old man bent over a cane, the sick man curled up in pain on a mat, the dead man a skeleton on the bare ground, the ascetic sitting cross-legged in meditation under a tree. The style prompt no longer mentions lotuses, haloes or ornament; the shared negative rules out halo, throne, crown, deity and angel; each sight's own negative names its failure (upright and serene for the old man, calm and sitting up for the sick man, any living person or clothing for the dead man, standing or walking for the ascetic). Three seeds each. Not yet run.
- **Nov 27, second run:** the old man (seed 1), the dead man (seed 2) and the ascetic (seed 2) worked. The sick man didn't in any seed: "lying on a mat" gave a young, smooth, calm figure reclining as if asleep, and words for pain and sweat don't show in this flat style. The new sick man prompt names things a painter can show, after the Thai mural: a feverish man tossing on a bed, wrapped in a blanket and shivering, two relatives kneeling beside him wiping his brow. His negative rules out beautiful, elegant, young, sleeping peacefully and reclining nude. `PICK` holds the three picks.
- **Nov 27, bigger:** the default size is now 1440 × 1440, about the most SD3.5 Medium handles. At 512 the model was well below its home size of 1024, weak on faces, hands and small details, and the Manjushri crop (1578 across) lost most of its silk and pigment texture when shrunk. On GPUs under 30 GB the image encoder works in tiles. Seeds give different pictures at each size, so the 512 picks (old man 1, dead man 2, ascetic 2) don't carry over and `PICK` is reset.
- **Nov 27, third run (1440):** the old man, the dead man and the ascetic all worked in every seed. The sick man still didn't: the relatives took over the picture, and the sick man ended up standing or sitting up. The new prompt goes back to one person, after Rath's idea: a gaunt man lying alone on a straw mat, his face covered in swollen red boils and sores, coughing up blood. His negative now rules out sitting up, standing and other people. A new setting, `ONLY`, paints only the sights named (now just the sick man, four seeds); the others are read back from the earlier run's `four_sights.zip` if it's uploaded, so the pick cell can still put all four together.
- **Nov 29, picks:** old man seed 1, sick man seed 3 (the new prompt), dead man seed 2, ascetic seed 2, all at 1440, in `picked_four_sights/` (kept locally). They'll go on the four outside squares of the [fortune teller](../fortune-teller/).

## The four noble truths

**Started:** 2026-11-29

For the fortune teller's four inside squares, revealed when it opens, after the four sights on the outside: the Buddha's first teaching, painted from the same Manjushri pixels by [`four_truths.ipynb`](four_truths.ipynb). Each truth is one concrete picture, since this method paints things well and ideas badly:

1. **Suffering**: a hut on fire.
2. **Its cause**: a rooster, the Tibetan symbol of greed.
3. **Its end**: a candle just blown out, with a thread of smoke (*nirvana* means blowing out).
4. **The path**: the eight-spoked Dharma wheel.

1024 × 1024, two seeds each. Same settings as the four sights otherwise, with `ONLY` for reworking one truth and the style prompt without "green leaves".
- **Nov 29, first runs:** the hut and the rooster worked. The candle and the wheel didn't, with Claude's prompts or with Rath's rewrites: the model can't count spokes (it drew many, or concentric rings), and it won't draw a candle without a flame, so the smoke became the whole picture. Words alone can't fix either, so those two now start from a sketch: a plain eight-spoked wheel and an unlit candle with smoke curling from the wick. The sketch is moved onto Manjushri's colors, noised to σ = 0.85 (`SKETCH`) and the sampling picks up from there, so the layout comes from the sketch and the painting from the model. The exact snap is unchanged. New prompts: "a tall white wax candle on a brass holder, its black wick smoking" with no "flame" or "fire" in its negative, and "the golden Dharma wheel, dharmachakra, eight spokes" with "mandala" in its negative.
- **Nov 29, start images:** the drawn sketches were too crude, so the wheel now starts from a real one: "Dharma Wheel.svg" by Shazz on Wikimedia Commons (https://commons.wikimedia.org/wiki/File:Dharma_Wheel.svg, GNU Free Documentation License 1.2 or later), line art filled in gold on cream silk by [`sketches/make_path.py`](sketches/make_path.py). [`sketches/path.png`](sketches/path.png) is that modified version, under the same license. The notebook reads start images from `sketches/` and falls back to the drawn wheel if one is missing. The traditional wheel has its spokes poking out past the rim as knobbed handles, which the drawn sketch had wrongly left off.
- **Nov 29, a new third truth:** the blown-out candle is out. Rath's call: the end of suffering is now **a fire extinguisher**, putting out the fire of the first truth's burning hut. No start image; the model should manage one from words.
