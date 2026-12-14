# Project website

The public page for Folded Illusions: three pieces, each with tabs for its description, inspiration and implementation. It's one plain HTML file with no build step, served by GitHub Pages from this `docs/` folder on `main`.

- **Live page:** https://rath-hy.github.io/folded-illusions/
- **Files:** `index.html` (all text, styles and the small tab script) and `img/`

## Editing it

1. Branch from `main`, e.g. `site/crane-wording`, and edit `docs/index.html`.
2. Preview locally: `python3 -m http.server -d docs 8000`, then open http://localhost:8000.
3. Open a pull request. Once it's merged, the live page updates within a minute or two.

You can also edit `index.html` straight on GitHub (pencil icon) and choose "Create a new branch" when you save.

## Where things are

Each piece is a `<section class="piece">` with an id: `crane`, `obama` and `fortune`. Inside it, each tab has a button and a panel with matching ids:

```html
<button role="tab" id="obama-inspiration-tab" aria-controls="obama-inspiration" ...>Inspiration</button>
<div role="tabpanel" id="obama-inspiration" aria-labelledby="obama-inspiration-tab" hidden>
```

To add a tab, copy one button and one panel and rename both ids. Only the first tab of a piece should leave out `hidden` and have `aria-selected="true"`. The tab script needs no changes, and a link like `#obama-inspiration` opens that tab directly.

To add a piece, copy a whole `<section class="piece">` and give it a new id.

## Images

- Put them in `docs/img/` and resize them first: about 1000 px wide is plenty, and keep the whole folder small so the page loads fast.
- Strip GPS from phone photos (`exiftool -gps:all= -overwrite_original photo.jpg`). The repo tests check this.
- Give every image `alt` text and a `width` and `height`, like the existing ones.
- Credit anything we didn't make in its caption, with the source and license.

## Writing

Write in plain language for a curious visitor who hasn't taken CS180. Say how each result was made (real fold, software or simulation), the same as in the rest of the repo. For novelty, say "we couldn't find anyone who has done this before", not "no one has done this".
