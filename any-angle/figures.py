"""The whole pipeline, stage by stage, on simulated photos where the truth is known: one figure per
model (gallery/full_<model>.png), with every stage's error map and the final picture.

    python figures.py gallery                     # every model
    python figures.py gallery cube sonobe         # some: cube zigzag crane both_sides fortune sonobe
"""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CWD = os.getcwd()
os.chdir(HERE)                                   # model paths below are relative to this folder
import layout as L  # noqa: E402
import picture as pic  # noqa: E402
import recover as rc  # noqa: E402
import simulate as sim  # noqa: E402

CRANE = ("../fold-map/004_traditional_Crane_cp.fold", "../fold-map/004_traditional_Crane_state.fold")


def crop_box(mask, pad=30):
    ys, xs = np.nonzero(mask)
    return slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad)


def map_error(truth, warps, shown):
    err = np.full(truth["face"].shape, np.nan)
    for f, w in warps.items():
        m = shown & (truth["face"] == f)
        if m.any():
            r, c = np.nonzero(m)
            err[r, c] = np.linalg.norm(rc.apply_warp(w, truth["sheet_mm"][r, c]) - np.c_[c, r], axis=1)
    return err


def stats(err, shown):
    e = err[np.isfinite(err) & shown]
    return f"{(e <= 1).sum() / shown.sum():.0%} ≤1 px, {(e <= 2).sum() / shown.sum():.0%} ≤2 px, {1 - len(e) / shown.sum():.0%} unmapped"


def run(out, name, model, faces, cam, seed, color=False, px_mm=20, **layout_kw):
    lay = L.face_layout(faces, color_code=0.35 if color else 0.0, **layout_kw)
    gray_print = L.sheet_print(lay, px_mm)
    photo_print = L.sheet_print(lay, px_mm, color=True) if color else gray_print
    photo, truth = sim.photograph(model, lay, photo_print, cam, np.random.default_rng(seed))
    paper = truth["face"] >= 0
    # Score over all paper the camera sees; on a one-sided sheet the blank back counts as unmappable.
    shown = paper
    box = crop_box(paper)
    g = rc.gray(photo)

    markers = rc.detect(photo, lay)
    fits = rc.fit_homographies(markers, lay)
    stages = [("4. homography per face from markers", {f: dict(H=v["H"], grid=None) for f, v in fits.items()})]
    first = {}
    for f, v in fits.items():
        seeds = np.array([lay.markers[i].mean(0) for i in v["ids"]])
        first[f] = dict(H=rc.align_face(g, gray_print, lay, f, v["H"], seeds=seeds)[0], grid=None)
    stages.append(("5a. + ECC (whole pattern), first pass", first))
    res = rc.recover(photo, lay, gray_print)
    stages.append(("5b. ECC again, on each face's own pixels", {f: dict(H=v["H_ecc"], grid=None) for f, v in res["faces"].items()}))
    stages.append(("6. + bending (patches, spline)", {f: v["warp"] for f, v in res["faces"].items()}))
    seeded = []
    if color:
        seeded = rc.seed_from_color(photo, res, lay, gray_print)
        stages.append((f"6b. + color seeding ({len(seeded)} faces added)", {f: v["warp"] for f, v in res["faces"].items()}))
    final = map_error(truth, {f: v["warp"] for f, v in res["faces"].items()}, shown)
    labelled = (res["label"] >= 0) & np.isfinite(final)
    final = np.where(labelled, final, np.nan)

    picture = pic.test_picture()
    sheet, printed, visible, frame = pic.project_picture(picture, res, lay, dpi=150)
    view, vt = sim.photograph(model, lay, L.Print(sheet, lay.height_mm), cam, np.random.default_rng(seed + 1))
    want, covered = pic.placed_picture(picture, frame, photo.shape)
    diff = np.full(photo.shape[:2], np.nan)
    m = (vt["face"] >= 0) & covered
    for f in np.unique(vt["face"][m]):
        k = m & (vt["face"] == f)
        lvl = np.median(view[k].mean(-1)) / max(np.median(want[k].mean(-1)), 1e-3)
        diff[k] = np.abs(view[k] / lvl - want[k]).mean(-1)

    panels = []
    sheet_img = (L.render_color(lay, 4) if color else L.render(lay, 4))[: int(round(min(lay.height_mm, 8 * lay.sheet_mm) * 4))]
    panels.append((f"1. calibration sheet{' (color-coded)' if color else ''}{' (rows: front | back)'}\n"
                   f"{len(lay.markers)} markers on {lay.sheets} sheet(s), both sides", lambda a: a.imshow(sheet_img, cmap=None if color else "gray")))
    n1, n2 = (truth["side"] == 1).sum(), (truth["side"] == 2).sum()
    panels.append((f"2. photo of the folded sheet (simulated)\n{n1 / (n1 + n2):.0%} of the paper shows the front, {n2 / (n1 + n2):.0%} the back",
                   lambda a: a.imshow(photo[box])))

    def markers_panel(a):
        a.imshow(photo[box])
        for c in markers.values():
            a.add_patch(plt.Polygon(c - [box[1].start, box[0].start], fill=False, ec="#ff3030", lw=1.0))
    panels.append((f"3. markers read: {len(markers)}", markers_panel))
    for title, w in stages:
        err = map_error(truth, w, shown)

        def err_panel(a, err=err):
            im = a.imshow(err[box], cmap="magma", vmin=0, vmax=3)
            a.imshow(np.where(shown & ~np.isfinite(err), 1.0, np.nan)[box], cmap="cool", vmin=0, vmax=1)
            a.figure.colorbar(im, ax=a, fraction=0.035)
        panels.append((f"{title}\nerror in px (magenta: unmapped)\n{stats(err, shown)}", err_panel))
    lab = np.where(res["label"] >= 0, res["label"] % 10, np.nan)

    def label_panel(a):
        a.imshow(photo[box]); a.imshow(lab[box], cmap="tab10", vmin=0, vmax=9, alpha=0.55)
    within1 = np.nansum(final <= 1) / shown.sum()
    panels.append((f"7. which face each pixel shows: {len(res['faces'])} faces\nfinal: {within1:.0%} of all paper within 1 px, "
                   f"{1 - labelled[shown].mean():.0%} unmapped", label_panel))
    panels.append(("8. the target: the picture over the paper", lambda a: a.imshow(np.where(covered[..., None], want, 1.0)[box])))
    sb = crop_box(printed, 10)
    panels.append(("9. the sheet to print (each row: a sheet's front | back)\n(visible areas + 3 mm bleed)", lambda a: a.imshow(sheet[sb])))
    panels.append(("10. RESULT: print folded, photographed\nfrom the same spot (simulated)", lambda a: a.imshow(view[box])))
    panels.append(("11. result over the faded target", lambda a: a.imshow(np.where((vt["face"] >= 0)[..., None], view, 0.35 * want)[box])))

    def diff_panel(a):
        im = a.imshow(diff[box], cmap="inferno", vmin=0, vmax=0.3)
        a.figure.colorbar(im, ax=a, fraction=0.035)
    panels.append((f"12. |result − target| (lighting removed)\nmean {np.nanmean(diff):.3f}, {np.nanmean(diff > 0.15):.1%} over 0.15", diff_panel))

    rows = int(np.ceil(len(panels) / 3))
    fig, ax = plt.subplots(rows, 3, figsize=(18, 5.6 * rows))
    for a, (title, draw) in zip(ax.ravel(), panels):
        draw(a)
        a.set_title(title, fontsize=11)
    for a in ax.ravel():
        a.axis("off")
    tag = f"{name}{'_color' if color else ''}"
    fig.suptitle(tag.replace("_", ", "), fontsize=16, y=0.995)
    fig.tight_layout()
    fig.savefig(f"{out}/full_{tag}.png", dpi=65)
    plt.close(fig)
    print(f"{tag:22s} faces {len(res['faces']):2d} (seeded {len(seeded)}) | front {n1 / (n1 + n2):.0%} / back {n2 / (n1 + n2):.0%} of paper | "
          f"within 1 px {within1:.1%}, unmapped {1 - labelled[shown].mean():.1%} | picture error {np.nanmean(diff):.3f}")


if __name__ == "__main__":
    out = os.path.join(CWD, sys.argv[1])
    which = sys.argv[2:] or ["cube", "zigzag", "crane", "both_sides", "fortune", "sonobe"]
    for color in (False, True):
        if "cube" in which:
            cube = sim.cube_corner().bowed(0.8, np.random.default_rng(2))
            d = np.array([1.0, 1.25, 0.85])
            run(out, "cube", cube, L.grid_faces(4), sim.look_at(cube.center + 160 * d / np.linalg.norm(d), cube.center, roll_deg=8), 3, color)
        if "zigzag" in which:
            zig = sim.zigzag(10, 120).bowed(0.5, np.random.default_rng(5))
            d = np.array([0.15, 1, 0.9])
            run(out, "zigzag", zig, sim.zigzag_faces(10), sim.look_at(zig.center + 420 * d / np.linalg.norm(d), zig.center, size=(1000, 750)), 0, color)
        if "crane" in which:
            crane = sim.from_flat_folder(*CRANE)
            d = np.array([0.35, -0.25, 1.0])
            run(out, "crane", crane, L.fold_faces(CRANE[0]), sim.look_at(crane.center + 230 * d / np.linalg.norm(d), crane.center, roll_deg=5), 4, color)
    if "fortune" in which:
        cp = "models/fortune_teller_cp.fold"
        ft = sim.fortune_teller(cp)
        for view, d in (("above", [0.55, -0.35, 0.76]), ("side", [0.9, 0.3, 0.32])):
            d = np.array(d) / np.linalg.norm(d)
            for color in (False, True):
                run(out, f"fortune_teller_{view}", ft, L.fold_faces(cp), sim.look_at(ft.center + 150 * d, ft.center, roll_deg=4), 6, color)
    if "sonobe" in which:
        cp = "models/sonobe_unit.fold"
        ico, sheets = sim.sonobe_icosahedron(cp)
        d = np.array([0.6, -0.5, 0.62]); d /= np.linalg.norm(d)
        for color in (False, True):
            run(out, "sonobe", ico, sheets, sim.look_at(ico.center + 190 * d, ico.center, roll_deg=5), 12, color,
                px_mm=10, sheet_mm=75.0)
    if "both_sides" in which:
        zig = sim.zigzag(4, 90).bowed(0.5, np.random.default_rng(1))
        a, e = np.radians(270), np.radians(60)
        d = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
        cam = sim.look_at(zig.center + 330 * d, zig.center)
        run(out, "staircase", zig, sim.zigzag_faces(4), cam, 0)
