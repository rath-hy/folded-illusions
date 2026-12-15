"""see-through: one translucent sheet that stacks on itself when folded, so its layers multiply light.

The fold geometry, the squeeze tube and the paper measurements run anywhere. The renderer and the
sheet solver need PyTorch and are skipped without it. All of this is simulation; the only real-world
numbers are the measured vellum values in vellum_model.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "see-through"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scripts"))

import calib_tools  # noqa: E402
import squeeze_box as sb  # noqa: E402
import vellum_model as vm  # noqa: E402
from origami.facets import OFold, OrigamiModel, area, reflection  # noqa: E402
from origami.fox import fox_face2  # noqa: E402
from origami.whale import whale, whale_unfolded  # noqa: E402

try:
    import torch
    HAVE_TORCH = hasattr(torch, "randn")           # an empty namespace package isn't PyTorch
except ImportError:
    HAVE_TORCH = False
needs_torch = pytest.mark.skipif(not HAVE_TORCH, reason="PyTorch isn't installed")


def layer_count(model, n=256):
    return model.layers(n, n)[1].sum(0)


# ---------------------------------------------------------------- fold geometry (numpy only)
def test_whale_is_seven_folds_and_uses_all_the_paper():
    m = whale()
    assert sum(len(stage) for stage in m.stages) == 7
    facets = m.facets()
    assert len(facets) == 12
    assert sum(area(f.poly) for f in facets) == pytest.approx(1.0, abs=1e-9)
    # every fold is a rigid flip or the identity: no stretching
    assert {round(abs(float(np.linalg.det(f.A[:2, :2]))), 9) for f in facets} == {1.0}


def test_whale_stacks_two_to_eight_layers():
    count = layer_count(whale())
    on_paper = count[count > 0]
    assert on_paper.min() == 2 and on_paper.max() == 8
    assert on_paper.mean() == pytest.approx(3.54, abs=0.03)


def test_folded_view_shows_the_whole_sheet_once():
    m = whale()
    n = 512
    side = float(np.linalg.norm(m.ex))                 # the view is a square of this side, in sheet widths
    stacked_area = layer_count(m, n).sum() * side ** 2 / n ** 2
    assert stacked_area == pytest.approx(1.0, abs=0.01)


def test_unfolded_view_is_a_one_layer_diamond():
    count = layer_count(whale_unfolded())
    assert set(np.unique(count)) == {0, 1}
    assert (count > 0).mean() == pytest.approx(0.5, abs=0.01)    # a square turned 45 degrees fills half its frame


def test_the_older_fox_model_has_five_folds():
    m = fox_face2()
    assert sum(len(stage) for stage in m.stages) == 5
    assert layer_count(m).max() == 6


def test_a_reflection_undoes_itself():
    R = reflection((0.3, 0.7), (1.0, 2.0))
    assert np.allclose(R @ R, np.eye(3))


@pytest.mark.parametrize("back", [False, True])
def test_a_fold_away_from_the_viewer_lands_underneath(back):
    m = OrigamiModel("half", [[OFold((0.5, 0.0), (1.0, 0.0), "half", back=back)]])
    moved = [f for f in m.facets() if "half" in f.tags]
    stayed = [f for f in m.facets() if "half" not in f.tags]
    assert len(moved) == len(stayed) == 1
    assert (moved[0].z < stayed[0].z) == back


# ---------------------------------------------------------------- squeeze tube (numpy only)
@pytest.fixture(scope="module")
def box():
    pics = {"A": sb.sailboat(), "B": sb.whale_tail()}
    return pics, sb.make_walls(pics["A"], pics["B"], np.random.default_rng(sb.SEED))


def test_both_pictures_are_mirror_symmetric(box):
    pics, _ = box
    for pic in pics.values():
        assert pic.shape == (sb.BH, 2 * sb.BW)
        assert np.array_equal(pic, pic[:, ::-1])
        assert 0.15 < pic.mean() < 0.6                          # a real picture, not blank


@pytest.mark.parametrize("which", ["A", "B"])
def test_each_squeeze_shows_exactly_its_picture(box, which):
    pics, walls = box
    front, back = sb.squeezed(walls, which)
    bright = sb.up(pics[which])
    through = front & back                                      # light passes only where both layers are clear
    assert through[bright].mean() == pytest.approx(0.5)
    assert through[~bright].mean() == 0.0


@pytest.mark.parametrize("which", ["A", "B"])
def test_one_layer_alone_gives_nothing_away(box, which):
    pics, walls = box
    front, back = sb.squeezed(walls, which)
    bright = sb.up(pics[which])
    for layer in (front, back):
        assert layer[bright].mean() == pytest.approx(0.5)
        assert layer[~bright].mean() == pytest.approx(0.5)


def test_every_wall_is_used_in_both_pictures(box):
    _, walls = box
    assert len(walls) == 4 and all(w.shape == walls[0].shape for w in walls)
    for which in "AB":
        front, back = sb.squeezed(walls, which)
        assert front.shape == back.shape == (walls[0].shape[0], 2 * walls[0].shape[1])


def test_a_slipped_fold_costs_contrast_but_the_picture_survives(box):
    pics, walls = box
    front, back = sb.squeezed(walls, "B")
    bright = np.repeat(np.repeat(sb.up(pics["B"]), 8, 0), 8, 1)
    ratios = []
    for slip in (0.0, 1.0):
        lum = sb.simulate(front, back, slip_mm=slip)
        ratios.append(lum[bright].mean() / lum[~bright].mean())
    assert ratios[0] > ratios[1] > 1.5


# ---------------------------------------------------------------- measured paper (numpy only)
def test_vellum_model_returns_what_we_measured():
    assert vm.blank(1) == pytest.approx(0.52)
    assert vm.blank(2) == pytest.approx(0.235)
    assert vm.blank(4) == pytest.approx(0.118)
    assert np.all(np.diff(vm.blank(np.arange(0, 9))) < 0)       # more layers, less light
    assert np.all(np.diff(vm.ink(np.linspace(0, 1, 30))) >= 0)  # lighter file value, more light
    # the darkest print still passes about an eighth of what blank paper passes
    assert vm.ink(0.0) == pytest.approx(0.125, abs=0.005)


def test_a_dark_four_layer_stack_passes_almost_nothing():
    dark = [np.full((2, 2), 0.2)] * 4
    assert vm.stack(dark).max() < 0.001


def test_grey_squares_turn_photo_pixels_into_light_levels():
    # a fake photo of the calibration wedge, through a camera with an unknown tone curve
    tone = lambda pct: 255 * (pct / 100) ** 0.45
    photo = np.zeros((60, 440, 3))
    centres = [(20 + 40 * i, 30) for i in range(len(calib_tools.STEPS))]
    for (x, y), pct in zip(centres, calib_tools.STEPS):
        photo[y - 18:y + 18, x - 18:x + 18] = tone(pct)
    curve = calib_tools.Curve(photo, centres)
    assert curve([[tone(18.0)] * 3])[0] == pytest.approx(18.0, rel=0.05)
    assert curve([[tone(2.0)] * 3])[0] == pytest.approx(2.0, rel=0.1)


# ---------------------------------------------------------------- renderer and solver (PyTorch)
@needs_torch
def test_layers_multiply_the_light():
    from origami.folds import FoldRenderer

    m = whale()
    r = FoldRenderer([m], out_size=96).eval()
    t = 0.8
    view = r.render_one(torch.full((1, 3, 64, 64), t), 0)[0, 0].numpy()
    count = layer_count(m, 96)
    assert np.allclose(view[count > 0], t ** count[count > 0], atol=1e-5)
    assert np.allclose(view[count == 0], 1.0)                   # no paper: bare light


@needs_torch
def test_paper_that_blocks_light_darkens_every_layer():
    from origami.folds import FoldRenderer

    m = whale()
    clear = FoldRenderer([m], out_size=64, paper_t=1.0).eval().render_one(torch.ones(1, 3, 32, 32), 0)
    vellum = FoldRenderer([m], out_size=64, paper_t=0.7).eval().render_one(torch.ones(1, 3, 32, 32), 0)
    count = torch.from_numpy(layer_count(m, 64))
    assert torch.allclose(clear, torch.ones_like(clear))
    assert torch.allclose(vellum[0, 0][count > 0], 0.7 ** count[count > 0].float(), atol=1e-5)


@needs_torch
def test_front_layer_covers_the_same_paper_as_the_stack():
    from origami.toplayer import top_grid

    m = whale()
    _, mask = top_grid(m, 128)
    assert np.array_equal(mask[0, 0].numpy() > 0, layer_count(m, 128) > 0)


@needs_torch
def test_solver_finds_a_sheet_for_two_views_at_once():
    from origami.folds import FoldRenderer
    from origami.sheet import Sheet, project

    torch.manual_seed(0)
    states = [whale_unfolded(), whale()]
    r = FoldRenderer(states, out_size=48).eval()
    r.background = 0.0
    paper = [getattr(r, f"paper_{k}") for k in range(2)]
    targets = [0.6 * paper[0].expand(1, 3, 48, 48), 0.3 * paper[1].expand(1, 3, 48, 48)]
    sheet = Sheet(96)
    gains = [1.0, 1.0]

    def error():
        with torch.no_grad():
            return sum(float(((r.render_one(sheet(), k) - targets[k]) ** 2).mean()) for k in range(2))

    before = error()
    project(sheet, r, targets, gains, iters=150)
    assert error() < 0.25 * before


@needs_torch
def test_the_printed_design_still_renders_to_its_saved_views():
    """runs/sailwhale_calm is the sheet we printed. Its saved views must be what the code renders."""
    from origami.folds import FoldRenderer, get_states
    from origami.sheet import load_sheet

    run = HERE / "runs" / "sailwhale_calm"
    cfg = json.loads((run / "config.json").read_text())
    states = get_states(cfg["folds"])
    assert [s.name for s in states] == ["whale_unfolded", "whale"]
    r = FoldRenderer(states, out_size=512, supersample=2).eval()    # the size the views were saved at
    sheet = load_sheet(run)
    for k, s in enumerate(states):
        with torch.no_grad():
            view = (r.render_one(sheet, k) * cfg["gains"][k]).clamp(0, 1)[0].permute(1, 2, 0).numpy()
        saved = np.asarray(Image.open(run / f"view_{s.name}.png").convert("RGB"), float) / 255
        assert np.abs(view - saved).mean() < 0.01, s.name
