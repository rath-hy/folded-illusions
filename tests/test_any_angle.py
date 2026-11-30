"""any-angle: per-face calibration sheets, recovery from any viewpoint, and putting a picture on the fold.

Mostly simulation (simulate.py renders folded models with the true map behind every pixel), plus the
real cube photo from fold-map, read with the plain ChArUco board described as a layout."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "any-angle"))

import layout as L  # noqa: E402
import picture as pic  # noqa: E402
import recover as rc  # noqa: E402
import simulate as sim  # noqa: E402

BIRD = ROOT / "fold-map" / "stages" / "bird_cp.fold"
SIZE = (1000, 750)
# Views of the cube's corner from a little off its diagonal, about 15 cm away: all three faces in sight.
CUBE_VIEWS = [(1.0, 1.25, 0.85), (1.3, 0.8, 1.1)]


def cube_camera(direction, distance_mm=150):
    model = sim.cube_corner()
    d = np.asarray(direction, float)
    return sim.look_at(model.center + distance_mm * d / np.linalg.norm(d), model.center, size=SIZE, roll_deg=8)


@pytest.fixture(scope="module")
def cube():
    lay = L.face_layout(L.grid_faces(4))
    return lay, L.Print(L.render(lay, 20), lay.sheet_mm)


def test_cells_stay_inside_their_faces_and_markers_stay_readable(tmp_path):
    rules = L.TilingRules()
    for faces in (L.grid_faces(4), L.fold_faces(BIRD)):
        lay = L.face_layout(faces, rules)
        assert len(lay.markers) == len({c["id"] for c in lay.cells if c["kind"] == "marker"})
        assert max(lay.markers) < len(lay.aruco.bytesList)
        for c in lay.cells:
            inner = L.inset(lay.faces[c["face"]], rules.margin_mm - 1e-6)
            assert L.inside(c["quad"], inner, eps=1e-6).all()
            if c["kind"] == "marker":
                assert L.smallest_bit_mm(c["quad"], rules.bits) >= rules.min_bit_mm - 1e-6
                assert L.min_angle(c["quad"]) >= rules.min_angle - 1e-6
        lay.to_json(tmp_path / "layout.json")
        again = L.Layout.from_json(tmp_path / "layout.json")
        assert again.markers.keys() == lay.markers.keys()
        assert all(np.allclose(again.markers[i], lay.markers[i]) for i in lay.markers)


def test_a_flat_render_reads_every_marker_where_the_layout_says():
    lay = L.face_layout(L.fold_faces(BIRD))
    px = 10
    img = L.render(lay, px)
    found = rc.detect(img, lay)
    assert found.keys() == lay.markers.keys()
    err = max(np.abs((c + 0.5) / px - lay.markers[i]).max() for i, c in found.items())
    assert err < 0.15                   # mm: 1.5 px. Detected corners are this rough, so they only start the fit


def test_the_charuco_layout_is_fold_maps_board():
    sys.path.insert(1, str(ROOT / "fold-map"))
    import photo_map as pm
    board = pm.make_board()
    lay = L.charuco_layout()
    assert lay.markers.keys() == board.corners.keys()
    assert all(np.allclose(lay.markers[i], board.corners[i]) for i in board.corners)


def test_bowed_cube_views_are_recovered_to_about_a_pixel(cube):
    lay, pr = cube
    rng = np.random.default_rng(5)
    for direction in CUBE_VIEWS:
        model = sim.cube_corner().bowed(0.8, rng)
        cam = cube_camera(direction)
        photo, truth = sim.photograph(model, pr, cam, rng)
        e = sim.evaluate(rc.recover(photo, lay, pr), truth)
        assert e["within_2px"] > 0.9 and e["false_paper"] < 0.01, e


def test_the_picture_appears_from_the_camera(cube):
    lay, pr = cube
    rng = np.random.default_rng(11)
    model = sim.cube_corner().bowed(0.8, rng)
    cam = cube_camera(CUBE_VIEWS[0])
    photo, _ = sim.photograph(model, pr, cam, rng)
    res = rc.recover(photo, lay, pr)
    picture = pic.test_picture((300, 400))
    sheet, printed, visible, frame = pic.project_picture(picture, res, lay, dpi=150)
    assert printed.any() and (visible >= 0).sum() < printed.sum()          # bleed added around
    view, vt = sim.photograph(model, L.Print(sheet, lay.sheet_mm), cam, np.random.default_rng(1), noise=0.0)
    want, covered = pic.placed_picture(picture, frame, photo.shape)
    errors = []
    for f in np.unique(vt["face"][vt["face"] >= 0]):
        m = np.isfinite(vt["sheet_mm"][..., 0]) & covered & (vt["face"] == f)
        k = np.median(view[m].mean(-1)) / np.median(want[m].mean(-1))       # the face's lighting
        errors.append(np.abs(view[m] / k - want[m]).mean(-1))
    assert np.concatenate(errors).mean() < 0.05


def test_face_poses_and_the_focal_length_come_out_of_one_photo(cube):
    lay, pr = cube
    rng = np.random.default_rng(2)
    model = sim.cube_corner()
    cam = cube_camera(CUBE_VIEWS[1])
    photo, truth = sim.photograph(model, pr, cam, rng)
    res = rc.recover(photo, lay, pr)
    focal, K, _ = rc.calibrate_focal(res, photo.shape)
    assert abs(K[0, 0] / cam.K[0, 0] - 1) < 0.03
    for f, (R, t) in rc.face_poses(res, cam.K).items():
        k = next(i for i, F in enumerate(model.faces) if F["index"] == f)
        A = model.faces[k]["A"]
        true_x = cam.R @ A[:, 0]                    # the sheet's x axis, in camera coordinates
        assert np.degrees(np.arccos(np.clip(R[:, 0] @ true_x, -1, 1))) < 1.0
        assert np.linalg.norm(t - (cam.R @ A[:, 2] + cam.t)) < 0.01 * np.linalg.norm(t)


def test_compare_folds_sees_a_fold_three_degrees_off():
    faces = sim.zigzag_faces(4)
    lay = L.face_layout(faces)
    pr = L.Print(L.render(lay, 20), lay.sheet_mm)
    cam = sim.look_at([100, 180, 160], sim.zigzag(4, 90).center, size=SIZE)
    res = {}
    for angle in (90, 93):
        photo, _ = sim.photograph(sim.zigzag(4, angle), pr, cam, np.random.default_rng(0))
        res[angle] = rc.recover(photo, lay, pr)
    assert pic.compare_folds(res[90], res[90], lay)["max"] < 1e-9
    assert pic.compare_folds(res[90], res[93], lay)["median"] > 1.0


def test_the_real_cube_photo_agrees_with_fold_maps_checker_corners():
    """Real paper: fold-map's photo of the folded ChArUco board. The checker corners fold-map measures
    aren't used here, so they test the maps on points they weren't fitted to."""
    sys.path.insert(1, str(ROOT / "fold-map"))
    import photo_map as pm
    photo = pm.load_photo(ROOT / "fold-map" / "charuco pics" / "holbein_cube.JPG")
    lay = L.charuco_layout(L.grid_faces(4))
    res = rc.recover(photo, lay, L.Print(L.render(lay, 20), lay.sheet_mm))
    board = pm.make_board()
    markers = pm.detect(photo, board)
    faces = pm.fit_faces(photo, markers, board, pm.find_faces(markers, board))
    for name, f, limit_mm in (("top", 6, 0.25), ("left", 5, 0.1), ("right", 10, 0.1)):
        ref = faces[name]
        P, Q = ref["P"][len(ref["Pm"]):], ref["Q"][len(ref["Pm"]):]
        d = np.linalg.norm(rc.apply_warp(res["faces"][f]["warp"], P) - Q, axis=1)
        assert np.median(d) / rc.px_per_mm(res["faces"][f]["H"], P.mean(0)) < limit_mm, name


def test_the_color_code_finds_faces_whose_markers_are_too_small_to_read():
    """A deep zigzag from 42 cm: half its walls are too foreshortened for their markers, but the color
    code says roughly where that paper is, and ECC takes it from there."""
    faces = sim.zigzag_faces(10)
    coded = L.face_layout(faces, color_code=0.35)
    gray_print = L.Print(L.render(coded, 20), coded.sheet_mm)
    model = sim.zigzag(10, 120)
    d = np.array([0.15, 1, 0.9])
    cam = sim.look_at(model.center + 420 * d / np.linalg.norm(d), model.center, size=SIZE)
    photo, truth = sim.photograph(model, L.Print(L.render_color(coded, 20), coded.sheet_mm), cam, np.random.default_rng(0))
    res = rc.recover(photo, coded, gray_print)
    before = sim.evaluate(res, truth)
    added = rc.seed_from_color(photo, res, coded, gray_print)
    after = sim.evaluate(res, truth)
    assert len(added) >= 3
    assert after["missing"] < before["missing"] - 0.2 and after["within_2px"] > 0.85, (before, after)
    assert after["false_paper"] < 0.01


def test_the_color_code_leaves_the_gray_print_alone():
    lay = L.face_layout(L.grid_faces(4), color_code=0.35)
    color, gray_ = L.render_color(lay, 4), L.render(lay, 4)
    level = color.mean(-1).max()
    assert np.allclose(color.mean(-1), gray_ * level, atol=0.01)
