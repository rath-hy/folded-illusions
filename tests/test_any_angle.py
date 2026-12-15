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
        photo, truth = sim.photograph(model, lay, pr, cam, rng)
        e = sim.evaluate(rc.recover(photo, lay, pr), truth)
        assert e["within_2px"] > 0.9 and e["false_paper"] < 0.01, e


def test_the_picture_appears_from_the_camera(cube):
    lay, pr = cube
    rng = np.random.default_rng(11)
    model = sim.cube_corner().bowed(0.8, rng)
    cam = cube_camera(CUBE_VIEWS[0])
    photo, _ = sim.photograph(model, lay, pr, cam, rng)
    res = rc.recover(photo, lay, pr)
    picture = pic.test_picture((300, 400))
    sheet, printed, visible, frame = pic.project_picture(picture, res, lay, dpi=150)
    assert printed.any() and (visible >= 0).sum() < printed.sum()          # bleed added around
    view, vt = sim.photograph(model, lay, L.Print(sheet, lay.height_mm), cam, np.random.default_rng(1), noise=0.0)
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
    photo, truth = sim.photograph(model, lay, pr, cam, rng)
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
        photo, _ = sim.photograph(sim.zigzag(4, angle), lay, pr, cam, np.random.default_rng(0))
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
    photo, truth = sim.photograph(model, coded, L.sheet_print(coded, color=True), cam, np.random.default_rng(0))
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


def test_both_sides_of_the_paper_are_mapped(tmp_path):
    """A staircase seen from below its steps: about half the paper shows its back. Every layout prints
    both sides: the back's faces are the front's mirrored, with their own markers, and they're recovered
    like any other face."""
    faces = sim.zigzag_faces(4)
    lay = L.face_layout(faces)
    assert len(lay.faces) == 8 and lay.width_mm == 2 * lay.sheet_mm
    assert np.allclose(np.sort(lay.faces[4][:, 0]), np.sort(2 * lay.sheet_mm - faces[0][:, 0]))
    assert sorted(set(lay.marker_face.values())) == list(range(8))
    lay.to_json(tmp_path / "two.json")
    assert L.Layout.from_json(tmp_path / "two.json").sheets == 1
    pr = L.Print(L.render(lay, 20), lay.sheet_mm)
    model = sim.zigzag(4, 90)
    e = np.radians(60)
    d = np.array([0, -np.cos(e), np.sin(e)])
    cam = sim.look_at(model.center + 330 * d, model.center, size=SIZE)
    photo, truth = sim.photograph(model, lay, pr, cam, np.random.default_rng(0))
    assert 0.3 < (truth["side"] == 2).sum() / (truth["side"] > 0).sum() < 0.7
    res = rc.recover(photo, lay, pr)
    assert any(f >= 4 for f in res["faces"]) and any(f < 4 for f in res["faces"])
    e = sim.evaluate(res, truth)
    assert e["within_2px"] > 0.95, e
    sheet, printed, _, _ = pic.project_picture(pic.test_picture((200, 300)), res, lay, dpi=50)
    assert sheet.shape[1] == 2 * sheet.shape[0] and printed[:, sheet.shape[0]:].any()      # ink on the back
    pic.save_print(sheet, tmp_path / "two.pdf", lay, dpi=50)


def test_the_fortune_teller_crease_pattern_folds_flat_and_takes_markers():
    """The hand-written fortune teller: a 4 x 4 grid plus each quadrant's diagonals. Every interior
    vertex meets Kawasaki's condition (alternate angles sum to 180 degrees), and all 32 faces, front
    and back, get markers."""
    import json
    fold = json.load(open(ROOT / "any-angle" / "models" / "fortune_teller_cp.fold"))
    V, E = np.array(fold["vertices_coords"]), fold["edges_vertices"]
    for v, (x, y) in enumerate(V):
        if 0 < x < 1 and 0 < y < 1:
            ends = [V[b if a == v else a] for a, b in E if v in (a, b)]
            angles = np.sort([np.arctan2(p[1] - y, p[0] - x) for p in ends])
            gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
            assert abs(gaps[::2].sum() - np.pi) < 1e-9
    lay = L.face_layout(L.fold_faces(ROOT / "any-angle" / "models" / "fortune_teller_cp.fold"))
    per_face = list(lay.marker_face.values())
    assert len(lay.faces) == 64 and min(per_face.count(f) for f in range(64)) >= 4


def test_the_fortune_teller_model_keeps_its_lengths_and_shows_one_side():
    """The open fortune teller: 8 faces inside and 8 outside, every edge its true length, and the
    printed side facing out on all of them (the toy shows only one side of the paper)."""
    model = sim.fortune_teller(ROOT / "any-angle" / "models" / "fortune_teller_cp.fold")
    assert sorted(F["surface"] for F in model.faces) == ["inside"] * 8 + ["outside"] * 8
    for k, F in enumerate(model.faces):
        X, P = model.point(k, F["polygon"]), F["polygon"]
        for i, j in ((0, 1), (1, 2), (0, 2)):
            assert abs(np.linalg.norm(X[i] - X[j]) - np.linalg.norm(P[i] - P[j])) < 1e-6
        into_bowl = model.normal(k) @ (np.array([0, 0, 60.0]) - X.mean(0)) > 0
        assert into_bowl == (F["surface"] == "inside")


def test_the_sonobe_icosahedron_is_thirty_rigid_units_with_markers_everywhere(tmp_path):
    """The simulated icosahedron: 30 units, 4 visible flap triangles each, every one rigid and showing
    the back of its sheet outward. Its layout is 30 sheets with 4 markers on every face of both sides
    (5760 markers), and prints front page, back page, each sheet's back where its front is seen from
    behind."""
    cp = ROOT / "any-angle" / "models" / "sonobe_unit.fold"
    model, sheets = sim.sonobe_icosahedron(cp, unit_mm=75.0)
    assert len(sheets) == 30 and len(model.faces) == 120
    for k, F in enumerate(model.faces):
        X, P = model.point(k, F["polygon"]), F["polygon"]
        for i in range(len(P)):
            j = (i + 1) % len(P)
            assert abs(np.linalg.norm(X[i] - X[j]) - np.linalg.norm(P[i] - P[j])) < 1e-6
        assert model.normal(k) @ (X.mean(0) - model.center) < 0          # printed side in, colored side out
    N = sum(len(f) for f in sheets)
    lay = L.face_layout(sheets, sheet_mm=75.0)
    assert (lay.sheets, lay.width_mm, lay.height_mm, len(lay.faces)) == (30, 150.0, 2250.0, 2 * N)
    per_face = np.bincount(list(lay.marker_face.values()), minlength=2 * N)
    assert len(lay.markers) == 5760 and (per_face == 4).all()      # every face, both sides
    f = model.faces[0]["index"]
    np.testing.assert_allclose(sorted(map(tuple, lay.faces[f + N])), sorted(map(tuple, lay.to_back(lay.faces[f]))))
    assert lay.sheet_of(f) == lay.sheet_of(f + N) == 0 and lay.sheet_of(N - 1) == 29
    pages = L.save_pdf(lay, tmp_path / "sonobe.pdf", px_mm=4)
    assert len(pages) == 2 * int(np.ceil(30 / 6))


def test_the_extended_marker_set_rejects_any_single_bit_error():
    """4X4_EXT: thousands of 4x4 markers, any two (in any rotation, and each against its own
    rotations) at least 2 bits apart, as DICT_4X4_1000 guarantees; and they read back."""
    import cv2
    d = L.aruco_dictionary("4X4_EXT")
    B = np.array([d.getBitsFromByteList(d.bytesList[i:i + 1], 4) for i in range(len(d.bytesList))]).reshape(-1, 4, 4)
    assert len(B) > 8000
    flat = B.reshape(len(B), -1).astype(np.int8)
    for k in range(4):
        R = np.rot90(B, k, axes=(1, 2)).reshape(len(B), -1).astype(np.int8)
        for s in range(0, len(B), 1000):
            D = (flat[s:s + 1000, None, :] != R[None]).sum(-1)
            if k == 0:
                D[np.arange(len(D)), s + np.arange(len(D))] = 99
            assert D.min() >= 2
    img = np.full((240, 1040), 255, np.uint8)
    ids = [0, 1234, 5000, len(B) - 1]
    for j, i in enumerate(ids):
        img[70:170, 70 + 250 * j:170 + 250 * j] = cv2.aruco.generateImageMarker(d, i, 100, borderBits=1)
    _, got, _ = cv2.aruco.ArucoDetector(d).detectMarkers(img)
    assert sorted(np.ravel(got)) == ids


def test_merging_two_viewpoints_keeps_each_views_faces():
    """merge_prints: each canvas pixel from the view that sees that face; a face both see goes to the
    view whose photo shows it larger, and bleed never beats a face's own view."""
    shape = (4, 6)
    sheet_a, sheet_b = np.zeros(shape + (3,)), np.ones(shape + (3,)) * 0.5
    vis_a, vis_b = np.full(shape, -1), np.full(shape, -1)
    vis_a[:, :2], vis_b[:, 4:] = 0, 2                     # face 0 only in A, face 2 only in B
    vis_a[:, 2:4], vis_b[:, 2:4] = 1, 1                   # face 1 in both, larger in B
    pr_a, pr_b = vis_a >= 0, vis_b >= 0
    pr_a[:, 4] = True                                      # A's bleed over B's face 2
    lab_a, lab_b = np.full((10, 10), -1), np.full((10, 10), -1)
    lab_a[:2, :2], lab_a[2, :2] = 0, 1                    # face 1: 2 px in photo A
    lab_b[:5, :5], lab_b[5:, :2] = 1, 2                   # face 1: 25 px in photo B
    res_a, res_b = dict(label=lab_a, faces={0: {}, 1: {}}), dict(label=lab_b, faces={1: {}, 2: {}})
    sheet, owner = pic.merge_prints([(sheet_a, pr_a, vis_a, None), (sheet_b, pr_b, vis_b, None)], [res_a, res_b])
    assert (owner[:, :2] == 0).all() and (owner[:, 2:] == 1).all()
    assert (sheet[:, :2] == 0).all() and (sheet[:, 2:] == 0.5).all()
