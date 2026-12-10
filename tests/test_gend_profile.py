"""The gend profile geometry: synthetic landmarks and agreement with GenD's own code."""

import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

from dardcollect import gend_profile as gp

PROFILE = gp.GendProfile()
GEND_DETECTOR = Path(__file__).resolve().parents[2] / "glassfake" / "detector.py"


def _similarity(scale: float, degrees: float, tx: float, ty: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    return np.array(
        [[scale * np.cos(a), -scale * np.sin(a), tx], [scale * np.sin(a), scale * np.cos(a), ty]]
    )


def _landmarks_for(matrix: np.ndarray, confident=(True,) * 5) -> gp.Landmarks:
    """Landmarks in a source frame that a known similarity maps onto the template."""
    inv = cv2.invertAffineTransform(matrix.astype(np.float32))
    dst = gp.destination(PROFILE.size, PROFILE.scale).reshape(1, -1, 2)
    pts = cv2.transform(dst, inv).reshape(-1, 2).astype(np.float32)
    return gp.Landmarks(pts, np.array(confident, dtype=bool))


def _frame(seed=0, size=700) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)


def test_the_destination_keeps_gends_context_margin():
    dst = gp.destination(256, 1.3)
    # eyes at 0.46 of the height inside a 1.3 margin: (0.46 * 256 + 38.4) * 256 / 332.8
    assert dst[0, 1] == pytest.approx((0.46 * 256 + 256 * 0.15) * 256 / (256 * 1.3), rel=1e-5)
    assert dst[:, 0].min() > 0 and dst[:, 0].max() < 256 and dst[:, 1].max() < 256


def test_known_landmarks_are_mapped_onto_the_template():
    true = _similarity(0.4, 12.0, -30.0, 25.0)
    lm = _landmarks_for(true)
    out = gp.align(_frame(), lm, PROFILE)
    assert out is not None and not out.low_landmarks and out.landmark_count == 5
    assert out.image.shape == (256, 256, 3)
    assert np.allclose(out.matrix, true, atol=1e-3)
    mapped = cv2.transform(lm.points.reshape(1, -1, 2), out.matrix.astype(np.float32)).reshape(
        -1, 2
    )
    assert np.allclose(mapped, gp.destination(256, 1.3), atol=1e-2)


def _upstream_align_face():
    """GenD's own ``align_face``, lifted out of ``detector.py`` without its heavy imports."""
    tree = ast.parse(GEND_DETECTOR.read_text(encoding="utf-8"))
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "align_face")
    scope = {"np": np, "cv2": cv2}
    exec(compile(ast.Module([func], []), "detector.py", "exec"), scope)
    return scope["align_face"]


@pytest.mark.skipif(not GEND_DETECTOR.exists(), reason="needs ../glassfake/detector.py")
def test_the_crop_is_pixel_identical_to_gends_align_face():
    upstream = _upstream_align_face()
    frame = _frame(3)
    lm = _landmarks_for(_similarity(0.37, -8.0, 10.0, 40.0))
    mine = gp.align(frame, lm, PROFILE)
    theirs, _ = upstream(frame, lm.points.copy(), target_size=(256, 256), scale=1.3)
    assert mine is not None and np.array_equal(mine.image, theirs)


def test_four_confident_landmarks_give_a_flagged_crop():
    lm = _landmarks_for(_similarity(0.5, 0.0, 0.0, 0.0), confident=(True, True, True, False, True))
    out = gp.align(_frame(), lm, PROFILE)
    assert out is not None and out.low_landmarks and out.landmark_count == 4


def test_too_few_landmarks_give_no_crop_never_a_guess():
    lm = _landmarks_for(
        _similarity(0.5, 0.0, 0.0, 0.0), confident=(True, True, False, False, False)
    )
    assert gp.align(_frame(), lm, PROFILE) is None
    none = gp.Landmarks(np.zeros((5, 2), np.float32), np.zeros(5, dtype=bool))
    assert gp.align(_frame(), none, PROFILE) is None


def test_degenerate_landmarks_give_no_crop():
    same = gp.Landmarks(np.full((5, 2), 100.0, np.float32), np.ones(5, dtype=bool))
    assert gp.align(_frame(), same, PROFILE) is None


def test_frame_selection_reproduces_the_thesis_indices():
    ids = gp.select_frame_ids(451, 32)
    assert ids[:6] == [0, 14, 29, 43, 58, 72] and ids[-1] == 450 and len(ids) == 32


def test_a_short_video_does_not_repeat_a_frame():
    assert gp.select_frame_ids(10, 32) == list(range(10))
    assert gp.select_frame_ids(1, 32) == [0]
    with pytest.raises(ValueError):
        gp.select_frame_ids(0, 32)


def test_keypoints_map_to_the_template_order():
    kpts = np.zeros((133, 2), np.float32)
    kpts[2], kpts[1], kpts[53], kpts[71], kpts[77] = (
        (10, 10),
        (30, 10),
        (20, 20),
        (12, 30),
        (28, 30),
    )
    kpts[0] = (20, 5)  # COCO body nose: between the brows
    scores = np.ones(133, np.float32)
    scores[71] = 0.1
    lm = gp.landmarks_from_keypoints(kpts, scores, 0.3)
    assert lm.points[0].tolist() == [10, 10] and lm.points[1].tolist() == [
        30,
        10,
    ]  # viewer-left eye first
    assert lm.points[2].tolist() == [20, 20]  # the nose tip (dlib 30 = COCO-133 index 53)
    assert lm.confident.tolist() == [True, True, True, False, True] and lm.count == 4
    short = gp.landmarks_from_keypoints(kpts[:20], scores[:20], 0.3)
    assert short.count == 0


def test_the_largest_face_wins():
    scores = np.ones(133, np.float32)
    small, large = np.zeros((133, 2), np.float32), np.zeros((133, 2), np.float32)
    for k, s in ((small, 10.0), (large, 30.0)):
        k[23:91] = np.random.default_rng(1).uniform(0, s, (68, 2))
    assert gp.face_box_area(large, scores, 0.3) > gp.face_box_area(small, scores, 0.3) > 0
    assert gp.face_box_area(large, np.zeros(133, np.float32), 0.3) == 0.0


def test_profile_describes_itself_for_the_sidecar():
    d = PROFILE.as_dict()
    assert (
        d["id"] == "gend" and d["parameters"]["size"] == 256 and d["parameters"]["num_frames"] == 32
    )
    assert d["parameters"]["frame_selection"] == "linear" and len(d["parameters"]["template"]) == 5
