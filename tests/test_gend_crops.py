"""The gend crops of one video, with fake detector and pose models (no GPU)."""

import json
import tomllib
from pathlib import Path

import cv2
import numpy as np
import pytest

from dardcollect import contract_sidecar as cs
from dardcollect import gend_crops as gc
from dardcollect import trace_verify as tv

ROOT = Path(__file__).resolve().parents[1]
FRAMES = 40


def _video(path: Path, n: int = FRAMES) -> None:
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(n):
        writer.write(rng.integers(0, 255, (240, 320, 3), np.uint8))
    writer.release()


class FakeDetector:
    def __init__(self, persons=1):
        self.persons = persons

    def get_detections(self, frame, threshold):
        boxes = np.array([[10, 10, 300, 230]] * self.persons, dtype=np.float32)
        return boxes, np.ones(len(boxes), np.float32)


class FakePoser:
    """A face with the five landmarks in place; ``weak`` frames get low scores on some of them."""

    def __init__(self, weak_calls=(), blind_calls=()):
        self.calls = 0
        self.weak, self.blind = set(weak_calls), set(blind_calls)

    def get_keypoints(self, frame, bbox):
        call, self.calls = self.calls, self.calls + 1
        k = np.zeros((133, 2), np.float32)
        k[2], k[1], k[0], k[71], k[77] = (130, 100), (190, 100), (160, 130), (135, 165), (185, 165)
        k[23:91] = np.random.default_rng(call).uniform(110, 210, (68, 2))
        scores = np.full(133, 0.9, np.float32)
        if call in self.weak:
            scores[71] = 0.0
        if call in self.blind:
            scores[:] = 0.0
        return k, scores


@pytest.fixture
def case(tmp_path):
    video = tmp_path / "media" / "case.mp4"
    video.parent.mkdir()
    _video(video)
    return tmp_path, video, tmp_path / "crops" / "case"


def _run(case, detector=None, poser=None):
    root, video, out = case
    req = gc.CropRequest(video, out, root)
    return gc.extract(req, detector or FakeDetector(), poser or FakePoser())


def test_a_video_gives_the_selected_frames_as_lossless_crops_with_a_valid_sidecar(case):
    root, _, out = case
    sidecar = json.loads(_run(case).read_text())
    assert sidecar["artifact_type"] == "face_crop_set" and len(sidecar["frames"]) == 32
    assert sidecar["selection"]["total_frames"] == FRAMES and sidecar["skipped"] == []
    first = sidecar["frames"][0]
    assert first["position"] == 0 and first["frame_index"] == 0 and first["landmark_count"] == 5
    pngs = sorted(out.glob("frame_*.png"))
    crop = cv2.imread(str(pngs[0]))
    assert len(pngs) == 32 and crop is not None and crop.shape == (256, 256, 3)
    assert [f["frame_index"] for f in sidecar["frames"]] == sidecar["selection"]["frame_ids"]
    assert sidecar["low_landmarks_frames"] == 0
    assert sidecar["profile"]["id"] == "gend" and sidecar["producer"]["tool_name"] == "dardcollect"
    assert sidecar["input"] == {
        "file": "media/case.mp4",
        "sha256": cs.sha256_file(root / "media" / "case.mp4"),
    }


def test_the_crop_set_traces_to_the_input_and_every_crop(case):
    root, _, _ = case
    sidecar = _run(case)
    report = tv.verify(sidecar, root)
    assert report.ok, [str(p) for p in report.problems]
    assert report.verified_links == 34  # the input video, 32 crops and faces.json


def test_a_changed_crop_is_named_by_the_trace(case):
    root, _, out = case
    sidecar = _run(case)
    victim = sorted(out.glob("frame_*.png"))[3]
    victim.write_bytes(b"tampered")
    (problem,) = tv.verify(sidecar, root).problems
    assert problem.kind == tv.HASH_MISMATCH and victim.name in problem.detail


def test_weak_landmarks_give_a_flagged_crop_not_a_dropped_one(case):
    sidecar = json.loads(_run(case, poser=FakePoser(weak_calls={0, 5})).read_text())
    flagged = [f for f in sidecar["frames"] if f["low_landmarks"]]
    assert len(sidecar["frames"]) == 32 and len(flagged) == 2 and flagged[0]["landmark_count"] == 4
    assert sidecar["low_landmarks_frames"] == 2


def test_frames_without_a_usable_face_are_listed_with_the_reason(case):
    sidecar = json.loads(_run(case, poser=FakePoser(blind_calls={1, 2})).read_text())
    assert len(sidecar["frames"]) == 30
    assert [s["reason"] for s in sidecar["skipped"]] == ["no_face_keypoints"] * 2
    assert [f["position"] for f in sidecar["frames"]] == list(
        range(30)
    )  # positions stay consecutive


def test_no_person_gives_no_crops_and_an_error(case):
    class Nobody:
        def get_detections(self, frame, threshold):
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)

    with pytest.raises(gc.CropError, match="no frame"):
        _run(case, detector=Nobody())


def test_the_largest_face_is_chosen(case):
    class TwoPeople(FakePoser):
        def get_keypoints(self, frame, bbox):
            k, s = super().get_keypoints(frame, bbox)
            if (
                self.calls % 2 == 1
            ):  # the first person of each frame: a tiny face with other landmarks
                k[23:91] = k[23:91] * 0.0 + 100.0
                k[2] = (1, 1)
            return k, s

    sidecar = json.loads(
        _run(case, detector=FakeDetector(persons=2), poser=TwoPeople()).read_text()
    )
    assert all(f["face_box_area"] > 1000 for f in sidecar["frames"])


def test_a_video_outside_the_root_is_refused(case, tmp_path_factory):
    _, video, out = case
    other = tmp_path_factory.mktemp("elsewhere")
    with pytest.raises(cs.ContractError, match="not inside"):
        gc.extract(gc.CropRequest(video, out, other), FakeDetector(), FakePoser())


def test_an_unreadable_video_is_an_error(tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"nope")
    with pytest.raises(gc.CropError, match="cannot be read"):
        gc.extract(gc.CropRequest(bad, tmp_path / "o", tmp_path), FakeDetector(), FakePoser())


def test_a_short_video_gives_fewer_crops_not_repeats(tmp_path):
    video = tmp_path / "short.mp4"
    _video(video, 10)
    sidecar = json.loads(
        gc.extract(
            gc.CropRequest(video, tmp_path / "o", tmp_path), FakeDetector(), FakePoser()
        ).read_text()
    )
    assert [f["frame_index"] for f in sidecar["frames"]] == list(range(10))


def test_the_sidecar_is_validated_before_it_is_written(case):
    _, _, out = case
    data = cs.base_fields("face_crop_set")
    with pytest.raises(cs.ContractError, match="invalid"):
        cs.write_sidecar(out / "x.json", data)
    assert not (out / "x.json").exists() and not (out / "x.json.tmp").exists()


def test_the_tool_version_matches_pyproject():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert cs.TOOL_VERSION == version


def test_a_video_over_the_frame_limit_is_refused_before_any_detection(case):
    root, video, out = case
    req = gc.CropRequest(video, out, root, max_frames=FRAMES - 1)
    with pytest.raises(gc.CropError, match="more frames than allowed"):
        gc.extract(req, FakeDetector(), FakePoser())
    assert not list(out.glob("*.png"))


def test_the_time_limit_stops_the_run_with_an_error(case):
    root, video, out = case
    req = gc.CropRequest(video, out, root, time_limit_s=0.0)
    with pytest.raises(gc.CropError, match="time limit"):
        gc.extract(req, FakeDetector(), FakePoser())


def _fake_quality(frame, keypoints, scores):
    """Stands in for the OFIQ models: measures the SAME frame and keypoints it is given."""
    if scores[71] < 0.1:  # weak mouth corner in the fake pose: no OFIQ render possible
        return None
    return {
        "sharpness": 80.0,
        "unified_score": float(keypoints[0][0]),
        "head_pose": {"yaw_deg": 1.5},
    }


def test_quality_is_joined_to_the_crops_by_frame_index_and_traced(case):
    root, video, out = case
    sidecar = gc.extract(
        gc.CropRequest(video, out, root), FakeDetector(), FakePoser(weak_calls={2}), _fake_quality
    )
    data = json.loads(sidecar.read_text())
    (q_out,) = [o for o in data["outputs"] if o["role"] == "quality"]
    quality = json.loads((root / q_out["file"]).read_text())
    assert quality["artifact_type"] == "face_quality" and quality["profile"] == {"id": "gend"}
    assert [f["frame_index"] for f in quality["frames"]] == [
        f["frame_index"] for f in data["frames"]
    ]
    measured = [f["measured"] for f in quality["frames"]]
    assert (
        measured.count(False) == 1 and measured[2] is False
    )  # the frame without an OFIQ render says so
    assert "sharpness" not in quality["frames"][2] and quality["frames"][0]["sharpness"] == 80.0
    report = tv.verify(sidecar, root)
    assert report.ok, [str(p) for p in report.problems]
    assert q_out["file"] in " ".join(report.sidecars) or q_out["file"].endswith("quality.json")
    (root / q_out["file"]).write_text(json.dumps({**quality, "frames": []}))
    assert tv.verify(sidecar, root).kinds()  # a changed quality file is named


def test_without_a_scorer_there_is_no_quality_file(case):
    root, video, out = case
    sidecar = gc.extract(gc.CropRequest(video, out, root), FakeDetector(), FakePoser())
    assert not (out / "quality.json").exists()
    assert all(o["role"] != "quality" for o in json.loads(sidecar.read_text())["outputs"])


def test_faces_json_gives_the_box_and_landmarks_of_the_chosen_face_for_a_viewer(case):
    root, video, out = case
    sidecar = gc.extract(gc.CropRequest(video, out, root), FakeDetector(persons=2), FakePoser())
    data = json.loads(sidecar.read_text())
    (f_out,) = [o for o in data["outputs"] if o["role"] == "faces"]
    faces = json.loads((root / f_out["file"]).read_text())
    assert faces["artifact_type"] == "faces" and faces["face_choice"] == gc.FACE_CHOICE
    assert [f["frame_index"] for f in faces["frames"]] == [f["frame_index"] for f in data["frames"]]
    first = faces["frames"][0]
    assert (
        first["n_persons"] == 2 and len(first["landmarks"]) == 5 and len(first["person_box"]) == 4
    )
    assert first["landmarks"][0] == {
        "x": 130.0,
        "y": 100.0,
        "confident": True,
    }  # viewer-left eye first
    assert tv.verify(sidecar, root).ok  # listed as an output with its hash
