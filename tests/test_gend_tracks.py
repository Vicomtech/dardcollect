"""Person tracks for the gend crops: the id of a face across frames, and cutting one track only."""

import json
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest
from test_gend_crops import FakePoser

from dardcollect import gend_crops as gc
from dardcollect import gend_tracks as gt

ROOT = Path(__file__).resolve().parents[1]
FRAMES = 60
B_FROM = 20  # person B walks in at this frame


def _scripted_video(path: Path) -> None:
    """Frame i is a flat grey of 4*i+2, so the fake detector can read the frame index back."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10, (320, 240))
    for i in range(FRAMES):
        writer.write(np.full((240, 320, 3), 4 * i + 2, np.uint8))
    writer.release()


class TwoPeople:
    """A is always there and drifts right; B appears at ``B_FROM`` on the right side."""

    def get_detections(self, frame, threshold):
        i = int(frame[0, 0, 0]) // 4
        boxes = [[20 + i, 20, 140 + i, 220]]
        if i >= B_FROM:
            boxes.append([180, 20, 300, 220])
        return np.array(boxes, np.float32), np.ones(len(boxes), np.float32)


@pytest.fixture
def case(tmp_path):
    video = tmp_path / "media" / "case.mp4"
    video.parent.mkdir()
    _scripted_video(video)
    return tmp_path, video, tmp_path / "crops" / "case"


def _run(case, **kw):
    root, video, out = case
    return gc.extract(gc.CropRequest(video, out, root, **kw), TwoPeople(), FakePoser())


def _faces(case):
    return json.loads((case[2] / "faces.json").read_text())


def test_the_tracker_gives_one_id_per_person_and_lists_where_each_lives(case):
    _run(case, tracks=True)
    faces = _faces(case)
    assert faces["tracking"]["stride"] == 1 and faces["tracking"]["frames_tracked"] == FRAMES
    by_id = {t["track_id"]: t for t in faces["tracks"]}
    assert len(by_id) == 2
    a, b = by_id[1], by_id[2]
    assert a["first_frame"] <= 3 and a["last_frame"] == FRAMES - 1
    assert B_FROM <= b["first_frame"] <= B_FROM + 6  # a track is confirmed after a few hits
    assert b["best_frame"] >= b["first_frame"] and len(b["best_box"]) == 4
    unassigned = [
        f for f in faces["frames"] if f["track_id"] is None
    ]  # before a track is confirmed
    assert a["crops"] + b["crops"] + len(unassigned) == len(faces["frames"])
    assert len(unassigned) <= 4 and all(f["track_id"] in (1, 2, None) for f in faces["frames"])


def test_cutting_one_track_gives_only_its_person_and_names_the_frames_without_it(case):
    sidecar = json.loads(_run(case, track_id=2).read_text())
    assert sidecar["selection"]["face_choice"] == "track_2"
    faces = _faces(case)
    assert faces["face_choice"] == "track_2"
    assert faces["frames"] and all(f["track_id"] == 2 for f in faces["frames"])
    assert all(f["person_box"][0] == 180 for f in faces["frames"])  # B, never A
    assert min(f["frame_index"] for f in faces["frames"]) >= B_FROM
    reasons = {s["reason"] for s in sidecar["skipped"]}
    assert reasons == {"track_not_present"}  # B was not there yet


def test_a_track_that_does_not_exist_is_an_error_not_a_crop(case):
    with pytest.raises(gc.CropError, match="no frame of the video gave a face crop"):
        _run(case, track_id=9)


def test_without_tracking_no_track_is_claimed(case):
    _run(case)
    faces = _faces(case)
    assert "tracks" not in faces and all("track_id" not in f for f in faces["frames"])


def test_faces_with_tracks_validate_against_the_schema_and_the_chain_still_traces(case):
    from dardcollect import trace_verify as tv

    root = case[0]
    sidecar = _run(case, tracks=True)
    schema = json.loads((ROOT / "contracts/provenance/faces.schema.json").read_text())
    jsonschema.validate(_faces(case), schema)
    report = tv.verify(sidecar.relative_to(root).as_posix(), root)
    assert report.ok, [str(p) for p in report.problems]


def test_a_long_video_is_tracked_with_a_stride_and_a_crop_frame_uses_the_nearest_earlier_boxes():
    result = gt.TrackResult(stride=3, boxes={0: {1: [0, 0, 10, 10]}, 3: {1: [1, 0, 11, 10]}})
    assert result.at(2) == {1: [0, 0, 10, 10]} and result.at(5) == {1: [1, 0, 11, 10]}
    assert result.at(-1) == {}


def test_overlap_decides_which_track_a_box_belongs_to():
    tracks: dict[int, list[float]] = {1: [0, 0, 100, 100], 2: [200, 0, 300, 100]}
    assert gt.best_track([10, 0, 110, 100], tracks) == 1
    assert gt.best_track([205, 0, 305, 100], tracks) == 2
    assert gt.best_track([500, 500, 600, 600], tracks) is None


def test_a_video_longer_than_the_limit_is_tracked_with_a_stride(case, monkeypatch):
    monkeypatch.setattr(gt, "MAX_TRACKED", 20)
    _run(case, tracks=True)
    tracking = _faces(case)["tracking"]
    assert tracking["stride"] == 3 and tracking["frames_tracked"] == 20  # 60 frames, every 3rd
