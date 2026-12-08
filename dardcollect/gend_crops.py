"""Make the ``gend`` crops of one video: 32 evenly spaced frames, aligned, lossless, with a sidecar.

    python -m dardcollect.gend_crops <video> <output_dir> --root <provenance_root>

The detections are DARDcollect's own (YOLOX person boxes, CigPose keypoints). For each selected
frame the person with the largest face box is kept, as GenD's ``detector.py`` kept the largest
face. A frame that gives no crop is listed in ``skipped`` with the reason; no crop is ever made
from a guess. Output: ``frame_<index>.png`` per crop and ``crop_set.json`` (contract artifact
``face_crop_set``).
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dardcollect import contract_sidecar as cs
from dardcollect import gend_profile as gp
from dardcollect import gend_tracks as gt

logger = logging.getLogger(__name__)

FACE_CHOICE = "largest_face_per_frame"


class CropError(RuntimeError):
    """The video cannot be read, or no frame gave a crop."""


@dataclass(frozen=True)
class CropRequest:
    video: Path
    out_dir: Path
    root: Path  # every path in the sidecar is relative to it
    profile: gp.GendProfile = field(default_factory=gp.GendProfile)
    detection_threshold: float = 0.5
    keypoint_threshold: float = 0.3
    max_frames: int | None = None  # refuse a video with more frames than this
    time_limit_s: float | None = None  # stop with an error when the run takes longer
    frame_range: tuple[int, int] | None = None  # only frames start..end (inclusive): a segment
    person_rank: int = 0  # 0 = the person with the largest face, 1 = the next one, ...
    track_id: int | None = None  # cut only the person of this track (see ``gend_tracks``)
    tracks: bool = False  # run the tracker and list the tracks, even if no track is chosen


def count_frames(video: Path) -> int:
    """Frames in the video, counted by reading the stream (container counts can be wrong)."""
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise CropError("the video cannot be read")
        count = 0
        while cap.grab():
            count += 1
        return count
    finally:
        cap.release()


def read_selected(video: Path, wanted: set[int]):
    """Yield ``(frame_index, BGR frame)`` for the wanted indices, in one sequential pass."""
    cap = cv2.VideoCapture(str(video))
    try:
        last = max(wanted)
        for index in range(last + 1):
            if not cap.grab():
                return
            if index in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    yield index, frame
    finally:
        cap.release()


def best_face(frame: np.ndarray, detector, poser, req: CropRequest, tracks=None):
    """Landmarks of the chosen person of the frame, or ``(None, reason)``.

    By default the person of rank ``req.person_rank`` by face-box area (rank 0 is the largest face,
    as GenD's ``detector.py`` chose): a choice per frame, not an identity. With ``req.track_id`` the
    person whose box belongs to that track in this frame (``tracks`` maps track id to box); a frame
    where the track is not present gives ``track_not_present``. When ``tracks`` is given, the chosen
    person's ``track_id`` (or ``None``) goes into the metadata.
    """
    boxes, _scores = detector.get_detections(frame, req.detection_threshold)
    if len(boxes) == 0:
        return None, "no_person_detected"
    candidates = []
    for person, box in enumerate(boxes):
        keypoints, scores = poser.get_keypoints(frame, [float(v) for v in box])
        area = gp.face_box_area(keypoints, scores, req.keypoint_threshold)
        if area > 0.0:
            meta: dict[str, Any] = {
                "person_index": person,
                "n_persons": len(boxes),
                "person_box": [float(v) for v in box],
            }
            candidates.append((area, (keypoints, scores), meta))
    if not candidates:
        return None, "no_face_keypoints"
    candidates.sort(key=lambda c: -c[0])
    if req.track_id is not None:
        target = (tracks or {}).get(req.track_id)
        scored = [(gt.iou(c[2]["person_box"], target), c) for c in candidates] if target else []
        scored = [s for s in scored if s[0] >= gt.MIN_IOU]
        if not scored:
            return None, "track_not_present"
        area, best, meta = max(scored, key=lambda s: s[0])[1]
    elif req.person_rank >= len(candidates):
        return None, "no_person_of_that_rank"
    else:
        area, best, meta = candidates[req.person_rank]
    if tracks is not None:
        meta = {**meta, "track_id": gt.best_track(meta["person_box"], tracks)}
    best_keypoints, best_scores = best
    landmarks = gp.landmarks_from_keypoints(best_keypoints, best_scores, req.keypoint_threshold)
    return (landmarks, area, best, meta), None


def extract(req: CropRequest, detector, poser, quality=None, on_progress=None) -> Path:
    """Write the crops and the sidecar; return the sidecar path. Raises ``CropError`` if no crop.

    ``quality`` (optional) is a callable ``(frame, keypoints, scores) -> dict | None`` that measures
    the face quality of the SAME frame with the SAME keypoints (``dardcollect.gend_quality``); its
    results go to ``quality.json``, one entry per frame that gave a crop. ``on_progress`` is an
    optional callable ``(stage, fraction)`` told about ``decode`` and ``crops`` (quality is
    measured frame by frame with the crops).
    """
    started = time.monotonic()
    total = count_frames(req.video)
    if total < 1:
        raise CropError("the video has no frames")
    if req.max_frames is not None and total > req.max_frames:
        raise CropError("the video has more frames than allowed")
    ids = _select_ids(req, total)
    _tell(on_progress, "decode", 1.0)
    req.out_dir.mkdir(parents=True, exist_ok=True)
    frames, skipped, outputs, qualities, faces = [], [], [], [], []
    tracked = None
    if req.track_id is not None or req.tracks:
        tracked = gt.track_video(
            req.video, detector, total, req.frame_range, req.detection_threshold
        )
        _tell(on_progress, "tracks", 1.0)
    for index, frame in read_selected(req.video, set(ids)):
        if req.time_limit_s is not None and time.monotonic() - started > req.time_limit_s:
            raise CropError("the time limit was exceeded")
        _tell(on_progress, "crops", (len(frames) + len(skipped)) / len(ids))
        found, reason = best_face(
            frame, detector, poser, req, tracked.at(index) if tracked else None
        )
        aligned = gp.align(frame, found[0], req.profile) if found else None
        if aligned is None:
            skipped.append({"frame_index": index, "reason": reason or "too_few_landmarks"})
            continue
        png = req.out_dir / f"frame_{index:06d}.png"
        cv2.imwrite(str(png), aligned.image)
        rel = cs.relative_to_root(png, req.root)
        outputs.append({"file": rel, "sha256": cs.sha256_file(png), "role": "crop"})
        frames.append(_frame_entry(len(frames), index, rel, aligned, found[1]))
        faces.append(_face_entry(index, found, aligned))
        if quality is not None:
            measured = quality(frame, *found[2])
            qualities.append(
                {"frame_index": index, "measured": measured is not None, **(measured or {})}
            )
    missing = sorted(
        set(ids) - {f["frame_index"] for f in frames} - {s["frame_index"] for s in skipped}
    )
    skipped += [{"frame_index": i, "reason": "frame_not_decoded"} for i in missing]
    if not frames:
        raise CropError("no frame of the video gave a face crop")
    outputs.append(_write_faces(req, faces, tracked))
    if quality is not None:
        outputs.append(_write_quality(req, qualities))
    result = _Result(total, ids, frames, skipped, outputs)
    return _write_sidecar(req, result)


def _face_entry(index: int, found, aligned: gp.Aligned) -> dict:
    """Where the face was in the source frame, for a viewer (biometric: stays on the volume)."""
    landmarks, _area, _kp, meta = found
    points = landmarks.points
    return {
        "frame_index": index,
        **meta,
        "landmarks": [
            {"x": round(float(x), 2), "y": round(float(y), 2), "confident": bool(c)}
            for (x, y), c in zip(points, landmarks.confident, strict=True)
        ],
        "landmark_count": aligned.landmark_count,
        "chosen": True,
    }


def _select_ids(req: CropRequest, total: int) -> list[int]:
    """The frames to cut: evenly spaced over the whole video, or over the requested segment."""
    if req.frame_range is None:
        return gp.select_frame_ids(total, req.profile.num_frames)
    start, end = req.frame_range
    if not 0 <= start <= end < total:
        raise CropError("the segment lies outside the video")
    return [start + i for i in gp.select_frame_ids(end - start + 1, req.profile.num_frames)]


def _face_choice(req: CropRequest) -> str:
    if req.track_id is not None:
        return f"track_{req.track_id}"
    return FACE_CHOICE if req.person_rank == 0 else f"face_rank_{req.person_rank}_per_frame"


def _tell(on_progress, stage: str, fraction: float) -> None:
    if on_progress is not None:
        on_progress(stage, min(1.0, max(0.0, fraction)))


def _write_faces(req: CropRequest, faces: list[dict], tracked: gt.TrackResult | None) -> dict:
    """``faces.json``: person box and landmarks of the chosen face of each frame with a crop.

    With tracking: the track id of each face and the list of tracks of the run.
    """
    data = cs.base_fields("faces")
    data.update(
        {
            "face_choice": _face_choice(req),
            "landmark_order": [
                "viewer_left_eye",
                "viewer_right_eye",
                "nose_tip",
                "mouth_left",
                "mouth_right",
            ],
            "frames": faces,
        }
    )
    if tracked is not None:
        chosen: dict[int, int] = {}
        for f in faces:
            if f.get("track_id") is not None:
                chosen[f["track_id"]] = chosen.get(f["track_id"], 0) + 1
        data["tracking"] = {
            "method": "OC-SORT (PersonTracker)",
            "stride": tracked.stride,
            "frames_tracked": tracked.frames_tracked,
            "note": "a track id is valid inside this file only; it is not an identity",
        }
        data["tracks"] = tracked.summaries(chosen)
    path = req.out_dir / "faces.json"
    cs.write_sidecar(path, data)
    return {
        "file": cs.relative_to_root(path, req.root),
        "sha256": cs.sha256_file(path),
        "role": "faces",
        "uuid": data["uuid"],
    }


def _write_quality(req: CropRequest, qualities: list[dict]) -> dict:
    """``quality.json``: measurements of every frame that gave a crop, joined by ``frame_index``."""
    data = cs.base_fields("face_quality")
    data.update(
        {
            "profile": {"id": req.profile.id},
            "measurement": "OFIQ (ISO/IEC 29794-5) and MagFace, on the OFIQ render of each frame",
            "frames": qualities,
        }
    )
    path = req.out_dir / "quality.json"
    cs.write_sidecar(path, data)
    return {
        "file": cs.relative_to_root(path, req.root),
        "sha256": cs.sha256_file(path),
        "role": "quality",
        "uuid": data["uuid"],
    }


def _frame_entry(position: int, index: int, rel: str, aligned: gp.Aligned, area: float) -> dict:
    return {
        "position": position,
        "frame_index": index,
        "file": rel,
        "landmark_count": aligned.landmark_count,
        "low_landmarks": aligned.low_landmarks,
        "matrix": aligned.matrix.round(6).tolist(),
        "face_box_area": round(area, 2),
    }


@dataclass(frozen=True)
class _Result:
    total_frames: int
    frame_ids: list[int]
    frames: list[dict]
    skipped: list[dict]
    outputs: list[dict]


def _write_sidecar(req: CropRequest, r: _Result) -> Path:
    data = cs.base_fields("face_crop_set")
    data.update(
        {
            "input": {
                "file": cs.relative_to_root(req.video, req.root),
                "sha256": cs.sha256_file(req.video),
            },
            "profile": req.profile.as_dict(),
            "selection": {
                "mode": "fixed_num_frames",
                "total_frames": r.total_frames,
                "frame_ids": r.frame_ids,
                "face_choice": _face_choice(req),
                **(
                    {
                        "segment": {
                            "start_frame": req.frame_range[0],
                            "end_frame": req.frame_range[1],
                        }
                    }
                    if req.frame_range
                    else {}
                ),
            },
            "frames": r.frames,
            "skipped": r.skipped,
            "outputs": r.outputs,
            "low_landmarks_frames": sum(1 for f in r.frames if f["low_landmarks"]),
        }
    )
    path = req.out_dir / "crop_set.json"
    cs.write_sidecar(path, data)
    return path


def main(argv: list[str] | None = None) -> int:
    from dardcollect import DetectorConfig, PersonDetector, PoseEstimator
    from dardcollect.config import DEFAULT_MODELS_PATH

    ap = argparse.ArgumentParser(description="Make the gend crops of one video.")
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument(
        "--root", required=True, help="provenance root; the video and out_dir are inside it"
    )
    ap.add_argument("--models", default=DEFAULT_MODELS_PATH)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--quality", action="store_true", help="also measure the quality of each frame")
    ap.add_argument("--num-frames", type=int, default=gp.GendProfile.num_frames)
    args = ap.parse_args(argv)
    cfg = DetectorConfig(0.5, 0.5, 3, 30, 0.3, models_path=args.models, gpu_id=args.gpu_id)
    detector = PersonDetector(
        cfg, str(Path(args.models) / "yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx")
    )
    poser = PoseEstimator(cfg, str(Path(args.models) / "cigpose-m_coco-wholebody_256x192.onnx"))
    profile = gp.GendProfile(num_frames=args.num_frames)
    req = CropRequest(Path(args.video), Path(args.out_dir), Path(args.root), profile)
    scorer = None
    if args.quality:
        from dardcollect.gend_quality import ofiq_scorer
        from dardcollect.quality import load_models as load_quality_models

        scorer = ofiq_scorer(load_quality_models(Path(args.models), args.gpu_id))
    sidecar = extract(req, detector, poser, scorer)
    print(sidecar)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
