"""One preprocessing request: parse, verify the input, make the crops, write the record.

The input media is read, never written: every output goes under
``<root>/<output_subdir>/<analysis_id>/``. The SHA-256 of each input is computed when it is read,
checked against the hash the platform recorded at ingest when the request carries one, and echoed
in the response and in the ``preprocessing_analysis`` sidecar. One profile per request: the
questioned file and its references are cut the same way.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from dardcollect import contract_sidecar as cs
from dardcollect import gend_crops as gc
from dardcollect import gend_profile as gp
from dardcollect import media_info
from dardcollect.provenance import now_iso
from dardcollect.service.settings import TOOL_NAME, Settings
from dardcollect.trace_verify import safe_join

MAX_FILES = 8
MAX_PATH_LENGTH = 512
MAX_NUM_FRAMES = 128
MAX_SEGMENTS = 16
MAX_PERSON_RANK = 8
MAX_TRACK_ID = 100000
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class BadRequest(ValueError):
    """The request is not usable; the text is safe to publish (no path, no content)."""


@dataclass(frozen=True)
class FileSpec:
    path: str
    reference: bool
    sha256: str | None


@dataclass(frozen=True)
class ParsedRequest:
    analysis_id: str
    files: list[FileSpec]
    num_frames: int
    segments: list[tuple[float, float]]  # seconds; empty = the whole video
    person_rank: int = 0
    audio: bool = False
    track_id: int | None = None  # cut only this track (implies tracks)
    tracks: bool = False  # run the tracker and list the tracks


@dataclass(frozen=True)
class FileResult:
    spec: FileSpec
    input_sha256: str
    crop_set: str  # root-relative
    crops: list[str]  # root-relative
    crop_set_uuid: str
    crop_set_sha256: str
    quality: str | None = None  # root-relative quality.json, when quality was measured
    faces: str | None = None  # root-relative faces.json
    segment: dict | None = (
        None  # {"start_s", "end_s", "start_frame", "end_frame"} when cut by segment
    )
    tracks: list[dict] | None = None  # the tracks of the run (no boxes), when the tracker ran
    media: dict | None = None  # container, streams and duration (no location data)
    audio: dict | None = (
        None  # {"file", "sha256"} of the 16 kHz mono WAV, when asked for and present
    )


def _file_spec(raw: object) -> FileSpec:
    if not isinstance(raw, dict):
        raise BadRequest("every entry of file_list must be an object")
    entry = cast("dict[str, Any]", raw)
    path = entry.get("path")
    if not isinstance(path, str) or not path or len(path) > MAX_PATH_LENGTH:
        raise BadRequest("the file path is not valid")
    digest = entry.get("sha256")
    if digest is not None and not (isinstance(digest, str) and SHA256.match(digest)):
        raise BadRequest("the file hash is not a SHA-256")
    return FileSpec(path, bool(entry.get("reference", False)), digest)


def parse_request(body: dict) -> ParsedRequest:
    """Validate a ``preprocessing_request`` body; raises ``BadRequest``."""
    try:
        analysis_id = str(uuid.UUID(str(body.get("analysis_id"))))
    except ValueError as exc:
        raise BadRequest("the analysis id is not a valid UUID") from exc
    tools = body.get("requested_tools")
    names = [t.get("name") for t in tools if isinstance(t, dict)] if isinstance(tools, list) else []
    if TOOL_NAME not in names:
        raise BadRequest(f"this service offers the tool '{TOOL_NAME}' only")
    files = body.get("file_list")
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise BadRequest(f"file_list must hold between 1 and {MAX_FILES} files")
    params = cast("dict[str, Any]", body["params"]) if isinstance(body.get("params"), dict) else {}
    profile = params.get("profile", gp.GendProfile.id)
    if profile != gp.GendProfile.id:
        raise BadRequest(f"the profile '{profile}' is not available")
    num_frames = params.get("num_frames", gp.GendProfile.num_frames)
    if not isinstance(num_frames, int) or isinstance(num_frames, bool):
        raise BadRequest("params.num_frames must be an integer")
    if not 1 <= num_frames <= MAX_NUM_FRAMES:
        raise BadRequest(f"params.num_frames must be between 1 and {MAX_NUM_FRAMES}")
    segments = _segments(params.get("segments"))
    rank = params.get("person_rank", 0)
    if not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank <= MAX_PERSON_RANK:
        raise BadRequest(f"params.person_rank must be an integer between 0 and {MAX_PERSON_RANK}")
    audio = params.get("audio", False)
    if not isinstance(audio, bool):
        raise BadRequest("params.audio must be true or false")
    track_id, tracks = _track_params(params, rank)
    return ParsedRequest(
        analysis_id,
        [_file_spec(f) for f in files],
        num_frames,
        segments,
        rank,
        audio,
        track_id,
        tracks,
    )


def _track_params(params: dict[str, Any], rank: int) -> tuple[int | None, bool]:
    """``(track_id, tracks)``: a track id implies running the tracker; it excludes a person rank."""
    track_id = params.get("track_id")
    if track_id is not None and (
        not isinstance(track_id, int)
        or isinstance(track_id, bool)
        or not 1 <= track_id <= MAX_TRACK_ID
    ):
        raise BadRequest(f"params.track_id must be an integer between 1 and {MAX_TRACK_ID}")
    tracks = params.get("tracks", False)
    if not isinstance(tracks, bool):
        raise BadRequest("params.tracks must be true or false")
    if track_id is not None and rank != 0:
        raise BadRequest("params.track_id and params.person_rank cannot be used together")
    return track_id, tracks or track_id is not None


def _segments(raw: object) -> list[tuple[float, float]]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_SEGMENTS:
        raise BadRequest(f"params.segments must hold between 1 and {MAX_SEGMENTS} segments")
    out = []
    for seg in raw:
        bounds = _bounds(seg)
        if bounds is None:
            raise BadRequest("every segment needs start_s and end_s, with 0 <= start_s < end_s")
        out.append(bounds)
    return out


def _bounds(seg: object) -> tuple[float, float] | None:
    if not isinstance(seg, dict):
        return None
    fields = cast("dict[str, Any]", seg)
    start, end = fields.get("start_s"), fields.get("end_s")
    for v in (start, end):
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return None
    s, e = float(cast("float", start)), float(cast("float", end))
    return (s, e) if 0 <= s < e else None


def _resolve_input(spec: FileSpec, settings: Settings) -> tuple[Path, str]:
    path = safe_join(settings.root, spec.path)
    if path is None or not path.is_file():
        raise BadRequest("a file of the request is not available")
    if path.stat().st_size > settings.max_file_mb * 1024 * 1024:
        raise BadRequest("a file of the request is larger than the allowed size")
    digest = cs.sha256_file(path)
    if spec.sha256 is not None and spec.sha256 != digest:
        raise BadRequest("a file of the request does not match the hash recorded at ingest")
    return path, digest


def _folder_name(index: int, stem: str) -> str:
    return f"{index:02d}_" + re.sub(r"[^A-Za-z0-9._-]", "_", stem)[:60]


def _output_of(data: dict, role: str) -> str | None:
    return next((o["file"] for o in data["outputs"] if o["role"] == role), None)


def _frame_range(video: Path, seg: tuple[float, float]) -> tuple[int, int]:
    """The frame indices of a segment in seconds, from the video's own frame rate."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if not fps or fps <= 0:
        raise BadRequest("the frame rate of a file is not known, so segments cannot be used")
    return int(seg[0] * fps), max(int(seg[0] * fps), int(seg[1] * fps) - 1)


def process_file(
    parsed: ParsedRequest, index: int, settings: Settings, models: tuple, on_progress=None
) -> list[FileResult]:
    """Make the crops of one file (one crop set per segment); the media is only read."""
    spec = parsed.files[index]
    video, digest = _resolve_input(spec, settings)
    base = (
        settings.root
        / settings.output_subdir
        / parsed.analysis_id
        / _folder_name(index, video.stem)
    )
    media = media_info.probe(video)
    audio = None
    if parsed.audio:
        wav = base / "audio.wav"
        if media_info.extract_wav(video, wav):
            audio = {"file": cs.relative_to_root(wav, settings.root), "sha256": cs.sha256_file(wav)}
    ranges: list[tuple[dict | None, tuple[int, int] | None]] = [(None, None)]
    if parsed.segments:
        ranges = []
        for seg in parsed.segments:
            fr = _frame_range(video, seg)
            ranges.append(
                ({"start_s": seg[0], "end_s": seg[1], "start_frame": fr[0], "end_frame": fr[1]}, fr)
            )
    results = []
    for k, (segment, frame_range) in enumerate(ranges):
        out_dir = base / f"segment_{k:02d}" if segment else base
        req = gc.CropRequest(
            video,
            out_dir,
            settings.root,
            gp.GendProfile(num_frames=parsed.num_frames),
            max_frames=settings.max_frames,
            time_limit_s=settings.time_limit_s,
            frame_range=frame_range,
            person_rank=parsed.person_rank,
            track_id=parsed.track_id,
            tracks=parsed.tracks,
        )
        quality = models[2] if len(models) > 2 else None
        sidecar = gc.extract(req, models[0], models[1], quality, on_progress)
        data = cs.load_json(sidecar)
        faces_file = _output_of(data, "faces")
        results.append(
            FileResult(
                spec,
                digest,
                cs.relative_to_root(sidecar, settings.root),
                [o["file"] for o in data["outputs"] if o["role"] == "crop"],
                data["uuid"],
                cs.sha256_file(sidecar),
                _output_of(data, "quality"),
                faces_file,
                segment,
                _public_tracks(settings.root, faces_file),
                media,
                audio,
            )
        )
    return results


def _public_tracks(root: Path, faces_file: str | None) -> list[dict] | None:
    """The tracks of ``faces.json`` without their boxes (those stay on the volume), or ``None``."""
    if not faces_file:
        return None
    tracks = cs.load_json(root / faces_file).get("tracks")
    if tracks is None:
        return None
    keep = ("track_id", "first_frame", "last_frame", "frames_seen", "best_frame", "crops")
    return [{k: tr[k] for k in keep} for tr in tracks]


def write_analysis(
    parsed: ParsedRequest,
    results: list[FileResult],
    started: str,
    ids: tuple[str, str],
    settings: Settings,
) -> str:
    """Write ``preprocessing_analysis.json``; return its relative path. ``ids``: case, message."""
    data = cs.base_fields("preprocessing_analysis")
    data.update(
        {
            "analysis_id": parsed.analysis_id,
            "case_id": ids[0],
            "message_id": ids[1],
            "inputs": list(
                {
                    r.spec.path: {"file": r.spec.path, "sha256": r.input_sha256} for r in results
                }.values()
            ),
            "profile": gp.GendProfile(num_frames=parsed.num_frames).as_dict(),
            "outputs": [
                {
                    "file": r.crop_set,
                    "sha256": r.crop_set_sha256,
                    "role": "crop_set",
                    "uuid": r.crop_set_uuid,
                }
                for r in results
            ]
            + _audio_outputs(results),
            "timings": {"started_at": started, "finished_at": now_iso()},
        }
    )
    path = (
        settings.root / settings.output_subdir / parsed.analysis_id / "preprocessing_analysis.json"
    )
    cs.write_sidecar(path, data)
    return cs.relative_to_root(path, settings.root)


def _audio_outputs(results: list[FileResult]) -> list[dict]:
    seen, out = set(), []
    for r in results:
        if r.audio and r.audio["file"] not in seen:
            seen.add(r.audio["file"])
            out.append({"file": r.audio["file"], "sha256": r.audio["sha256"], "role": "audio"})
    return out


def response_body(parsed: ParsedRequest, results: list[FileResult], analysis_file: str) -> dict:
    return {
        "analysis_id": parsed.analysis_id,
        "error": False,
        "tool_name": TOOL_NAME,
        "tool_version": cs.TOOL_VERSION,
        "preprocessing_analysis_file_id": analysis_file,
        "analysis_results": [
            {
                "file_path": r.spec.path,
                "reference": r.spec.reference,
                "input_sha256": r.input_sha256,
                "profile": gp.GendProfile.id,
                "frames_file_id": r.crop_set,
                "sidecar_file_ids": [r.crop_set],
                "crop_file_ids": r.crops,
                "quality_file_ids": [r.quality] if r.quality else [],
                "faces_file_id": r.faces,
                "segment": r.segment,
                "tracks": r.tracks,
                "media": r.media,
                "audio_file_id": r.audio["file"] if r.audio else None,
            }
            for r in results
        ],
    }


def error_body(analysis_id: str, message: str) -> dict:
    return {
        "analysis_id": analysis_id,
        "error": True,
        "message": message,
        "tool_name": TOOL_NAME,
        "tool_version": cs.TOOL_VERSION,
    }
