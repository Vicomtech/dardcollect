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
from dardcollect.provenance import now_iso
from dardcollect.service.settings import TOOL_NAME, Settings
from dardcollect.trace_verify import safe_join

MAX_FILES = 8
MAX_PATH_LENGTH = 512
MAX_NUM_FRAMES = 128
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
    return ParsedRequest(analysis_id, [_file_spec(f) for f in files], num_frames)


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


def process_file(
    parsed: ParsedRequest, index: int, settings: Settings, models: tuple
) -> FileResult:
    """Make the crops of one file of the request; the media is only read."""
    spec = parsed.files[index]
    video, digest = _resolve_input(spec, settings)
    out_dir = (
        settings.root
        / settings.output_subdir
        / parsed.analysis_id
        / _folder_name(index, video.stem)
    )
    profile = gp.GendProfile(num_frames=parsed.num_frames)
    req = gc.CropRequest(
        video,
        out_dir,
        settings.root,
        profile,
        max_frames=settings.max_frames,
        time_limit_s=settings.time_limit_s,
    )
    sidecar = gc.extract(req, *models)
    data = cs.load_json(sidecar)
    crops = [o["file"] for o in data["outputs"] if o["role"] == "crop"]
    quality = next((o["file"] for o in data["outputs"] if o["role"] == "quality"), None)
    faces = next((o["file"] for o in data["outputs"] if o["role"] == "faces"), None)
    return FileResult(
        spec,
        digest,
        cs.relative_to_root(sidecar, settings.root),
        crops,
        data["uuid"],
        cs.sha256_file(sidecar),
        quality,
        faces,
    )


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
            "inputs": [{"file": r.spec.path, "sha256": r.input_sha256} for r in results],
            "profile": gp.GendProfile(num_frames=parsed.num_frames).as_dict(),
            "outputs": [
                {
                    "file": r.crop_set,
                    "sha256": r.crop_set_sha256,
                    "role": "crop_set",
                    "uuid": r.crop_set_uuid,
                }
                for r in results
            ],
            "timings": {"started_at": started, "finished_at": now_iso()},
        }
    )
    path = (
        settings.root / settings.output_subdir / parsed.analysis_id / "preprocessing_analysis.json"
    )
    cs.write_sidecar(path, data)
    return cs.relative_to_root(path, settings.root)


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
