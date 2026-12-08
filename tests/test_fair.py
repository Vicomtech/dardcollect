"""Unit tests for `dardcollect.fair` — FAIR metadata + JSON Schema validation.

Pure CPU tests: no GPU, no models, no network. They exercise the in-process
provenance helpers (`generate_uuid`, `add_fair_metadata`, `reorganize_for_fair`)
and the JSON Schema loading/validation against the ratified sidecar schemas in
`schemas/`.

Note: importing `dardcollect.fair` triggers `dardcollect/__init__.py`, which
preloads NVIDIA libs (a no-op on CPU-only installs) and imports the heavy
detection/audio submodules. Collection is therefore ~a few seconds, but the
tests themselves are CPU-only and deterministic.
"""

import copy

import jsonschema
import pytest

from dardcollect.fair import (
    SCHEMA_VERSIONS,
    Provenance,
    add_fair_metadata,
    generate_uuid,
    load_schema,
    reorganize_for_fair,
    validate_against_schema,
)

UUID_V4_PATTERN = "^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"

ALL_SCHEMA_TYPES = [
    "person_clip",
    "face_crop",
    "quality_annotation",
    "transcription",
    "document",
]


# ── generate_uuid ─────────────────────────────────────────────────────────────


def test_generate_uuid_matches_v4_pattern():
    import re

    assert re.match(UUID_V4_PATTERN, generate_uuid()) is not None


def test_generate_uuid_is_unique():
    assert generate_uuid() != generate_uuid()


def test_generate_uuid_is_version_4():
    # 14th char is the version nibble; v4 → '4'.
    assert generate_uuid()[14] == "4"


# ── add_fair_metadata ──────────────────────────────────────────────────────────


def test_add_fair_metadata_injects_uuid_and_schema_version():
    data = add_fair_metadata({}, schema_type="person_clip")
    assert "uuid" in data
    assert data["schema_version"] == SCHEMA_VERSIONS["person_clip"] == "1.0"


def test_add_fair_metadata_preserves_existing_uuid():
    data = add_fair_metadata({"uuid": "preset-uuid"}, schema_type="person_clip")
    assert data["uuid"] == "preset-uuid"


def test_add_fair_metadata_unknown_schema_type_defaults_to_1_0():
    data = add_fair_metadata({}, schema_type="not_a_real_type")
    assert data["schema_version"] == "1.0"


def test_add_fair_metadata_face_crop_links_parent_clip():
    data = add_fair_metadata(
        {},
        schema_type="face_crop",
        provenance=Provenance(parent_uuid="clip-uuid", parent_file="clip.mp4"),
    )
    assert data["parent_clip"] == {"uuid": "clip-uuid", "file": "clip.mp4"}


def test_add_fair_metadata_quality_links_parent_crop():
    data = add_fair_metadata(
        {},
        schema_type="quality_annotation",
        provenance=Provenance(parent_uuid="crop-uuid", parent_file="crop.mp4"),
    )
    assert data["parent_crop"] == {"uuid": "crop-uuid", "file": "crop.mp4"}


def test_add_fair_metadata_transcription_links_parent_clip():
    data = add_fair_metadata(
        {},
        schema_type="transcription",
        provenance=Provenance(parent_uuid="clip-uuid", parent_file="clip.mp4"),
    )
    assert data["parent_clip"] == {"uuid": "clip-uuid", "file": "clip.mp4"}


def test_add_fair_metadata_no_parent_when_none_given():
    data = add_fair_metadata({}, schema_type="face_crop")
    assert "parent_clip" not in data
    assert "parent_crop" not in data


def test_add_fair_metadata_source_and_license_from_archive_org():
    data = add_fair_metadata(
        {},
        schema_type="person_clip",
        provenance=Provenance(
            archive_org_id="titanic_1912",
            archive_org_url="https://archive.org/details/titanic_1912",
        ),
    )
    assert data["source"]["archive_org_id"] == "titanic_1912"
    assert data["source"]["archive_org_url"] == "https://archive.org/details/titanic_1912"
    assert data["source"]["license"] == "public-domain"


def test_add_fair_metadata_returns_same_dict_object():
    data = {}
    assert add_fair_metadata(data, schema_type="person_clip") is data


# ── JSON-LD @context (Dublin Core + PROV-O) ───────────────────────────────────


def test_add_fair_metadata_injects_jsonld_context():
    data = add_fair_metadata({}, schema_type="person_clip")
    ctx = data["@context"]
    assert ctx["dct"] == "http://purl.org/dc/terms/"
    assert ctx["prov"] == "http://www.w3.org/ns/prov#"
    assert ctx["uuid"] == "dct:identifier"
    assert ctx["parent_clip"] == "prov:wasDerivedFrom"
    # No fabricated namespaces: every IRI in the context must resolve to a
    # real vocabulary (dct:, prov:) — @vocab is deliberately absent.
    assert "@vocab" not in ctx
    for val in ctx.values():
        if val.startswith("http"):
            assert val.startswith(("http://purl.org/", "http://www.w3.org/"))


def test_add_fair_metadata_preserves_existing_context():
    own = {"@context": {"dct": "http://purl.org/dc/terms/"}}
    data = add_fair_metadata(dict(own), schema_type="person_clip")
    assert data["@context"] == own["@context"]


def test_sidecar_with_context_is_valid_jsonld():
    # A sidecar enriched by add_fair_metadata must carry the shared context so
    # consumers can lift fields to Dublin Core / PROV-O terms without any
    # transformation.
    data = add_fair_metadata(
        {
            "uuid": generate_uuid(),
            "title": "Finger Man (1955)",
            "creator": "Leo McCarey",
        },
        schema_type="person_clip",
        provenance=Provenance(
            parent_uuid=generate_uuid(),
            parent_file="clip.mp4",
            archive_org_id="finger_man_1955",
            archive_org_url="https://archive.org/details/finger_man_1955",
        ),
    )
    assert data["@context"]["title"] == "dct:title"
    assert data["@context"]["creator"] == "dct:creator"
    assert data["@context"]["license"] == "dct:license"
    assert data["title"] == "Finger Man (1955)"
    assert data["creator"] == "Leo McCarey"


def test_reorganize_for_fair_puts_context_first():
    data = add_fair_metadata({"payload_field": 1}, schema_type="person_clip")
    result = reorganize_for_fair(data)
    assert next(iter(result.keys())) == "@context"


def test_dc_terms_survive_schema_validation():
    # title/creator must not break the ratified sidecar schemas: every schema is
    # closed (additionalProperties: false) and whitelists the DC/PROV-O surface
    # (title, creator, source, @context).
    data = add_fair_metadata(
        {
            "uuid": generate_uuid(),
            "title": "t",
            "creator": "c",
            "source_video": "v.mp4",
            "start_frame": 0,
            "end_frame": 90,
            "duration_seconds": 3.0,
        },
        schema_type="person_clip",
    )
    assert validate_against_schema(data, "person_clip") is True


# ── reorganize_for_fair ───────────────────────────────────────────────────────
# NOTE: reorganize_for_fair pops keys from its input (its docstring claims
# non-mutation, but the implementation mutates). Tests pass a copy so the
# ordering/completeness contract is checked independently of that divergence.


def test_reorganize_for_fair_puts_fair_fields_first():
    data = {
        "uuid": "u",
        "schema_version": "1.0",
        "source": {"archive_org_id": "x"},
        "parent_clip": {"uuid": "p"},
        "payload_field": 1,
    }
    result = reorganize_for_fair(dict(data))
    keys = list(result.keys())
    assert keys[:4] == ["uuid", "schema_version", "source", "parent_clip"]
    assert keys[-1] == "payload_field"


def test_reorganize_for_fair_preserves_all_keys():
    data = {"uuid": "u", "schema_version": "1.0", "foo": 1, "bar": 2}
    result = reorganize_for_fair(dict(data))
    assert set(result.keys()) == {"uuid", "schema_version", "foo", "bar"}


def test_reorganize_for_fair_no_fair_fields_passes_through():
    data = {"foo": 1, "bar": 2}
    result = reorganize_for_fair(copy.deepcopy(data))
    assert result == {"foo": 1, "bar": 2}


# ── load_schema / validate_against_schema ─────────────────────────────────────


@pytest.mark.parametrize("schema_type", ALL_SCHEMA_TYPES)
def test_load_schema_returns_dict_for_each_type(schema_type):
    schema = load_schema(schema_type)
    assert isinstance(schema, dict)
    assert schema.get("type") == "object"


def test_load_schema_missing_type_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_schema("does_not_exist")


def test_validate_against_schema_accepts_valid_person_clip():
    data = {
        "uuid": generate_uuid(),
        "schema_version": "1.0",
        "source_video": "videos/fingerDance1956.mp4",
        "start_frame": 0,
        "end_frame": 90,
        "duration_seconds": 3.0,
    }
    assert validate_against_schema(data, "person_clip") is True


def test_validate_against_schema_accepts_valid_face_crop():
    data = {
        "uuid": generate_uuid(),
        "schema_version": "1.1",
        "parent_clip": {"uuid": generate_uuid(), "file": "clip.mp4", "sha256": "a" * 64},
        "source_video": "clip.mp4",
        "track_id": 0,
        "duration_seconds": 2.5,
        "frame_data": {
            "0": [
                {
                    "source_frame_index": 0,
                    "render_quad_source": [[0, 0], [616, 0], [616, 616], [0, 616]],
                }
            ]
        },
    }
    assert validate_against_schema(data, "face_crop") is True


def test_validate_against_schema_rejects_missing_required_field():
    # start_frame / end_frame / duration_seconds are required for person_clip.
    data = {"uuid": generate_uuid(), "schema_version": "1.0", "source_video": "v.mp4"}
    with pytest.raises(jsonschema.ValidationError):
        validate_against_schema(data, "person_clip")


def test_validate_against_schema_rejects_bad_uuid_pattern():
    data = {
        "uuid": "not-a-uuid",
        "schema_version": "1.0",
        "source_video": "v.mp4",
        "start_frame": 0,
        "end_frame": 1,
        "duration_seconds": 0.0,
    }
    with pytest.raises(jsonschema.ValidationError):
        validate_against_schema(data, "person_clip")


def test_load_schema_returns_image_detection_schema():
    schema = load_schema("image_detection")
    assert isinstance(schema, dict)
    assert schema.get("type") == "object"
    assert "detections" in schema["required"]


def test_validate_against_schema_accepts_valid_image_detection():
    data = {
        "uuid": generate_uuid(),
        "schema_version": "1.0",
        "image_path": "photo.JPG",
        "image_size": {"width": 1024, "height": 768},
        "num_persons": 1,
        "detections": [
            {
                "person_idx": 0,
                "bbox_tlbr": [120, 80, 540, 720],
                "bbox_confidence": 0.83,
                "keypoints": [[333.4, 327.9], [340.1, 330.0]],
                "keypoint_scores": [2.57, 2.41],
                "face_visible": True,
                "frontal_face": True,
            }
        ],
        "detector": {"name": "yolox-tiny", "confidence_threshold": 0.5},
    }
    assert validate_against_schema(data, "image_detection") is True


def test_validate_against_schema_rejects_image_detection_missing_detections():
    data = {"uuid": generate_uuid(), "schema_version": "1.0", "image_path": "p.JPG"}
    with pytest.raises(jsonschema.ValidationError):
        validate_against_schema(data, "image_detection")


def test_load_schema_returns_quality_annotation_schema():
    schema = load_schema("quality_annotation")
    assert isinstance(schema, dict)
    assert schema.get("type") == "object"
    assert "parent_crop" in schema["required"]


def test_validate_against_schema_accepts_valid_quality_annotation():
    # Mirrors the ofiq_data structure written by annotate_face_quality.py
    # (add_fair_metadata adds uuid/schema_version/parent_crop; the stage adds
    # annotator/annotated_at + the OFIQ aggregates).
    data = {
        "uuid": generate_uuid(),
        "schema_version": "1.1",
        "parent_crop": {"uuid": generate_uuid(), "file": "clip_face_0.jpg", "sha256": "a" * 64},
        "annotator": "pipeline/annotate_face_quality.py",
        "annotated_at": "2026-07-10T20:50:00+00:00",
        "face_crop_video": "clip_face_0.jpg",
        "face_crop_json": "clip_face_0.json",
        "source_video": "clip.mp4",
        "frame_stride": 5,
        "max_frames_sampled": 30,
        "frame_data": [{"frame_index": 0, "unified_score": 0.5}],
        "unified_score": {"min": 0.4, "max": 0.6, "mean": 0.5, "p10": 0.4, "p50": 0.5, "p90": 0.6},
        "sharpness": {"min": 0.1, "max": 0.2, "mean": 0.15, "p10": 0.1, "p50": 0.15, "p90": 0.2},
    }
    assert validate_against_schema(data, "quality_annotation") is True


def test_validate_against_schema_rejects_quality_annotation_bad_annotator():
    data = {
        "uuid": generate_uuid(),
        "schema_version": "1.1",
        "parent_crop": {"uuid": generate_uuid(), "file": "c.jpg", "sha256": "a" * 64},
        "annotator": "some-other-script.py",  # not in the enum
        "annotated_at": "2026-07-10T20:50:00+00:00",
    }
    with pytest.raises(jsonschema.ValidationError):
        validate_against_schema(data, "quality_annotation")


def test_schema_versions_match_schema_enums():
    """The code constant and each schema's `schema_version` enum cannot drift."""
    from dardcollect.fair import SCHEMA_VERSIONS, load_schema

    for schema_type, version in SCHEMA_VERSIONS.items():
        enum = load_schema(schema_type)["properties"]["schema_version"]["enum"]
        assert enum == [version], f"{schema_type}: schema enum {enum} != SCHEMA_VERSIONS {version}"


def test_frame_sidecar_schema_requires_the_parent_clip():
    frame = {
        "uuid": generate_uuid(),
        "schema_version": "1.1",
        "frame_number": 0,
        "detections": [],
        "parent_clip": {"uuid": generate_uuid(), "file": "clip.json", "sha256": "a" * 64},
    }
    assert validate_against_schema(frame, "frame") is True
    del frame["parent_clip"]
    with pytest.raises(jsonschema.ValidationError):
        validate_against_schema(frame, "frame")


def test_magface_cache_schema_requires_unified_score():
    cache = {
        "face_crop_video": "c.mp4",
        "annotated_at": "2026-10-13T10:00:00+00:00",
        "annotator": "pipeline/filter_face_crops_by_quality.py",
        "unified_score": {
            "frame_scores": [1.0, 2.0],
            "min": 1.0,
            "max": 2.0,
            "mean": 1.5,
            "p10": 1.1,
            "p50": 1.5,
            "p90": 1.9,
            "num_frames": 2,
        },
    }
    assert validate_against_schema(cache, "magface") is True
    del cache["unified_score"]
    with pytest.raises(jsonschema.ValidationError):
        validate_against_schema(cache, "magface")


def test_a_parent_link_carries_the_sha256_of_the_parent_file(tmp_path):
    parent = tmp_path / "clip.mp4"
    parent.write_bytes(b"the parent")
    data = add_fair_metadata(
        {"frame_number": 0, "detections": []},
        schema_type="frame",
        provenance=Provenance(
            parent_uuid=generate_uuid(), parent_file="clip.mp4", parent_path=parent
        ),
    )
    import hashlib

    assert data["parent_clip"]["sha256"] == hashlib.sha256(b"the parent").hexdigest()
    assert data["schema_version"] == "1.1" and validate_against_schema(data, "frame") is True


def test_a_parent_that_cannot_be_read_fails_loudly_never_a_link_without_hash(tmp_path):
    with pytest.raises(FileNotFoundError):
        add_fair_metadata(
            {"frame_number": 0, "detections": []},
            schema_type="frame",
            provenance=Provenance(
                parent_uuid=generate_uuid(),
                parent_file="gone.mp4",
                parent_path=tmp_path / "gone.mp4",
            ),
        )


def test_a_link_without_the_hash_is_refused_by_the_schema():
    data = {
        "uuid": generate_uuid(),
        "schema_version": "1.1",
        "frame_number": 0,
        "detections": [],
        "parent_clip": {"uuid": generate_uuid(), "file": "clip.json"},
    }
    with pytest.raises(jsonschema.ValidationError):
        validate_against_schema(data, "frame")
