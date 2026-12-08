"""The provenance contract (docs/PROVENANCE-CONTRACT.md): schemas, definitions, trace verifier.

The chain is built synthetically here, once per test, because the detector and ForenFake layers
do not exist in this repository. Each repository runs the same verifier on its own boundary
against hashed copies.
"""

import hashlib
import json
import shutil
import uuid
from pathlib import Path

import jsonschema
import pytest

from dardcollect import trace_verify as tv

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts" / "provenance"
LAYERS = (
    "preprocessing_analysis",
    "detection_analysis",
    "forensic_analysis",
    "face_crop_set",
    "face_quality",
)
NOW = "2026-12-07T10:00:00+00:00"


def _schemas() -> dict[str, dict]:
    return {n: json.loads((CONTRACTS / f"{n}.schema.json").read_text()) for n in LAYERS}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _w(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _producer(name: str) -> dict:
    return {"tool_name": name, "tool_version": "0.0.1", "commit": "abc1234"}


def _base(kind: str, name: str) -> dict:
    return {
        "uuid": str(uuid.uuid4()),
        "schema_version": "1.0",
        "artifact_type": kind,
        "created_at": NOW,
        "producer": _producer(name),
    }


def build_chain(root: Path) -> dict[str, Path]:
    """media -> crops -> preprocessing_analysis -> detection_analysis -> forensic_analysis."""
    media = root / "media" / "case.mp4"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"evidence")
    crops = []
    for i in range(2):
        crop = root / "crops" / f"c{i}.png"
        crop.parent.mkdir(exist_ok=True)
        crop.write_bytes(b"crop%d" % i)
        side = {"uuid": str(uuid.uuid4()), "schema_version": "1.0"}
        _w(crop.with_suffix(".json"), side)
        crops.append((crop, side))
    pre = {
        **_base("preprocessing_analysis", "dardcollect"),
        "inputs": [{"file": "media/case.mp4", "sha256": _sha(media)}],
        "profile": {"id": "gend"},
        "outputs": [
            {
                "file": c.relative_to(root).as_posix(),
                "sha256": _sha(c),
                "role": "crop",
                "uuid": s["uuid"],
            }
            for c, s in crops
        ],
        "timings": {"started_at": NOW, "finished_at": NOW},
    }
    pre_path = root / "analysis" / "preprocessing_analysis.json"
    _w(pre_path, pre)
    emb = root / "out" / "embeddings.npz"
    emb.parent.mkdir()
    emb.write_bytes(b"embeddings")
    det = {
        **_base("detection_analysis", "deepfake-detector"),
        "parents": [
            {"uuid": s["uuid"], "file": c.relative_to(root).as_posix(), "sha256": _sha(c)}
            for c, s in crops
        ],
        "outputs": [{"file": "out/embeddings.npz", "sha256": _sha(emb), "role": "embeddings"}],
        "model": {
            "backbone": "clip",
            "weights_sha256": "a" * 64,
            "precision": "bf16-mixed",
            "embedding_dim": 1024,
        },
        "configuration_sha256": "b" * 64,
        "profile": {"expected": "gend", "seen": ["gend"]},
    }
    det_path = root / "out" / "detection_analysis.json"
    _w(det_path, det)
    system = root / "systems" / "manifest.json"
    _w(system, {"uuid": str(uuid.uuid4()), "schema_version": "1.0"})
    forensic = {
        **_base("forensic_analysis", "forenfake"),
        "parent_detection": {
            "uuid": det["uuid"],
            "file": "out/detection_analysis.json",
            "sha256": _sha(det_path),
        },
        "parent_system": {
            "uuid": json.loads(system.read_text())["uuid"],
            "file": "systems/manifest.json",
            "sha256": _sha(system),
        },
        "result": {"status": "answered", "lr_log10": 1.2},
    }
    f_path = root / "out" / "forensic_analysis.json"
    _w(f_path, forensic)
    return {
        "pre": pre_path,
        "det": det_path,
        "forensic": f_path,
        "crop": crops[0][0],
        "emb": emb,
        "system": system,
    }


@pytest.fixture
def chain(tmp_path):
    return tmp_path, build_chain(tmp_path)


def test_the_base_definitions_are_copied_verbatim_in_every_layer():
    base = json.loads((CONTRACTS / "provenance_base.schema.json").read_text())["$defs"]
    for name, schema in _schemas().items():
        assert schema["$defs"] == base, f"{name} drifted from the base definitions"


def test_every_schema_is_a_valid_draft7_schema():
    for name in (*LAYERS, "provenance_base"):
        jsonschema.Draft7Validator.check_schema(
            json.loads((CONTRACTS / f"{name}.schema.json").read_text())
        )


def test_a_whole_chain_verifies_at_every_boundary(chain):
    root, p = chain
    schemas = _schemas()
    for key, reaches in (("pre", 1), ("det", 3), ("forensic", 5)):
        report = tv.verify(p[key], root, schemas)
        assert report.ok, [str(x) for x in report.problems]
        assert len(report.sidecars) >= reaches
    # the forensic answer reaches the detection analysis, the crops and the system manifest
    names = tv.verify(p["forensic"], root, schemas).sidecars
    assert {
        "out/detection_analysis.json",
        "crops/c0.json",
        "crops/c1.json",
        "systems/manifest.json",
    } <= set(names)


def test_a_changed_crop_fails_naming_the_link(chain):
    root, p = chain
    p["crop"].write_bytes(b"tampered")
    report = tv.verify(p["det"], root)
    (problem,) = report.problems
    assert problem.kind == tv.HASH_MISMATCH and problem.link == "parents[0]"
    assert problem.sidecar == "out/detection_analysis.json" and "crops/c0.png" in problem.detail
    # the layer above sees it too, through the detection analysis (whose own file is intact)
    assert tv.verify(p["forensic"], root).kinds() == {tv.HASH_MISMATCH}


def test_a_changed_embedding_file_fails_naming_the_output(chain):
    root, p = chain
    p["emb"].write_bytes(b"other")
    (problem,) = tv.verify(p["det"], root).problems
    assert problem.kind == tv.HASH_MISMATCH and problem.link == "outputs[0]"


def test_a_changed_detection_analysis_breaks_the_forensic_link(chain):
    root, p = chain
    data = json.loads(p["det"].read_text())
    data["model"]["precision"] = "fp32"
    p["det"].write_text(json.dumps(data))
    (problem,) = tv.verify(p["forensic"], root).problems
    assert problem.kind == tv.HASH_MISMATCH and problem.link == "parent_detection"


def test_a_missing_parent_sidecar_is_named(chain):
    root, p = chain
    p["crop"].with_suffix(".json").unlink()
    (problem,) = tv.verify(p["det"], root).problems
    assert problem.kind == tv.MISSING_SIDECAR and problem.link == "parents[0]"


def test_a_missing_parent_file_is_named(chain):
    root, p = chain
    p["crop"].unlink()
    (problem,) = tv.verify(p["det"], root).problems
    assert problem.kind == tv.MISSING_FILE


def test_a_sidecar_with_another_uuid_is_named(chain):
    root, p = chain
    side = p["crop"].with_suffix(".json")
    side.write_text(json.dumps({"uuid": str(uuid.uuid4()), "schema_version": "1.0"}))
    (problem,) = tv.verify(p["det"], root).problems
    assert problem.kind == tv.UUID_MISMATCH


def test_a_link_without_a_hash_is_not_verifiable(chain):
    root, p = chain
    data = json.loads(p["det"].read_text())
    del data["parents"][0]["sha256"]
    p["det"].write_text(json.dumps(data))
    assert tv.verify(p["det"], root).kinds() == {tv.MISSING_SHA256}


@pytest.mark.parametrize(
    "bad", ["/etc/passwd", "../outside.txt", "crops\\c0.png", "C:/x.png", "", None, "a\x00b"]
)
def test_paths_that_escape_or_are_not_relative_are_refused(chain, bad):
    root, p = chain
    data = json.loads(p["det"].read_text())
    data["parents"][0]["file"] = bad
    p["det"].write_text(json.dumps(data))
    assert tv.verify(p["det"], root).kinds() == {tv.BAD_PATH}


def test_a_bare_file_name_that_matches_nothing_is_a_bare_link_never_verified(chain):
    root, p = chain
    data = json.loads(p["det"].read_text())
    data["parents"][0]["file"] = "nowhere.png"
    p["det"].write_text(json.dumps(data))
    report = tv.verify(p["det"], root)
    assert report.kinds() == {tv.BARE_LINK} and not report.ok


def test_a_bare_file_name_is_resolved_beside_the_sidecar_or_when_unique_under_the_root(chain):
    root, p = chain
    data = json.loads(p["det"].read_text())
    data["parents"][0]["file"] = (
        "c0.png"  # the batch pipeline links by name; the hash makes it verifiable
    )
    p["det"].write_text(json.dumps(data))
    assert tv.verify(p["det"], root).ok
    p["crop"].write_bytes(b"tampered")
    assert tv.verify(p["det"], root).kinds() == {tv.HASH_MISMATCH}


def test_a_bare_file_name_matching_several_files_is_ambiguous_never_guessed(chain):
    root, p = chain
    (root / "other").mkdir()
    (root / "other" / "c0.png").write_bytes(b"crop0")
    data = json.loads(p["det"].read_text())
    data["parents"][0]["file"] = "c0.png"
    p["det"].write_text(json.dumps(data))
    assert tv.verify(p["det"], root).kinds() == {tv.AMBIGUOUS_LINK}


def test_a_schema_violation_is_reported_with_its_place(chain):
    root, p = chain
    data = json.loads(p["det"].read_text())
    data["model"]["embedding_dim"] = 0
    p["det"].write_text(json.dumps(data))
    problems = tv.verify(p["det"], root, _schemas()).problems
    assert {x.kind for x in problems} == {tv.SCHEMA_INVALID} and any(
        "model/embedding_dim" in x.link for x in problems
    )


def test_a_bad_uuid_and_unreadable_sidecar_are_reported(tmp_path):
    _w(tmp_path / "a.json", {"uuid": "not-a-uuid"})
    assert tv.verify(tmp_path / "a.json", tmp_path).kinds() == {tv.BAD_UUID}
    (tmp_path / "b.json").write_text("{broken")
    assert tv.verify(tmp_path / "b.json", tmp_path).kinds() == {tv.UNREADABLE}


def test_a_link_cycle_terminates(tmp_path):
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    fa, fb = tmp_path / "a.json", tmp_path / "b.json"
    _w(fa, {"uuid": a, "parent_x": {"uuid": b, "file": "b.json", "sha256": "0" * 64}})
    _w(fb, {"uuid": b, "parent_x": {"uuid": a, "file": "a.json", "sha256": "0" * 64}})
    # the hashes cannot match (each names the other's hash): the walk stops with a problem
    assert tv.verify(fa, tmp_path).kinds() == {tv.HASH_MISMATCH}


def test_the_source_evidence_file_is_hash_checked(chain):
    root, p = chain
    (root / "media" / "case.mp4").write_bytes(b"replaced evidence")
    (problem,) = tv.verify(p["pre"], root).problems
    assert problem.kind == tv.HASH_MISMATCH and problem.link == "inputs[0]"


def test_the_verifier_is_a_single_standard_library_file():
    text = (ROOT / "dardcollect" / "trace_verify.py").read_text()
    imports = {
        ln.split()[1].split(".")[0]
        for ln in text.splitlines()
        if ln.startswith(("import ", "from "))
    }
    assert imports <= {
        "__future__",
        "hashlib",
        "json",
        "re",
        "collections",
        "dataclasses",
        "pathlib",
        "typing",
    }


@pytest.mark.skipif(
    not (ROOT / "DARD_test" / "video_face_crops").exists(), reason="needs the fixture outputs"
)
def test_the_real_batch_outputs_trace_from_the_quality_annotation_down_to_the_clip(tmp_path):
    """Written by the fixture pipeline (objective gate): quality, crop, clip; every hash checked."""
    root = ROOT / "DARD_test"
    quality = next(root.rglob("*_face_*.ofiq_attr.json"), None)
    if quality is None:
        pytest.skip("no quality sidecar in the fixture outputs")
    report = tv.verify(quality.relative_to(root).as_posix(), root)
    assert report.ok, [str(p) for p in report.problems]
    assert report.verified_links >= 2 and len(report.sidecars) >= 3
    # a changed parent is named: copy the chain, edit the crop sidecar, verify again
    work = tmp_path / "DARD"
    shutil.copytree(
        root / quality.parent.relative_to(root), work / quality.parent.relative_to(root)
    )
    shutil.copytree(root / "extracted_person_clips", work / "extracted_person_clips")
    crop_json = work / quality.parent.relative_to(root) / quality.name.replace(".ofiq_attr", "")
    crop_json.write_text(crop_json.read_text() + " ")
    broken = tv.verify((work / quality.relative_to(root)).relative_to(work).as_posix(), work)
    assert tv.HASH_MISMATCH in broken.kinds()


def test_the_command_line_reports_ok_and_broken(chain, capsys):
    root, p = chain
    assert tv.main([str(p["forensic"]), str(root), "--schemas", str(CONTRACTS)]) == 0
    assert "OK" in capsys.readouterr().out
    p["crop"].write_bytes(b"tampered")
    assert tv.main([str(p["forensic"]), str(root)]) == 1
    out = capsys.readouterr().out
    assert "hash_mismatch" in out and "crops/c0.png" in out


def test_an_output_with_a_uuid_is_followed_like_a_parent(chain):
    root, p = chain
    report = tv.verify(p["pre"], root)
    assert report.ok and {"crops/c0.json", "crops/c1.json"} <= set(report.sidecars)
    p["crop"].with_suffix(".json").write_text(json.dumps({"uuid": str(uuid.uuid4())}))
    (problem,) = tv.verify(p["pre"], root).problems
    assert problem.kind == tv.UUID_MISMATCH and problem.link == "outputs[0]"


def test_the_shared_jsonld_context_file_equals_the_one_the_batch_writes():
    from dardcollect.fair import JSONLD_CONTEXT

    shared = json.loads((CONTRACTS / "jsonld_context.json").read_text())
    assert shared == {"@context": JSONLD_CONTEXT}  # the detector and ForenFake keep hashed copies
