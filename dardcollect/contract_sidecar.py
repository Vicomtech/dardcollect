"""Writers for the sidecars of the provenance contract (``docs/PROVENANCE-CONTRACT.md``).

The batch pipeline's sidecars go through ``fair.add_fair_metadata``. The service-mode artifacts
of the contract (crop sets, preprocessing analyses) carry the extra fields of the contract
(``artifact_type``, ``created_at``, a producer that names the tool, links with ``sha256``). They
are validated against the JSON Schemas of ``contracts/provenance/`` before they are written, and
written to a temporary name and renamed so that nobody reads a half-written file.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path, PurePosixPath

import jsonschema

from dardcollect.fair import JSONLD_CONTEXT
from dardcollect.provenance import now_iso
from dardcollect.reproducibility import producer_block

CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "contracts" / "provenance"
TOOL_NAME = "dardcollect"
TOOL_VERSION = "0.1.0"  # pyproject.toml `version`; tests/test_contract_sidecar.py keeps them equal
SCHEMA_VERSION = "1.0"


class ContractError(ValueError):
    """A sidecar does not satisfy its contract schema, or a path leaves the provenance root."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def relative_to_root(path: Path, root: Path) -> str:
    """``path`` as a POSIX path relative to ``root``; refuses anything outside it."""
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ContractError(f"'{path.name}' is not inside the provenance root") from exc
    return PurePosixPath(*rel.parts).as_posix()


def base_fields(artifact_type: str) -> dict:
    """The fields every artifact of the contract carries (a fresh v4 uuid each call)."""
    return {
        "@context": JSONLD_CONTEXT,
        "uuid": str(uuid.uuid4()),
        "schema_version": SCHEMA_VERSION,
        "artifact_type": artifact_type,
        "created_at": now_iso(),
        "producer": {**producer_block(), "tool_name": TOOL_NAME, "tool_version": TOOL_VERSION},
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_schema(artifact_type: str) -> dict:
    return load_json(CONTRACTS_DIR / f"{artifact_type}.schema.json")


def write_sidecar(path: Path, data: dict) -> None:
    """Validate ``data`` against the schema of its ``artifact_type`` and write it atomically."""
    schema = load_schema(data["artifact_type"])
    errors = sorted(jsonschema.Draft7Validator(schema).iter_errors(data), key=lambda e: str(e.path))
    if errors:
        where = "/".join(str(p) for p in errors[0].absolute_path) or "(root)"
        raise ContractError(
            f"{data['artifact_type']} sidecar is invalid at {where}: {errors[0].message[:160]}"
        )
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
