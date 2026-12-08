"""Trace verifier for the provenance contract (``docs/PROVENANCE-CONTRACT.md``).

Given one sidecar and the root folder that its links are relative to, walk the chain of links
and report every broken one by name. Standard library only, one file, so that the detector and
ForenFake can keep a hashed copy of it next to their own tests (the contract is owned here, each
repository checks its own boundary in its own CI).

Command line: ``python -m dardcollect.trace_verify <sidecar> <root> [--schemas <folder>]``.

What is checked, for every sidecar reached:

- it is JSON with a valid v4 ``uuid``;
- every ``parent_*`` object, every entry of ``parents`` and every entry of ``outputs`` names a
  file that exists under ``root`` (relative POSIX paths only, no ``..``, no absolute paths) and
  whose SHA-256 equals the recorded one;
- the sidecar of a parent (the file itself when it is ``.json``, else
  ``<file without suffix>.json``) carries the uuid recorded in the link, and is walked in turn;
- ``source`` links (evidence files with no sidecar) and outputs without a ``uuid`` are checked for
  file and hash only; an output with a ``uuid`` is an artifact with its own sidecar and is followed;
- optionally, every sidecar validates against the JSON Schema of its ``artifact_type``.

A link without ``sha256`` is a failure (``missing_sha256``): a link must be verifiable, not only
followable. Sidecars written before the contract existed carry links with a bare file name and no
hash; they are reported as ``bare_link`` and never counted as verified.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

UUID_V4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
MAX_DEPTH = 32
MAX_SIDECAR_BYTES = 50 * 1024 * 1024

# Failure kinds, stable strings so tests and logs can match them.
MISSING_FILE = "missing_file"
HASH_MISMATCH = "hash_mismatch"
MISSING_SHA256 = "missing_sha256"
UUID_MISMATCH = "uuid_mismatch"
MISSING_SIDECAR = "missing_sidecar"
UNREADABLE = "unreadable_sidecar"
BAD_PATH = "bad_path"
BAD_UUID = "bad_uuid"
BARE_LINK = "bare_link"
AMBIGUOUS_LINK = "ambiguous_link"
SCHEMA_INVALID = "schema_invalid"
TOO_DEEP = "too_deep"


@dataclass(frozen=True)
class Problem:
    kind: str
    sidecar: str  # root-relative path of the sidecar that holds the link
    link: str  # name of the link inside it, for example ``parents[2]``
    detail: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.link} of {self.sidecar}: {self.detail}"


@dataclass
class TraceReport:
    sidecars: list[str] = field(default_factory=list)  # every sidecar reached, root-relative
    verified_links: int = 0
    problems: list[Problem] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def kinds(self) -> set[str]:
        return {p.kind for p in self.problems}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def safe_join(root: Path, relative: object) -> Path | None:
    """``root / relative`` if it is a plain relative POSIX path that stays inside ``root``."""
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or ":" in relative
        or "\x00" in relative
    ):
        return None
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts:
        return None
    resolved = (root / Path(*pure.parts)).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        return None
    return resolved


def sidecar_for(file: Path) -> Path:
    """The sidecar that describes ``file``: itself if JSON, else ``<stem>.json`` beside it."""
    return file if file.suffix == ".json" else file.with_suffix(".json")


def _iter_links(data: Mapping[str, Any]):
    """Yield ``(name, link, kind)`` per link of a sidecar; kind is parent, source or output."""
    for key, value in data.items():
        if key.startswith("parent_") and isinstance(value, dict):
            yield key, value, "parent"
    for i, value in enumerate(data.get("parents") or []):
        yield f"parents[{i}]", value, "parent"
    for key in ("source_file", "input"):
        if isinstance(data.get(key), dict):
            yield key, data[key], "source"
    for i, value in enumerate(data.get("inputs") or []):
        yield f"inputs[{i}]", value, "source"
    for i, value in enumerate(data.get("outputs") or []):
        yield f"outputs[{i}]", value, "output"


class _Walker:
    def __init__(self, root: Path, schemas: Mapping[str, dict] | None):
        self.root = root.resolve()
        self.schemas = schemas or {}
        self.report = TraceReport()
        self._done: set[Path] = set()

    def rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return path.name

    def problem(self, kind: str, sidecar: Path, link: str, detail: str) -> None:
        self.report.problems.append(Problem(kind, self.rel(sidecar), link, detail))

    def load(self, path: Path, holder: Path | None, link: str) -> dict | None:
        try:
            if path.stat().st_size > MAX_SIDECAR_BYTES:
                raise ValueError("larger than the allowed size")
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
        except (OSError, ValueError) as exc:
            self.problem(UNREADABLE, holder or path, link, f"{self.rel(path)}: {exc}")
            return None
        return data

    def check_schema(self, path: Path, data: Mapping[str, Any]) -> None:
        schema = self.schemas.get(str(data.get("artifact_type")))
        if schema is None:
            return
        import jsonschema  # optional: only needed when schemas are given

        for err in jsonschema.Draft7Validator(schema).iter_errors(data):
            where = "/".join(str(p) for p in err.absolute_path) or "(root)"
            self.problem(SCHEMA_INVALID, path, where, err.message[:200])

    def resolve_bare(self, holder: Path, name: str, file_ref: str, default: Path) -> Path | None:
        """The batch pipeline links by bare file name: look beside the sidecar, then under the root.

        Exactly one match resolves; two or more are reported (``ambiguous_link``), none leaves the
        link as a ``bare_link`` (not found). Returns ``None`` when a problem was reported.
        """
        beside = holder.parent / file_ref
        if beside.is_file():
            return beside
        matches = [m for m in self.root.rglob(file_ref) if m.is_file()][:3]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            self.problem(AMBIGUOUS_LINK, holder, name, f"'{file_ref}' matches several files")
            return None
        return default

    def check_link(
        self, holder: Path, name: str, link: Mapping[str, Any], kind: str, depth: int
    ) -> None:
        file_ref = link.get("file")
        target = safe_join(self.root, file_ref)
        if target is not None and not target.is_file() and "/" not in str(file_ref):
            target = self.resolve_bare(holder, name, str(file_ref), target)
            if target is None:
                return
        if target is None:
            self.problem(BAD_PATH, holder, name, f"'{file_ref}' is not a root-relative path")
            return
        if not target.is_file():
            # a bare name not at the root is how the batch pipeline links: no folder
            bare = "/" not in str(file_ref)
            detail = "a bare file name, no folder and no hash" if bare else "does not exist"
            self.problem(
                BARE_LINK if bare else MISSING_FILE, holder, name, f"'{file_ref}': {detail}"
            )
            return
        recorded = link.get("sha256")
        if not isinstance(recorded, str) or not SHA256.match(recorded):
            self.problem(
                MISSING_SHA256, holder, name, f"'{file_ref}' has no valid sha256 in the link"
            )
            return
        if sha256_file(target) != recorded:
            self.problem(
                HASH_MISMATCH, holder, name, f"'{file_ref}' does not match the recorded sha256"
            )
            return
        self.report.verified_links += 1
        # an output that names a uuid is an artifact with its own sidecar: follow it like a parent
        if kind == "source" or (kind == "output" and "uuid" not in link):
            return
        self.follow(holder, name, link, target, depth)

    def follow(
        self, holder: Path, name: str, link: Mapping[str, Any], target: Path, depth: int
    ) -> None:
        sidecar = sidecar_for(target)
        if not sidecar.is_file():
            self.problem(MISSING_SIDECAR, holder, name, f"no sidecar for '{self.rel(target)}'")
            return
        data = self.load(sidecar, holder, name)
        if data is None:
            return
        if data.get("uuid") != link.get("uuid"):
            self.problem(
                UUID_MISMATCH, holder, name, f"sidecar '{self.rel(sidecar)}' has another uuid"
            )
            return
        self.walk(sidecar, data, depth + 1)

    def walk(self, path: Path, data: Mapping[str, Any], depth: int) -> None:
        path = path.resolve()
        if path in self._done:
            return
        if depth > MAX_DEPTH:
            self.problem(TOO_DEEP, path, "(chain)", f"more than {MAX_DEPTH} levels")
            return
        self._done.add(path)
        self.report.sidecars.append(self.rel(path))
        if not UUID_V4.match(str(data.get("uuid"))):
            self.problem(BAD_UUID, path, "uuid", "missing or not a version 4 uuid")
        self.check_schema(path, data)
        for name, link, kind in _iter_links(data):
            if not isinstance(link, dict):
                self.problem(BAD_PATH, path, name, "a link must be an object")
                continue
            self.check_link(path, name, link, kind, depth)


def verify(
    sidecar: str | Path, root: str | Path, schemas: Mapping[str, dict] | None = None
) -> TraceReport:
    """Walk the chain that starts at ``sidecar`` (inside ``root``) and report every broken link."""
    walker = _Walker(Path(root), schemas)
    start = Path(sidecar)
    if not start.is_absolute():
        start = Path(root) / start
    data = walker.load(start, None, "(start)")
    if data is not None:
        walker.walk(start, data, 0)
    return walker.report


def main(argv: list[str] | None = None) -> int:
    """Exit 0 when the whole chain verifies, 1 when a link is broken (each is printed by name)."""
    import argparse

    ap = argparse.ArgumentParser(description="Verify the provenance chain of a sidecar.")
    ap.add_argument("sidecar", help="the sidecar to start from, absolute or relative to root")
    ap.add_argument("root", help="the folder every link is relative to")
    ap.add_argument(
        "--schemas", help="folder of <artifact_type>.schema.json files to validate against"
    )
    args = ap.parse_args(argv)
    schemas = None
    if args.schemas:
        schemas = {
            f.name.removesuffix(".schema.json"): json.loads(f.read_text(encoding="utf-8"))
            for f in Path(args.schemas).glob("*.schema.json")
        }
    report = verify(args.sidecar, args.root, schemas)
    for problem in report.problems:
        print(problem)
    verdict = "OK" if report.ok else "BROKEN: " + ", ".join(sorted(report.kinds()))
    print(f"{verdict} ({len(report.sidecars)} sidecars, {report.verified_links} links verified)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
