"""Messaging kit of the preprocessing service: platform envelope, Kafka clients, handled ids.

Delivery is at least once: a record is committed after it has been handled and a message id that was
already handled is skipped, so a redelivered request is not run twice. The detector service has
its own implementation of the same envelope; both are tested against the same vectors
(``tests/data/envelope_vectors.json``). ``confluent-kafka`` is needed only to talk to a broker.

Envelope (ENG draft)::

    {"header": {message_id, correlation_id, case_id, created_at, created_by,
                message_type: {generator_type, entity, event}, body_schema_version}, "body": {...}}
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

MAX_MESSAGE_BYTES = 1_000_000
SUPPORTED_SCHEMA_VERSIONS = {1}
GENERATORS = {"USER", "TOOL", "SYSTEM"}
EVENTS = {
    "CREATE",
    "READ",
    "UPDATE",
    "DELETE",
    "ARCHIVE",
    "UNARCHIVE",
    "SHARE",
    "UNSHARE",
    "UPLOAD",
    "DOWNLOAD",
    "STARTED",
}


class EnvelopeError(ValueError):
    """The message is not a valid envelope. The text never echoes the content."""


@dataclass(frozen=True)
class Header:
    message_id: str
    case_id: str
    created_at: int
    created_by: str
    generator_type: str
    entity: str
    event: str
    body_schema_version: int = 1
    correlation_id: str | None = None

    def as_dict(self) -> dict:
        return {
            "message_id": self.message_id,
            "correlation_id": self.correlation_id,
            "case_id": self.case_id,
            "created_at": self.created_at,
            "created_by": self.created_by,
            "message_type": {
                "generator_type": self.generator_type,
                "entity": self.entity,
                "event": self.event,
            },
            "body_schema_version": self.body_schema_version,
        }


def new_header(
    case_id: str,
    created_by: str,
    message_type: tuple[str, str, str],
    correlation_id: str | None = None,
) -> Header:
    """A header for a message we publish; ``message_type`` is ``(generator, entity, event)``."""
    generator, entity, event = message_type
    return Header(
        str(uuid.uuid4()),
        case_id,
        int(time.time()),
        created_by,
        generator,
        entity,
        event,
        1,
        correlation_id,
    )


def encode(header: Header, body: dict) -> bytes:
    return json.dumps({"header": header.as_dict(), "body": body}, separators=(",", ":")).encode()


def _uuid(value: Any, what: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except ValueError as exc:
        raise EnvelopeError(f"header field {what} is not a UUID") from exc


def _parse_json(raw: bytes) -> tuple[dict, dict]:
    if len(raw) > MAX_MESSAGE_BYTES:
        raise EnvelopeError("message too large")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise EnvelopeError("not valid JSON") from exc
    if not isinstance(data, dict):
        raise EnvelopeError("envelope needs 'header' and 'body'")
    header, body = data.get("header"), data.get("body")
    if not isinstance(header, dict) or not isinstance(body, dict):
        raise EnvelopeError("envelope needs 'header' and 'body'")
    return header, body


def _check_message_type(h: dict) -> dict:
    mt = h.get("message_type")
    if not isinstance(mt, dict):
        raise EnvelopeError("header field message_type is invalid")
    if mt.get("generator_type") not in GENERATORS:
        raise EnvelopeError("header field generator_type is invalid")
    entity = mt.get("entity")
    if mt.get("event") not in EVENTS or not isinstance(entity, str) or not entity:
        raise EnvelopeError("header field event or entity is invalid")
    return mt


def _check_scalars(h: dict) -> None:
    if h.get("body_schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise EnvelopeError("header field body_schema_version is invalid")
    created = h.get("created_at")
    if not isinstance(created, int) or isinstance(created, bool) or created < 0:
        raise EnvelopeError("header field created_at is invalid")
    if not isinstance(h.get("created_by"), str) or not h["created_by"]:
        raise EnvelopeError("header field created_by is invalid")


def decode(raw: bytes) -> tuple[Header, dict]:
    """Parse and validate an envelope; ``EnvelopeError`` messages hold no content."""
    h, body = _parse_json(raw)
    mt = _check_message_type(h)
    _check_scalars(h)
    corr = h.get("correlation_id")
    header = Header(
        _uuid(h.get("message_id"), "message_id"),
        _uuid(h.get("case_id"), "case_id"),
        h["created_at"],
        h["created_by"],
        mt["generator_type"],
        mt["entity"],
        mt["event"],
        h["body_schema_version"],
        _uuid(corr, "correlation_id") if corr else None,
    )
    return header, body


def dead_letter_note(raw: bytes, reason: str) -> bytes:
    """What goes to the dead letter topic: the reason, the size and a hash, never the content."""
    note = {
        "reason": reason,
        "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "created_at": int(time.time()),
    }
    return json.dumps(note).encode()


@dataclass(frozen=True)
class Record:
    topic: str
    value: bytes
    key: str | None = None
    offset: int = 0
    partition: int = 0
    raw: Any = field(default=None, compare=False, repr=False)


class Producer(Protocol):
    def publish(self, topic: str, value: bytes, key: str | None = None) -> None: ...
    def flush(self, timeout: float = 10.0) -> None: ...


class Consumer(Protocol):
    def poll(self, timeout: float = 1.0) -> Record | None: ...
    def commit(self, record: Record) -> None: ...
    def close(self) -> None: ...


class KafkaProducer:
    def __init__(self, bootstrap: str, config: dict[str, Any] | None = None) -> None:
        from confluent_kafka import Producer as KProducer  # ty: ignore[unresolved-import]

        self._p = KProducer({"bootstrap.servers": bootstrap, "acks": "all", **(config or {})})
        self._errors: list[str] = []

    def _on_delivery(self, err, _msg) -> None:
        if err is not None:
            self._errors.append(str(err))

    def publish(self, topic: str, value: bytes, key: str | None = None) -> None:
        self._p.produce(topic, value=value, key=key, on_delivery=self._on_delivery)
        self._p.poll(0)

    def flush(self, timeout: float = 10.0) -> None:
        left = self._p.flush(timeout)
        if left:
            raise TimeoutError(f"{left} message(s) not delivered within {timeout} s")
        if self._errors:
            errors, self._errors = self._errors, []
            raise RuntimeError(f"delivery failed: {errors[0]}")


class KafkaConsumer:
    def __init__(
        self,
        bootstrap: str,
        group: str,
        topics: list[str],
        config: dict[str, Any] | None = None,
    ) -> None:
        from confluent_kafka import Consumer as KConsumer  # ty: ignore[unresolved-import]

        self._c = KConsumer(
            {
                "bootstrap.servers": bootstrap,
                "group.id": group,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
                **(config or {}),
            }
        )
        self._c.subscribe(topics)

    def poll(self, timeout: float = 1.0) -> Record | None:
        from confluent_kafka import KafkaException  # ty: ignore[unresolved-import]

        m = self._c.poll(timeout)
        if m is None:
            return None
        if m.error():
            raise KafkaException(m.error())
        raw_key = m.key()
        key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else None
        return Record(
            m.topic() or "", m.value() or b"", key, m.offset() or 0, m.partition() or 0, m
        )

    def commit(self, record: Record) -> None:
        self._c.commit(message=record.raw, asynchronous=False)

    def close(self) -> None:
        self._c.close()


class HandledIds:
    """Message ids already handled, on disk, so a redelivery after a crash is skipped."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._ids = set(path.read_text(encoding="utf-8").split()) if path.exists() else set()

    def __contains__(self, message_id: str) -> bool:
        return message_id in self._ids

    def add(self, message_id: str) -> None:
        self._ids.add(message_id)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(message_id + "\n")
