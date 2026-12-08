"""The preprocessing service: ``preprocessing_request`` in, ``preprocessing_response`` out.

Requests are served one at a time, in arrival order (one GPU job at a time). A record is committed
after the answer is published and a message id already handled is skipped, so delivery is at least
once without running a request twice. A failure is ``error: true`` with a message that holds no path
and no content: a face not found, a corrupt file or a file over the limits never yields a crop. A
crash between publishing and recording the id can repeat an answer once, so readers key on
``analysis_id``.
"""

from __future__ import annotations

import logging
import threading

from dardcollect import contract_sidecar as cs
from dardcollect.gend_crops import CropError
from dardcollect.provenance import now_iso
from dardcollect.service import handler as hd
from dardcollect.service import kit
from dardcollect.service.settings import Settings, Topics

log = logging.getLogger("dardcollect.service")
HEARTBEAT = "heartbeat"
HEARTBEAT_MAX_AGE_S = 120
NIL_UUID = "00000000-0000-0000-0000-000000000000"
QUEUED, STARTED, PROCESSING, COMPLETED, ERROR = (
    "QUEUED",
    "STARTED",
    "PROCESSING",
    "COMPLETED",
    "ERROR",
)


class PreprocessingService:
    def __init__(
        self,
        consumer: kit.Consumer,
        producer: kit.Producer,
        models: tuple,
        settings: Settings,
        topics: Topics | None = None,
    ) -> None:
        self.consumer, self.producer, self.models, self.settings = (
            consumer,
            producer,
            models,
            settings,
        )
        self.topics = topics or Topics().with_prefix(settings.topic_prefix)
        self.handled = kit.HandledIds(settings.state_dir / "handled_message_ids.txt")

    def _publish(self, topic: str, req: kit.Header, message_type: tuple, body: dict) -> None:
        header = kit.new_header(req.case_id, self.settings.created_by, message_type, req.message_id)
        self.producer.publish(topic, kit.encode(header, body), key=req.case_id)

    def _progress(
        self,
        req: kit.Header,
        analysis_id: str,
        kind: str,
        percent: int | None = None,
        stage: str | None = None,
    ) -> None:
        body: dict = {"analysis_id": analysis_id, "progress_type": kind, "queue_position": 0}
        if percent is not None:
            body["progress"] = percent
        if stage is not None:
            body["stage"] = stage
        self._publish(self.topics.progress, req, ("TOOL", "video", "UPDATE"), body)

    def step(self, timeout: float = 1.0) -> bool:
        """Handle one record if there is one; returns False when the topic was idle."""
        record = self.consumer.poll(timeout)
        if record is None:
            return False
        try:
            self._handle(record)
        finally:
            self.producer.flush()
        self.consumer.commit(record)
        return True

    def _dead(self, record: kit.Record, reason: str) -> None:
        log.warning("message refused: %s", reason)
        self.producer.publish(self.topics.dead_letter, kit.dead_letter_note(record.value, reason))

    def _handle(self, record: kit.Record) -> None:
        try:
            header, body = kit.decode(record.value)
        except kit.EnvelopeError as exc:
            self._dead(record, str(exc))
            return
        wrong_type = (header.entity, header.event) != (
            "video",
            "CREATE",
        ) or header.generator_type == "TOOL"
        if record.topic != self.topics.request or wrong_type:
            self._dead(record, "unexpected topic or message type")
            return
        if header.message_id in self.handled:
            log.info("message %s already handled; skipped", header.message_id)
            return
        self._serve(header, body)
        self.handled.add(header.message_id)

    def _serve(self, header: kit.Header, body: dict) -> None:
        try:
            parsed = hd.parse_request(body)
        except hd.BadRequest as exc:
            raw = str(body.get("analysis_id"))
            self._fail(header, raw if _is_uuid(raw) else NIL_UUID, str(exc))
            return
        aid = parsed.analysis_id
        started = now_iso()
        self._publish(
            self.topics.ack,
            header,
            ("TOOL", "video", "STARTED"),
            {"case_id": header.case_id, "analysis_id": aid},
        )
        self._progress(header, aid, QUEUED)
        self._progress(header, aid, STARTED, 0)
        try:
            results = []
            n_files = len(parsed.files)
            for i in range(n_files):
                results += hd.process_file(
                    parsed,
                    i,
                    self.settings,
                    self.models,
                    self._stage_progress(header, aid, i, n_files),
                )
            self._progress(header, aid, PROCESSING, 95, "record")
            analysis = hd.write_analysis(
                parsed, results, started, (header.case_id, header.message_id), self.settings
            )
        except (hd.BadRequest, CropError, cs.ContractError) as exc:
            self._fail(header, aid, str(exc))
            return
        except Exception:
            log.exception("request %s failed", aid)  # details only in the log
            self._fail(header, aid, "internal error while preparing the resource")
            return
        out = hd.response_body(parsed, results, analysis)
        self._publish(self.topics.response, header, ("TOOL", "video", "CREATE"), out)
        self._progress(header, aid, COMPLETED, 100)

    def _stage_progress(self, header: kit.Header, aid: str, file_index: int, n_files: int):
        """A callback that publishes a progress event per stage, at most one per whole percent."""
        last = {"p": -1}
        weights = {"decode": (0.0, 0.1), "tracks": (0.1, 0.0), "crops": (0.1, 0.85)}

        def tell(stage: str, fraction: float) -> None:
            lo, span = weights[stage]
            overall = (file_index + lo + span * fraction) / n_files
            percent = min(94, int(100 * overall))
            if percent != last["p"] and (percent - last["p"] >= 5 or fraction >= 1.0):
                last["p"] = percent
                self._progress(header, aid, PROCESSING, percent, stage)

        return tell

    def _fail(self, header: kit.Header, analysis_id: str, message: str) -> None:
        body = hd.error_body(analysis_id, message)
        self._publish(self.topics.response, header, ("TOOL", "video", "CREATE"), body)
        self._progress(header, analysis_id, ERROR)

    def serve(self, stop: threading.Event, poll: float = 1.0) -> None:
        """Run until ``stop`` is set; the request in progress always finishes first."""
        while not stop.is_set():
            self.step(poll)
            self.beat()
        self.consumer.close()

    def beat(self) -> None:
        """Touch the heartbeat file; the container health check reads its age."""
        path = self.settings.state_dir / HEARTBEAT
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def _is_uuid(value: str) -> bool:
    import uuid

    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True
