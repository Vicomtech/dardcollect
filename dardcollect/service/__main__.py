"""``python -m dardcollect.service``: the preprocessing daemon on Kafka (environment only)."""

from __future__ import annotations

import logging
import os
import signal
import threading
from pathlib import Path

from dardcollect.service import kit
from dardcollect.service.daemon import PreprocessingService
from dardcollect.service.settings import Settings, Topics


def load_models(settings: Settings) -> tuple:
    """The person detector and the pose estimator, loaded once for the life of the daemon."""
    from dardcollect import DetectorConfig, PersonDetector, PoseEstimator

    cfg = DetectorConfig(
        0.5, 0.5, 3, 30, 0.3, models_path=settings.models_dir, gpu_id=settings.gpu_id
    )
    models = Path(settings.models_dir)
    detector = PersonDetector(cfg, str(models / "yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx"))
    poser = PoseEstimator(cfg, str(models / "cigpose-m_coco-wholebody_256x192.onnx"))
    return detector, poser


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("DARDCOLLECT_SERVICE_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = Settings.from_env()
    if not settings.kafka_bootstrap:
        raise SystemExit("DARDCOLLECT_SERVICE_KAFKA_BOOTSTRAP is required to serve")
    topics = Topics().with_prefix(settings.topic_prefix)
    producer = kit.KafkaProducer(settings.kafka_bootstrap)
    consumer = kit.KafkaConsumer(settings.kafka_bootstrap, settings.kafka_group, [topics.request])
    service = PreprocessingService(consumer, producer, load_models(settings), settings, topics)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    logging.getLogger("dardcollect.service").info("serving %s", topics.request)
    service.serve(stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
