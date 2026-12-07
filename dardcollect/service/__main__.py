"""``python -m dardcollect.service [serve|health]``: the preprocessing daemon on Kafka."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import threading
import time
from pathlib import Path

from dardcollect.service import kit
from dardcollect.service.daemon import HEARTBEAT, HEARTBEAT_MAX_AGE_S, PreprocessingService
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
    if not settings.quality:
        return detector, poser
    from dardcollect.gend_quality import ofiq_scorer
    from dardcollect.quality import load_models as load_quality_models

    return detector, poser, ofiq_scorer(load_quality_models(models, settings.gpu_id))


def health(settings: Settings) -> int:
    """Exit 0 when the daemon touched its heartbeat recently; used by the container health check."""
    beat = settings.state_dir / HEARTBEAT
    return 0 if beat.is_file() and time.time() - beat.stat().st_mtime <= HEARTBEAT_MAX_AGE_S else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dardcollect.service")
    ap.add_argument("command", nargs="?", choices=["serve", "health"], default="serve")
    args = ap.parse_args(argv)
    if args.command == "health":
        return health(Settings.from_env())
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
