"""The preprocessing service against a real Kafka broker in a throw-away local Docker container.

Skipped when Docker or the image ``apache/kafka:3.9.0`` is not available (the image is never pulled
here) or when ``confluent-kafka`` is missing. The broker listens on 127.0.0.1 only; topics get a
unique prefix.
"""

import shutil
import socket
import subprocess
import threading
import time
import uuid

import pytest
from test_gend_crops import FakeDetector, FakePoser, _video

pytest.importorskip("confluent_kafka")

from dardcollect.service import kit
from dardcollect.service.daemon import PreprocessingService
from dardcollect.service.settings import Settings, Topics

IMAGE = "apache/kafka:3.9.0"


def _docker_ready() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        r = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=30)
    except (subprocess.TimeoutExpired, OSError):
        return False
    return r.returncode == 0


pytestmark = pytest.mark.skipif(not _docker_ready(), reason="docker or the kafka image is missing")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ensure_topics(bootstrap: str, names: list[str]) -> None:
    from confluent_kafka.admin import AdminClient, NewTopic  # ty: ignore[unresolved-import]

    admin = AdminClient({"bootstrap.servers": bootstrap})
    for fut in admin.create_topics([NewTopic(n, 1, 1) for n in names]).values():
        fut.result(timeout=30)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        topics = admin.list_topics(timeout=10).topics
        if all(
            n in topics
            and topics[n].partitions
            and all(p.leader >= 0 for p in topics[n].partitions.values())
            for n in names
        ):
            return
        time.sleep(0.3)
    raise TimeoutError("topics have no leader")


@pytest.fixture(scope="module")
def bootstrap():
    port = _free_port()
    name = f"dardcollect-kafka-test-{uuid.uuid4().hex[:8]}"
    env = {
        "KAFKA_NODE_ID": "1",
        "KAFKA_PROCESS_ROLES": "broker,controller",
        "KAFKA_LISTENERS": "PLAINTEXT://:9092,CONTROLLER://:9093",
        "KAFKA_ADVERTISED_LISTENERS": f"PLAINTEXT://127.0.0.1:{port}",
        "KAFKA_CONTROLLER_LISTENER_NAMES": "CONTROLLER",
        "KAFKA_LISTENER_SECURITY_PROTOCOL_MAP": "CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT",
        "KAFKA_CONTROLLER_QUORUM_VOTERS": "1@localhost:9093",
        "KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR": "1",
        "KAFKA_TRANSACTION_STATE_LOG_REPLICATION_FACTOR": "1",
        "KAFKA_TRANSACTION_STATE_LOG_MIN_ISR": "1",
        "KAFKA_GROUP_INITIAL_REBALANCE_DELAY_MS": "0",
    }
    cmd = ["docker", "run", "-d", "--rm", "--name", name, "-p", f"127.0.0.1:{port}:9092"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    subprocess.run([*cmd, IMAGE], check=True, capture_output=True, timeout=120)
    boot = f"127.0.0.1:{port}"
    try:
        deadline = time.time() + 90
        while True:
            try:
                probe = f"probe-{uuid.uuid4().hex[:6]}"
                _ensure_topics(boot, [probe])
                warm = kit.KafkaProducer(boot)
                warm.publish(probe, b"warm-up")
                warm.flush(20)
                break
            except Exception:  # the broker is still starting
                if time.time() > deadline:
                    raise
                time.sleep(1)
        yield boot
    finally:
        subprocess.run(["docker", "kill", name], capture_output=True, timeout=60)


def test_a_request_over_a_real_broker_gets_its_answer(bootstrap, tmp_path):
    prefix = f"t{uuid.uuid4().hex[:6]}."
    topics = Topics().with_prefix(prefix)
    _ensure_topics(bootstrap, topics.all())
    root = tmp_path / "vol"
    (root / "media").mkdir(parents=True)
    _video(root / "media" / "q.mp4", 40)
    settings = Settings(root=root, state_dir=tmp_path / "state", topic_prefix=prefix)
    consumer = kit.KafkaConsumer(bootstrap, f"g-{prefix}", [topics.request])
    service = PreprocessingService(
        consumer, kit.KafkaProducer(bootstrap), (FakeDetector(), FakePoser()), settings, topics
    )
    stop = threading.Event()
    thread = threading.Thread(target=service.serve, args=(stop, 0.5), daemon=True)
    thread.start()
    case, analysis_id = str(uuid.uuid4()), str(uuid.uuid4())
    body = {
        "analysis_id": analysis_id,
        "requested_tools": [{"name": "face_crops"}],
        "file_list": [{"path": "media/q.mp4"}],
    }
    header = kit.new_header(case, "ui", ("USER", "video", "CREATE"))
    sender = kit.KafkaProducer(bootstrap)
    sender.publish(topics.request, kit.encode(header, body), key=case)
    sender.flush(20)
    reader = kit.KafkaConsumer(bootstrap, f"reader-{prefix}", [topics.response])
    deadline, answer = time.time() + 60, None
    while time.time() < deadline and answer is None:
        record = reader.poll(1.0)
        if record is not None:
            got_header, got_body = kit.decode(record.value)
            if got_body["analysis_id"] == analysis_id:
                answer = (record, got_header, got_body)
    stop.set()
    thread.join(30)
    reader.close()
    assert answer is not None, "no answer within 60 s"
    record, got_header, got_body = answer
    assert got_body["error"] is False and record.key == case and got_header.generator_type == "TOOL"
    assert got_body["analysis_results"][0]["profile"] == "gend"
