"""Failure injection: GPU out of memory, a corrupt video, the broker going away.

In every case the answer says what failed without a path or detail, the next request is served,
and nothing half-written is left under the output folder as if it were a result.
"""

import json

import pytest
from test_service import TOPICS, Env

from dardcollect import gend_crops as gc


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def test_gpu_out_of_memory_is_a_generic_error_and_the_next_request_is_served(env, monkeypatch):
    real = gc.extract
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; /private/x)")
        return real(*args, **kwargs)

    monkeypatch.setattr(gc, "extract", flaky)
    env.request()
    env.request()
    env.run()
    first, second = env.responses()
    assert (
        first["error"] is True and first["message"] == "internal error while preparing the resource"
    )
    assert "CUDA" not in json.dumps(first) and "/private" not in json.dumps(first)
    assert second["error"] is False and second["analysis_results"]  # the service lives on
    assert env.progress().count("ERROR") == 1


def test_a_corrupt_video_is_an_error_naming_the_cause_and_the_service_lives_on(env):
    (env.root / "media" / "bad.mp4").write_bytes(b"this is not a video" * 100)
    env.request(env.body(files=("media/bad.mp4",)))
    env.request()
    env.run()
    bad, good = env.responses()
    assert (
        bad["error"] is True
        and "bad.mp4" not in bad["message"]
        and str(env.root) not in bad["message"]
    )
    assert good["error"] is False
    assert not list(
        (env.root / "preprocessing").glob(f"{bad['analysis_id']}/*")
    )  # no result for the corrupt one


class _BrokerDown:
    """A producer whose response publication fails until `up`; everything else works."""

    def __init__(self, inner, down_topics):
        self.inner, self.down, self.up = inner, set(down_topics), False

    def publish(self, topic, value, key=None):
        if topic in self.down and not self.up:
            raise ConnectionError("broker not reachable")
        self.inner.publish(topic, value, key)

    def flush(self, timeout=10.0):
        return self.inner.flush(timeout)


def test_a_broker_that_goes_away_gives_the_answer_once_after_recovery(tmp_path):
    env = Env(tmp_path)
    env.request()
    consumer = env.cluster.consumer("g", [TOPICS.request])
    producer = _BrokerDown(env.cluster.producer(), {TOPICS.response})
    service = env.make(consumer)
    service.producer = producer
    try:
        service.step(0.01)
    except ConnectionError:
        pass
    else:  # pragma: no cover - the injection must reach the service
        raise AssertionError("the failure was swallowed")
    assert env.cluster.committed("g", TOPICS.request) == 0 and env.responses() == []
    producer.up = True
    env.run(env.make())  # restart: same group, same state folder; the record is redelivered
    assert len(env.responses()) == 1 and env.cluster.committed("g", TOPICS.request) == 1
