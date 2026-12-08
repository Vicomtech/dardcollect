"""The preprocessing service on an in-memory broker with fake detection models (no GPU)."""

import hashlib
import json
import subprocess
import threading
import uuid
from pathlib import Path

import jsonschema
import pytest
from service_helpers import InMemoryCluster
from test_gend_crops import FakeDetector, FakePoser, _fake_quality, _video

from dardcollect import trace_verify as tv
from dardcollect.service import handler as hd
from dardcollect.service import kit
from dardcollect.service.daemon import PreprocessingService
from dardcollect.service.settings import Settings, Topics

ROOT = Path(__file__).resolve().parents[1]
TOPICS = Topics()
CASE = str(uuid.uuid4())
RESPONSE_SCHEMA = json.loads(
    (ROOT / "contracts" / "service" / "preprocessing_response_body.schema.json").read_text()
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Env:
    def __init__(self, tmp_path, **settings):
        self.root = tmp_path / "vol"
        (self.root / "media").mkdir(parents=True)
        _video(self.root / "media" / "q.mp4", 40)
        _video(self.root / "media" / "r.mp4", 40)
        self.cluster = InMemoryCluster()
        self.settings = Settings(root=self.root, state_dir=tmp_path / "state", **settings)
        self.service = self.make()

    def make(self, consumer=None):
        consumer = consumer or self.cluster.consumer("g", [TOPICS.request])
        models = (FakeDetector(), FakePoser(), _fake_quality)
        return PreprocessingService(
            consumer, self.cluster.producer(), models, self.settings, TOPICS
        )

    def request(self, body=None, generator="USER", entity="video", event="CREATE"):
        body = body if body is not None else self.body()
        header = kit.new_header(CASE, "ui", (generator, entity, event))
        self.cluster.producer().publish(TOPICS.request, kit.encode(header, body), key=CASE)
        return header, body

    def body(self, files=("media/q.mp4",), **extra):
        return {
            "analysis_id": str(uuid.uuid4()),
            "requested_tools": [{"name": "face_crops"}],
            "file_list": [{"path": f, "reference": i > 0} for i, f in enumerate(files)],
            **extra,
        }

    def run(self, service=None):
        service = service or self.service
        while service.step(0.01):
            pass

    def responses(self):
        return [kit.decode(r.value)[1] for r in self.cluster.records(TOPICS.response)]

    def progress(self):
        return [
            kit.decode(r.value)[1]["progress_type"] for r in self.cluster.records(TOPICS.progress)
        ]


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def test_a_request_gets_crops_a_traceable_record_and_one_response_keyed_by_the_case(env):
    media_before = {p.name: _sha(p) for p in (env.root / "media").iterdir()}
    header, body = env.request(
        env.body(files=("media/q.mp4", "media/r.mp4"), params={"num_frames": 8})
    )
    env.run()
    (resp,) = env.responses()
    jsonschema.validate(resp, RESPONSE_SCHEMA)
    assert (
        resp["error"] is False
        and resp["analysis_id"] == body["analysis_id"]
        and resp["tool_name"] == "face_crops"
    )
    q, r = resp["analysis_results"]
    assert q["input_sha256"] == _sha(env.root / "media" / "q.mp4") and r["reference"] is True
    assert (
        q["profile"] == "gend" == r["profile"]
        and len(q["crop_file_ids"]) == 8
        and len(q["quality_file_ids"]) == 1
    )
    progress = env.progress()
    assert progress[:2] == ["QUEUED", "STARTED"] and progress[-1] == "COMPLETED"
    assert set(progress[2:-1]) == {"PROCESSING"} and len(progress) > 5
    record = env.cluster.records(TOPICS.response)[0]
    resp_header, _ = kit.decode(record.value)
    assert record.key == CASE and resp_header.correlation_id == header.message_id
    # one verification of the request record reaches both crop sets, 16 crops and both input videos
    report = tv.verify(resp["preprocessing_analysis_file_id"], env.root)
    assert report.ok, [str(p) for p in report.problems]
    assert len(report.sidecars) == 7 and report.verified_links == 2 + 2 + 16 + 2 + 2 + 2
    # the media volume is only read
    assert {p.name: _sha(p) for p in (env.root / "media").iterdir()} == media_before
    assert sorted(p.name for p in env.root.iterdir()) == ["media", "preprocessing"]


def test_the_hash_recorded_at_ingest_is_checked_and_echoed(env):
    good = _sha(env.root / "media" / "q.mp4")
    ok = env.body()
    ok["file_list"][0]["sha256"] = good
    env.request(ok)
    bad = env.body()
    bad["file_list"][0]["sha256"] = "0" * 64
    env.request(bad)
    env.run()
    first, second = env.responses()
    assert first["analysis_results"][0]["input_sha256"] == good
    assert second["error"] is True and "hash recorded at ingest" in second["message"]


@pytest.mark.parametrize(
    ("patch", "text"),
    [
        ({"analysis_id": "nope"}, "valid UUID"),
        ({"requested_tools": [{"name": "x"}]}, "offers the tool"),
        ({"file_list": []}, "between 1 and"),
        ({"file_list": [{"path": "media/q.mp4", "sha256": "xyz"}]}, "not a SHA-256"),
        ({"file_list": [{"path": ""}]}, "not valid"),
        ({"file_list": ["x"]}, "must be an object"),
        ({"params": {"profile": "ofiq"}}, "not available"),
        ({"params": {"num_frames": 0}}, "between 1 and"),
        ({"params": {"num_frames": True}}, "must be an integer"),
        ({"file_list": [{"path": "../x.mp4"}]}, "not available"),
        ({"file_list": [{"path": "media/missing.mp4"}]}, "not available"),
    ],
)
def test_a_bad_request_is_an_error_response_and_never_a_crop(env, patch, text):
    env.request({**env.body(), **patch})
    env.run()
    (resp,) = env.responses()
    jsonschema.validate(resp, RESPONSE_SCHEMA)
    assert resp["error"] is True and text in resp["message"] and "analysis_results" not in resp
    assert env.progress()[-1] == "ERROR"
    assert not (env.root / "preprocessing").exists()


def test_limits_refuse_a_big_file_and_a_long_video_and_say_no_path(tmp_path):
    big = Env(tmp_path / "a", max_file_mb=0)
    big.request()
    big.run()
    assert "larger than the allowed size" in big.responses()[0]["message"]
    long = Env(tmp_path / "b", max_frames=10)
    long.request()
    long.run()
    message = long.responses()[0]["message"]
    assert "more frames than allowed" in message and "q.mp4" not in message


def test_a_video_without_a_face_is_an_error_not_a_crop(env):
    class Nobody:
        def get_detections(self, frame, threshold):
            import numpy as np

            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)

    env.service.models = (Nobody(), FakePoser())
    env.request()
    env.run()
    (resp,) = env.responses()
    assert resp["error"] is True and "no frame of the video gave a face crop" in resp["message"]


def test_an_unexpected_failure_is_a_generic_message(env, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("secret detail at /private/path")

    monkeypatch.setattr(hd, "process_file", boom)
    env.request()
    env.run()
    (resp,) = env.responses()
    assert (
        resp["message"] == "internal error while preparing the resource"
        and "secret" not in resp["message"]
    )


def test_requests_are_served_in_arrival_order_and_a_duplicate_runs_once(env):
    ids = [env.request()[1]["analysis_id"] for _ in range(3)]
    header, body = env.request()
    env.cluster.producer().publish(
        TOPICS.request, kit.encode(header, body), key=CASE
    )  # same message id
    env.run()
    answered = [r["analysis_id"] for r in env.responses()]
    assert answered[:3] == ids and len(answered) == 4


def test_a_crash_before_the_commit_does_not_repeat_the_work(tmp_path):
    class NoCommit:
        def __init__(self, inner):
            self.inner = inner

        def poll(self, timeout=1.0):
            return self.inner.poll(timeout)

        def commit(self, record):
            return None

        def close(self):
            return None

    env = Env(tmp_path)
    env.request()
    env.run(env.make(NoCommit(env.cluster.consumer("g", [TOPICS.request]))))
    assert len(env.responses()) == 1
    env.run(env.make())  # restart with the same group and state folder
    assert len(env.responses()) == 1 and env.cluster.committed("g", TOPICS.request) == 1


def test_what_is_not_a_request_goes_to_the_dead_letter_without_its_content(env):
    pub = env.cluster.producer()
    pub.publish(TOPICS.request, b"not json")
    pub.publish(TOPICS.request, b'{"secret": "do-not-echo"}')
    env.request(generator="TOOL")
    env.request(entity="audio")
    env.run()
    notes = [json.loads(r.value) for r in env.cluster.records(TOPICS.dead_letter)]
    assert [n["reason"] for n in notes][:2] == [
        "not valid JSON",
        "envelope needs 'header' and 'body'",
    ]
    assert len(notes) == 4 and not env.responses()
    assert b"do-not-echo" not in b"".join(r.value for r in env.cluster.records(TOPICS.dead_letter))


def test_shutdown_finishes_the_request_in_progress_and_stops(env):
    env.request()
    stop = threading.Event()
    original = env.service.step

    def step(timeout):
        did = original(timeout)
        stop.set()
        return did

    env.service.step = step
    env.service.serve(stop, poll=0.01)
    assert len(env.responses()) == 1


def test_settings_come_from_the_environment_and_the_root_is_required(tmp_path):
    with pytest.raises(ValueError, match="DARDCOLLECT_SERVICE_ROOT"):
        Settings.from_env({})
    s = Settings.from_env(
        {
            "DARDCOLLECT_SERVICE_ROOT": str(tmp_path),
            "DARDCOLLECT_SERVICE_MAX_FRAMES": "5",
            "DARDCOLLECT_SERVICE_TOPIC_PREFIX": "t.",
        }
    )
    assert (
        s.max_frames == 5
        and Topics().with_prefix(s.topic_prefix).request == "t.preprocessing_request"
    )


def test_envelope_vectors_parse_and_fail_as_the_detector_expects():
    vectors = json.loads((ROOT / "tests" / "data" / "envelope_vectors.json").read_text())
    for case in vectors["valid"]:
        header, body = kit.decode(json.dumps(case["envelope"]).encode())
        assert header.as_dict() == case["envelope"]["header"] and body == case["envelope"]["body"]
    for case in vectors["invalid"]:
        raw = case["raw"].encode() if "raw" in case else json.dumps(case["envelope"]).encode()
        with pytest.raises(kit.EnvelopeError) as err:
            kit.decode(raw)
        assert str(err.value) == case["reason"]


def test_health_passes_with_a_fresh_heartbeat_and_fails_without_one(tmp_path):
    import os
    import time

    from dardcollect.service import __main__ as entry
    from dardcollect.service.daemon import HEARTBEAT, HEARTBEAT_MAX_AGE_S

    settings = Settings(root=tmp_path, state_dir=tmp_path / "state")
    settings.state_dir.mkdir()
    assert entry.health(settings) == 1
    beat = settings.state_dir / HEARTBEAT
    beat.touch()
    assert entry.health(settings) == 0
    old = time.time() - HEARTBEAT_MAX_AGE_S - 5
    os.utime(beat, (old, old))
    assert entry.health(settings) == 1


def _no_ffmpeg():
    from dardcollect.archive import _ffmpeg_exe

    return _ffmpeg_exe() is None


def _progress_bodies(env):
    return [kit.decode(r.value)[1] for r in env.cluster.records(TOPICS.progress)]


def test_progress_has_a_stage_and_a_percentage_that_never_goes_back(env):
    env.request(env.body(files=("media/q.mp4", "media/r.mp4")))
    env.run()
    bodies = [b for b in _progress_bodies(env) if b["progress_type"] == "PROCESSING"]
    assert {b["stage"] for b in bodies} >= {"decode", "crops", "record"}
    percents = [b["progress"] for b in bodies]
    assert percents == sorted(percents) and 0 < percents[0] and percents[-1] == 95


def test_segments_give_one_crop_set_each_with_the_frames_inside_the_segment(env):
    env.request(
        env.body(
            params={
                "num_frames": 4,
                "segments": [{"start_s": 0.0, "end_s": 1.0}, {"start_s": 2.0, "end_s": 3.5}],
            }
        )
    )
    env.run()
    (resp,) = env.responses()
    assert resp["error"] is False
    first, second = resp["analysis_results"]
    assert (
        first["segment"]["start_frame"] == 0 and first["segment"]["end_frame"] == 9
    )  # 10 fps in the test video
    assert second["segment"]["start_frame"] == 20 and second["segment"]["end_frame"] == 34
    for entry in (first, second):
        crop_set = json.loads((env.root / entry["frames_file_id"]).read_text())
        lo, hi = entry["segment"]["start_frame"], entry["segment"]["end_frame"]
        assert all(lo <= f["frame_index"] <= hi for f in crop_set["frames"])
        assert crop_set["selection"]["segment"] == {"start_frame": lo, "end_frame": hi}
    assert first["frames_file_id"] != second["frames_file_id"]
    assert tv.verify(resp["preprocessing_analysis_file_id"], env.root).ok


@pytest.mark.parametrize(
    ("params", "text"),
    [
        ({"segments": []}, "between 1 and"),
        (
            {"segments": [{"start_s": 2, "end_s": 1}]},
            "start_s < end_s".replace("start_s < end_s", "0 <= start_s < end_s"),
        ),
        ({"segments": ["x"]}, "every segment needs"),
        ({"segments": [{"start_s": 50.0, "end_s": 60.0}]}, "outside the video"),
        ({"person_rank": -1}, "person_rank"),
        ({"audio": "yes"}, "params.audio"),
        ({"track_id": 0}, "params.track_id"),
        ({"track_id": "1"}, "params.track_id"),
        ({"tracks": "yes"}, "params.tracks"),
        ({"track_id": 1, "person_rank": 1}, "cannot be used together"),
    ],
)
def test_bad_segment_rank_or_audio_parameters_are_refused(env, params, text):
    env.request(env.body(params=params))
    env.run()
    (resp,) = env.responses()
    assert resp["error"] is True and text in resp["message"]


def test_person_rank_picks_the_next_face_or_says_there_is_none(env):
    env.service.models = (FakeDetector(persons=2), FakePoser(), _fake_quality)
    env.request(env.body(params={"num_frames": 3, "person_rank": 1}))
    env.run()
    (resp,) = env.responses()
    crop_set = json.loads((env.root / resp["analysis_results"][0]["frames_file_id"]).read_text())
    assert crop_set["selection"]["face_choice"] == "face_rank_1_per_frame" and crop_set["frames"]
    env.service.models = (FakeDetector(persons=1), FakePoser(), _fake_quality)
    env.request(env.body(params={"person_rank": 1}))
    env.run()
    assert (
        env.responses()[-1]["error"] is True
    )  # no person of that rank: no crop, never another face


@pytest.mark.skipif(_no_ffmpeg(), reason="needs ffmpeg")
def test_audio_is_extracted_as_a_wav_and_the_media_facts_are_reported(env, monkeypatch):
    # another test leaves IMAGEIO_FFMPEG_EXE pointing at a fake binary (moviepy sets it)
    monkeypatch.delenv("FFMPEG_BINARY", raising=False)
    monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
    from dardcollect.archive import _ffmpeg_exe

    clip = env.root / "media" / "av.mp4"
    subprocess.run(
        [
            str(_ffmpeg_exe()),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(env.root / "media" / "q.mp4"),
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
            "-shortest",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            str(clip),
        ],
        check=True,
    )
    env.request(
        env.body(files=("media/av.mp4", "media/q.mp4"), params={"audio": True, "num_frames": 3})
    )
    env.run()
    (resp,) = env.responses()
    with_audio, without = resp["analysis_results"]
    assert (
        with_audio["media"]["audio"]["sample_rate"] == 44100
        and with_audio["media"]["video"]["width"] == 320
    )
    wav = env.root / with_audio["audio_file_id"]
    assert wav.read_bytes()[:4] == b"RIFF" and wave_info(wav) == (1, 16000)
    assert (
        without["audio_file_id"] is None and without["media"]["audio"] is None
    )  # no track: none, not silence
    assert "location" not in json.dumps(with_audio["media"]).lower()
    assert tv.verify(
        resp["preprocessing_analysis_file_id"], env.root
    ).ok  # the WAV is hashed in the record


def wave_info(path):
    import wave

    with wave.open(str(path)) as w:
        return w.getnchannels(), w.getframerate()


def test_tracks_are_listed_without_boxes_and_one_track_can_be_cut(env):
    env.request(env.body(params={"tracks": True}))
    env.request(env.body(params={"track_id": 1}))
    env.request(env.body(params={"track_id": 7}))
    env.request()
    env.run()
    listed, cut, absent, plain = env.responses()
    (entry,) = listed["analysis_results"]
    assert [t["track_id"] for t in entry["tracks"]] == [1]
    assert set(entry["tracks"][0]) == {
        "track_id", "first_frame", "last_frame", "frames_seen", "best_frame", "crops"
    }  # fmt: skip
    assert "best_box" not in json.dumps(listed)  # boxes are biometric: they stay on the volume
    assert cut["analysis_results"][0]["crop_file_ids"]
    assert absent["error"] is True and "no frame of the video gave a face crop" in absent["message"]
    assert plain["analysis_results"][0]["tracks"] is None
    for resp in (listed, cut, plain):
        jsonschema.validate(resp, RESPONSE_SCHEMA)
