# Changelog

## 0.1.0 + ForenFake integration (branch `feat/forenfake-integration`, 2026-12-08)

Nothing here is merged to `main`.

- **`gend` profile** (`gend_profile.py`, `gend_crops.py`): the crop the GenD detector expects, with landmarks, a stabiliser and an explicit list of low-landmark frames. It is **not** equivalent to the thesis preprocessing (equivalence study on Celeb-DF v2, `docs/DESIGN_equivalence_study.md`): calibrations made with the thesis crops must not be used with these.
- **Person tracks** (`gend_tracks.py`): the batch pipeline's OC-SORT tracker runs over the video or segment when `params.tracks` or `params.track_id` is given; `track_id` per face and the list of tracks in `faces.json`, the tracks (without boxes) in the response; `params.track_id` cuts one person.
- **Preprocessing service** (`dardcollect.service`): Kafka daemon, idempotent, commit after publish, dead letter without content, stage progress; `params.segments`, `params.person_rank`, `params.audio` (16 kHz WAV), media facts (no location data) and `faces.json`. CPU image 7.5 GB; GPU image built and run.
- **Provenance contract** (`docs/PROVENANCE-CONTRACT.md`, `contracts/provenance`): sidecars with parent links carrying SHA-256 (schema 1.1), JSON-LD context, `trace_verify.py` (walks a chain to the input video, names what changed; refuses NUL bytes and paths outside the root).
- **Quality** (`gend_quality.py`, `quality.json`): per-frame quality for the confidence of a result.
- **Dependencies:** `certifi`, `cryptography`, `filelock`, `fsspec`, `setuptools`, `urllib3`, `virtualenv` upgraded after `pip-audit`; `onnx` upgraded to 1.23.2; the `pillow` advisories stay open (`moviepy` pins it below 12; `docs/9-OPERATIONS.md`).
- **Docs:** `8-SERVICE.md`, `9-OPERATIONS.md`, designs, the interface feedback document (not sent), audit `docs/AUDIT-2026-12-08.md`.
- **Tests:** 423 pass, 1 skipped; failure injection (GPU out of memory, corrupt video, broker down); real-model load test `scripts/load_test_service.py`.
