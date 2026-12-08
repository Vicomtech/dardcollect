# Operating the preprocessing service

Companion of [8-SERVICE.md](8-SERVICE.md) (messages, configuration, images). This page is what to do and what to expect when it runs.

## Start and stop

```bash
DARDCOLLECT_SERVICE_ROOT=/data DARDCOLLECT_SERVICE_KAFKA_BOOTSTRAP=host:9092 python -m dardcollect.service
python -m dardcollect.service health      # exit 0 when the heartbeat is fresh (the container health check)
```

`SIGTERM` finishes the request in progress, answers it, commits and stops. Restart with the same consumer group and state folder: a record that was not committed is redelivered and a message id already handled is skipped.

## Measured on this project's machine (RTX 4060 laptop, ONNX with CUDA, real models, quality included)

`python scripts/load_test_service.py <videos> --requests 30 --frames 8`, in-memory broker, one Celeb-DF v2 video per request:

| Measure | Value |
|---|---|
| Throughput | 0.43 requests/s (70.6 s for 30) |
| Median / slowest request | 2.14 s / 10.3 s (the first one loads the engines) |
| Peak memory of the process | 2.4 GB |
| Errors | 0 of 30 |

The first start of the GPU image builds TensorRT engines (17 minutes once; keep them on a volume). On the CPU only (`CUDA_VISIBLE_DEVICES=-1`, same machine, 6 requests): 0.13 requests/s, median 7.3 s, slowest 13.3 s, peak memory 2.1 GB, 0 errors; about 3.4 times slower than the GPU. With `params.tracks` the tracker adds the detection of every frame of the video (up to 600): about 3 s per 15 s clip on the GPU (5.4 s instead of 2.4 s per video in the Celeb-DF run). These numbers describe one machine and short clips; they are not a service level.

## Failures and what the platform sees

Every failure is tested (`tests/test_service_failures.py`, `tests/test_service.py`):

| Failure | Answer | State after |
|---|---|---|
| a request that is not valid (bad path, limit, parameter) | `error: true` with a message naming the rule, never a path | next request served |
| a video that cannot be decoded, or has no usable face | `error: true`, the cause in words | no crop is left as a result |
| GPU out of memory or any unexpected exception | `error: true`, `internal error while preparing the resource`; the detail is only in the log | next request served; a flapping GPU shows as repeated generic errors: restart the container |
| the broker unreachable while answering | the record stays uncommitted; on recovery it is redelivered and answered once | one response |
| a message that is not a request | the dead-letter topic, with a size and a hash, never the content | none |

## Logs

Standard Python logging to stderr: identifiers and counts. A traceback appears only for an unexpected error. No path of the volume, no media content and no face data is logged.

## Dependencies and advisories

`uv.lock` pins the environment. CI runs `pip-audit` (allowed to fail). On 2026-12-08 the audit of the locked environment found advisories in `certifi`, `cryptography`, `filelock`, `fsspec`, `setuptools`, `urllib3` and `virtualenv`; they were upgraded in the lock and the suite passed. `onnx` was upgraded from 1.21.0 to 1.23.2 (suite passed). Still open: `pillow` 11.3.0 (pinned below 12 by `moviepy` 2.2.1, the newest release; the service code imports no `PIL` itself, it comes through `moviepy`, `imageio`, `rapidocr` and `torchvision`, whether a request can reach it is not checked `[TO CONFIRM]`); the CUDA builds of `torch`, `torchvision` and `torchaudio` cannot be audited `[TO CONFIRM]`.

## Checklist before a release

`ruff check` and `format --check`, `ty`, `lint-imports`, `scripts/quality_gates.py`, `scripts/hook_validate_harness.py`, `pytest tests`, `scripts/objective_gate.py` when pipeline code changed, the GPU image run once with `--gpus all`.
