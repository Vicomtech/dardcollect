# The preprocessing service

Status: implemented 2026-12-07 on branch `feat/forenfake-integration` (phase P4 of [PLAN_forenfake_integration.md](PLAN_forenfake_integration.md)); not part of the batch pipeline. Topic names and message bodies are our proposal `[TO CONFIRM]` with ENG. Design: [DESIGN_preprocessing_service.md](DESIGN_preprocessing_service.md).

One request is one or more media files of one case. For each file the service selects 32 evenly spaced frames, finds the largest face with its own detections, cuts the `gend` crop (the profile the detector expects, see [DESIGN_gend_profile.md](DESIGN_gend_profile.md)) and writes the crops and a `crop_set.json` sidecar. It then writes one `preprocessing_analysis.json` for the request. All of it follows the [provenance contract](PROVENANCE-CONTRACT.md): the input hash is verified and echoed, every crop carries its SHA-256, and `python -m dardcollect.trace_verify` walks from the request record down to the crops and the input video.

```mermaid
sequenceDiagram
  participant P as Platform
  participant S as DARDcollect service
  participant V as Shared volume
  P->>S: preprocessing_request (analysis_id, requested_tools, file_list)
  S-->>P: preprocessing_ack, preprocessing_progress QUEUED, STARTED, PROCESSING
  S->>V: read the media (read-only)
  S->>V: write crops, crop_set.json and preprocessing_analysis.json
  S-->>P: preprocessing_response (references only, case as key)
  S-->>P: preprocessing_progress COMPLETED
  P->>P: pass the crop_set.json references on to the detector
```

## 1. Messages

| Topic | Direction | Message type | Body |
|---|---|---|---|
| `preprocessing_request` | in | `USER` or `SYSTEM`, `video`, `CREATE` | `analysis_id`; `requested_tools` (one named `face_crops`); `file_list` (1 to 8 entries: `path` relative to the root, `reference`, optional `sha256` recorded at ingest); optional `params.profile` (`gend`), `params.num_frames` (1 to 128, default 32), `params.segments` (1 to 16 of `{start_s, end_s}`, seconds: one crop set per segment, frames evenly spaced inside it), `params.person_rank` (0 to 8: 0 is the largest face, as the thesis chose; 1 the next one; without `track_id` a rank is a choice per frame and not an identity) and `params.audio` (true: also a 16 kHz mono WAV of the audio track), `params.tracks` (true: run the OC-SORT tracker over the person detections of the video or segment first, so each crop has a `track_id` and the response lists the tracks) and `params.track_id` (1 to 100000: cut only the person of that track; implies `tracks`; not with `person_rank`; a frame where the track is absent is skipped as `track_not_present`) |
| `preprocessing_ack` | out | `TOOL.video.STARTED` | `case_id`, `analysis_id` |
| `preprocessing_progress` | out | `TOOL.video.UPDATE` | `analysis_id`, `progress_type` (`QUEUED`, `STARTED`, `PROCESSING`, `COMPLETED`, `ERROR`), `queue_position`, `progress` (never goes back), `stage` on `PROCESSING` events (`decode`, `tracks`, `crops`, `record`; quality is measured with the crops) |
| `preprocessing_response` | out | `TOOL.video.CREATE` | [`contracts/service/preprocessing_response_body.schema.json`](../contracts/service/preprocessing_response_body.schema.json) |
| `preprocessing_dead_letter` | out | a note, not an envelope | `reason`, `size`, `sha256`, `created_at`; never the content |

The case is the Kafka key of every message the service publishes; `correlation_id` is the request's `message_id`. Delivery is at least once: the record is committed after the answer is published, handled message ids are stored on disk and a redelivery is skipped. A crash between publishing and recording the id can repeat an answer once, so readers key on `analysis_id`. Requests are served one at a time, in arrival order.

Each result entry carries `file_path`, `reference`, `input_sha256`, `profile`, `frames_file_id` (the crop set, which maps position to original frame), `sidecar_file_ids`, `crop_file_ids` and `segment` (when cut by segment), `media` (container, video and audio stream and duration read with ffmpeg; **no location data**; `available: false` with a reason when it cannot be read), `tracks` (when the tracker ran, else `null`: per track `track_id`, `first_frame`, `last_frame`, `frames_seen`, `best_frame` (where the person box is largest: a preview) and `crops`; the boxes stay in `faces.json`; a track id is valid inside that crop set only, it is not an identity and not shared between segments or files), `audio_file_id` (the WAV, `null` when not asked for or when the file has no audio track), `faces_file_id` (`faces.json`: person box, the five landmarks and the `track_id` of the chosen face for each frame, plus the tracks when the tracker ran, for a viewer; biometric data, kept on the volume), `quality_file_ids` (the `quality.json` of the crop set, joined to the crops by `frame_index`; measurements only, never a verdict; empty when quality is off). The response also names `preprocessing_analysis_file_id`.

Errors, as the `message` of an `error: true` response (no path, no content): `the analysis id is not a valid UUID`, `this service offers the tool 'face_crops' only`, `file_list must hold between 1 and 8 files`, `every entry of file_list must be an object`, `the file path is not valid`, `the file hash is not a SHA-256`, `the profile '<p>' is not available`, `params.num_frames must be an integer`, `params.num_frames must be between 1 and 128`, `a file of the request is not available`, `a file of the request is larger than the allowed size`, `a file of the request does not match the hash recorded at ingest`, `the video cannot be read`, `the video has no frames`, `the video has more frames than allowed`, `params.segments must hold between 1 and 16 segments`, `every segment needs start_s and end_s, with 0 <= start_s < end_s`, `params.person_rank must be an integer between 0 and 8`, `params.track_id must be an integer between 1 and 100000`, `params.tracks must be true or false`, `params.track_id and params.person_rank cannot be used together`, `params.audio must be true or false`, `the frame rate of a file is not known, so segments cannot be used`, `the segment lies outside the video`, `the time limit was exceeded`, `no frame of the video gave a face crop`, `internal error while preparing the resource`.
Messages refused before a request exists go to the dead letter: `not valid JSON`, `message too large`, `envelope needs 'header' and 'body'`, an invalid header field, `unexpected topic or message type`.

## 2. Configuration (environment variables only)

| Variable | Default | Meaning |
|---|---|---|
| `DARDCOLLECT_SERVICE_ROOT` | required | the provenance root, the shared volume; every path in a request and in a sidecar is relative to it |
| `DARDCOLLECT_SERVICE_OUTPUT_SUBDIR` | `preprocessing` | folder under the root where outputs are written; the media is never written |
| `DARDCOLLECT_SERVICE_STATE_DIR` | `state` | handled message ids; not on the shared volume |
| `DARDCOLLECT_SERVICE_MODELS_DIR` | the library's `models` folder | folder with the ONNX models of the person detector and the pose estimator |
| `DARDCOLLECT_SERVICE_GPU_ID` | `0` | GPU used by the models |
| `DARDCOLLECT_SERVICE_QUALITY` | `1` | measure the quality (OFIQ measures and MagFace, on the OFIQ render of the same frames) and write `quality.json` beside each crop set; `0` skips it and the models are not loaded |
| `DARDCOLLECT_SERVICE_MAX_FILE_MB` | `2048` | largest input file accepted |
| `DARDCOLLECT_SERVICE_MAX_FRAMES` | `200000` | most frames a video may have |
| `DARDCOLLECT_SERVICE_TIME_LIMIT_S` | `1800` | longest a file may take; then the request is an error |
| `DARDCOLLECT_SERVICE_KAFKA_BOOTSTRAP` | none | broker address; required to serve |
| `DARDCOLLECT_SERVICE_KAFKA_GROUP` | `dardcollect-service` | consumer group; one consumer per group |
| `DARDCOLLECT_SERVICE_TOPIC_PREFIX` | empty | put in front of every topic name |
| `DARDCOLLECT_SERVICE_CREATED_BY` | `dardcollect-service` | `created_by` of the messages it publishes |
| `DARDCOLLECT_SERVICE_LOG_LEVEL` | `INFO` | log level |

Run: `python -m dardcollect.service` (needs `confluent-kafka`, which is not in `uv.lock`: the image installs it with a pinned `pip install`).

## 3. Image

`docker/Dockerfile` builds one image for GPU and CPU: the CUDA and TensorRT libraries are Python wheels in `uv.lock`, so the image needs only the host's NVIDIA driver (`docker run --gpus all`); without a GPU the models fall back to the CPU (a fallback already approved in `AGENTS.md`). It runs as a non-root user, keeps the handled ids and the heartbeat in `/state` and reads and writes the provenance root in `/data`. `confluent-kafka` is installed by a pinned `uv pip install` because it is not in `uv.lock`. The health check is `python -m dardcollect.service health`: it passes when the daemon touched its heartbeat in the last two minutes.

`docker/Dockerfile.cpu` is the CPU variant: 7.5 GB (2 GB of it the models), built and run 2026-12-07 inside the chain test of the ForenFake repository (`scripts/chain_check.py`, quality included). The CPU torch is installed first; otherwise a whisper dependency pulls the CUDA build and its NVIDIA wheels (the first version of the image was 13.6 GB for that reason).

`docker/Dockerfile` (GPU) was built and run on 2026-12-07 (RTX 4060, `--gpus all`): the TensorRT and CUDA providers load and `gend_crops --quality` produced crops and `quality.json` in the container. Two findings: the image is 34.6 GB, and the **first run took 17 minutes** because TensorRT builds an engine for each model; the engines are cached in `/app/.cache/trt_engines`, so **mount a volume on `/app/.cache`** or every container start pays it again. A cache directory that is not writable makes the TensorRT provider fail and fall back to CUDA (fixed: `/app/.cache` belongs to the app user).

## 4. Safety

The media volume is only read (a test compares the hashes of the media and the folder listing before and after). Paths are relative, plain and confined to the root. A file over the size or frame limits, a hash that does not match the one recorded at ingest, a corrupt video and a video with no face are errors, never a crop and never a guess. Biometric data (faces, landmarks) stay on the shared volume and never travel in a message or a log: the response holds references and hashes only.
