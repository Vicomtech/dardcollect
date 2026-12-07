# Plan: DARDcollect as the preprocessing service of the ForenFake chain

Status: **proposal, on branch `feat/forenfake-integration`, not approved, nothing implemented.** Nothing here changes the batch pipeline on `main`.
Written 2026-12-07 together with the ForenFake side: `forenfake/docs/DETECTOR-PLAN.md` (the detector), `forenfake/docs/8-KAFKA-PROTOCOL.md` (the contract) and `forenfake/docs/SIBLINGS.md`.
Items marked `[TO CONFIRM]` need a decision or a fact that is not in the repositories.

The chain to build, each piece in its own Docker image and talking over Kafka:

```mermaid
flowchart LR
  P[Platform<br/>case, expert] -->|preprocessing_request| D[DARDcollect service<br/>face crops + quality]
  D -->|preprocessing_response<br/>crop references| P
  P -->|video_request<br/>crop references| G[Deepfake detector<br/>GenD]
  G -->|video_response<br/>embedding_file_id<br/>preprocessing_file_id| F[ForenFake casework<br/>LR]
  D -. crops, sidecars .-> V[(shared volume)]
  V -. read-only .-> G
  V -. read-only .-> F
  G -. embeddings .-> V
```

## 1. How the thesis preprocessed (what could be established)

Sources: the thesis (`../sid/Siddhant_s_Master_Thesis.pdf`, section 4.1.1, 4.2), the GenD code in `../deepfake-detector/detector.py`, and the frozen detector outputs in `../forenfake/legacy/LR_GenD_testing`.

| Question | Answer | Evidence |
|---|---|---|
| Who did the face extraction | the GenD framework's own procedure | thesis p.29: "Face extraction follows the procedure adopted by the Generalizable Deepfake Detection framework" |
| Steps | videos to frames; facial landmarks; align; crop to a standard region; resize to the network input | thesis p.29 |
| Face detector | RetinaFace, insightface `buffalo_l/det_10g.onnx`, 640x640 input, detection threshold 0.5, NMS 0.4 | `deepfake-detector/src/retinaface.py` `prepare_model` |
| Which face | the one with the largest box (or the one that overlaps a given mask most) | `detector.py` `process_video` |
| Alignment | 5 landmarks, partial affine fit (LMEDS) to the template eyes (0.34, 0.46) and (0.66, 0.46), nose (0.50, 0.64), mouth corners (0.37, 0.82) and (0.63, 0.82), with a context scale of 1.3 | `detector.py` `align_face` |
| Crop size | 256x256 is the default of `process_video`; the model then resizes to its 224 input with CLIP's own preprocessing | `detector.py`; `src/config.py` `img_size = 224` |
| Format | PNG, lossless, one file per frame | `detector.py` `cv2.imwrite` of `frame_XXXX.png` |
| Frames per video | **32, evenly spaced**: 6,525 of 6,529 Celeb-DF video folders hold exactly 32 frames, with original frame ids 0, 14, 29, 43, 58, 72... (a linear spacing), i.e. mode `fixed_num_frames` | `legacy/.../GenD_CLIP--CDFv2-whole-dataset/test_predictions.csv`, 208,909 rows |
| Videos | 6,529 folders: 5,639 deepfake and 890 genuine. The thesis' Table 4.1 counts 590 real videos, so the other 300 are most likely Celeb-DF's YouTube-real videos (inferred, not stated) | same file; `deepfake-detector/config/datasets/CDFv2/test/YouTube-real.txt` exists |
| What the detector keeps | the **L2-normalised 1024-d vector before the final linear layer** (CLIP-L/14 pooled output), float32; unit norm verified in the saved NPZ | thesis 4.2.2; `src/heads/head.py` `l2_embeddings`; norms 1.0 in `test_features.npz` |

What could **not** be established, and has to be asked of the author or found in the original run logs `[TO CONFIRM]`:
the exact `target_size` and `num_frames` command used for Celeb-DF; whether DFFD images were re-aligned or used as shipped (they come pre-aligned); the weights revision of `GenD_CLIP_L_14`; the raw Celeb-DF and DFFD data (the legacy paths point to a server, `/media/data/home_folders/VICOMTECH/ssatyanaik/datasets`).

## 2. How DARDcollect differs today (the gap)

| Aspect | Thesis / GenD | DARDcollect on `main` |
|---|---|---|
| Detector | RetinaFace det_10g, 5 landmarks | YOLOX-tiny (person) then CigPose-m (133 keypoints); up to 5 landmarks taken from them (`face_geometry.py`) |
| Framing | the template with scale 1.3 (computed from `align_face`): eyes at 47 % of the height, nose 61 %, mouth corners 75 %; eye distance 24.6 % of the width | OFIQ canonical 616x616: eyes at y 272 (44 %), nose 336 (55 %), mouth 402 (65 %); eye distance 113 px, 18.3 % of the width. **The face is about 25 % smaller in the frame** (ratio 0.75) and sits differently in it |
| Storage | PNG frames | MP4 crops (lossy, re-encoded); PNG frames are cut from those MP4s |
| Frames | 32 evenly spaced per video | every frame of the clip, quality on a stride |
| Mode | one-off batch over a dataset | batch over an Archive.org corpus, resumable, no on-demand entry |
| Quality | none | OFIQ 7-D and MagFace per sampled frame, FAIR sidecars with JSON Schema |
| Packaging | uv, Python 3.12 only, CUDA 12.1 wheels, GPU objective gate by hand | no Docker, no Kafka; CI on GitHub Actions (CPU gates only) |

**Consequence.** Embeddings computed from DARDcollect's current crops are *not* the embeddings on which the ForenFake calibrations (DFFD, Celeb-DF) were built:
different detector, different framing, lossy compression. Using them with those calibrations would put the evidence out of its validated domain without any visible error.
Either DARDcollect produces thesis-equivalent crops (this plan), or ForenFake recalibrates on the new crops. Both need a measurement, not an assumption.

## 3. Design decisions (recommendation first)

1. **One service run produces two things from the same detections**: GenD-profile crops for the detector, and OFIQ quality for the *same frames* for ForenFake's applicability rule.
   ForenFake joins them by `frame_index`; today quality exists only on a stride, which would leave embedded frames without quality.
2. **A `gend` profile, added beside the OFIQ crops, not instead of them.** Batch behaviour on `main` stays byte-identical; the existing objective gate (fixture run and golden compare) must stay green.
3. **Landmark source decided by measurement.** Option A: use RetinaFace `det_10g` in the profile (exact reproduction; adds a model whose weights licence must be checked, insightface weights are research-only `[TO CONFIRM]`).
   Option B: derive the five landmarks from CigPose (no new model; needs the equivalence study to pass). Implement the alignment once, take the landmarks from either source behind a config key.
4. **Lossless crops for the profile** (PNG sequence, or FFV1): never an MP4 re-encode between the video and the detector.
5. **Frames**: `fixed_num_frames` with `num_frames = 32` by default, linear spacing, keyed by the original frame index, plus a `frames.json` mapping position to original frame id. ForenFake builds its temporal windows from the position among these frames.
6. **A service layer, not a rewrite**: a new package (`dardcollect/service/`) that calls the library modules (`docs/5-LIBRARY-API.md`) for one file at a time, with time and size limits, resumability by the existing `.done` and CSV idempotence, and no change to the batch CLIs.
7. **Sidecars stay the contract with ForenFake.** ForenFake reads a defined set of fields (`forenfake/docs/7-INPUTS-OUTPUTS.md` section 1.4); the profile adds a `profile` block and keeps `schema_version`. A contract test in both repositories reads a real sidecar of this service.
8. **Orchestration by the platform (recommended).** The platform sends `preprocessing_request`, gets `preprocessing_response` with crop references, then sends `video_request` to the detector with those references. This matches ENG's request/response triples per modality.
   The alternative, the detector listening to preprocessing responses, couples two services. Whether preprocessing is part of the online flow at all is still open question 5 of `forenfake/docs/REFERENCE-PLATFORM-KAFKA.md` `[TO CONFIRM]` with ENG; topic names `preprocessing_request`, `preprocessing_progress`, `preprocessing_response` are our proposal.
9. **Branch and commit policy.** All work on `feat/forenfake-integration`. The assistant may commit on branches other than `main` (user's permission, 2026-12-07), **never pushes** and never touches `main`; merging is the user's decision after review. Each feature starts with a one-page design doc (`docs/DESIGN_*.md`) as `FEATURE_WORKFLOW.md` asks, and each commit lists its gates.

## 4. Message proposal (all `[TO CONFIRM]` with ENG)

Request (`preprocessing_request`, `USER` or `SYSTEM`, entity `video`): `analysis_id`, `requested_tools` (`{name: "face_crops", version}`), `file_list` (`path`, `reference`), optional `params` (`profile`, `num_frames`).
Response (`preprocessing_response`, `TOOL`, `CREATE`): `analysis_id`, `error`, `message`, `tool_name`, `tool_version`, `analysis_results[]` with `file_path`, `crop_file_ids[]` (relative paths on the shared volume), `sidecar_file_ids[]`, `quality_file_ids[]`, `profile`, `frames_file_id`.
Header as in `forenfake/docs/REFERENCE-PLATFORM-KAFKA.md` section 3; case as the Kafka key; at-least-once with idempotence by `message_id`, as ForenFake does.
A face not found, a corrupt file or an unsupported size is `error: true` with a message; never a crop of something that is not a face.

## 5. Phases

Working days for one person, rough, assuming no partner blocks. GPU gates stay manual as `AGENTS.md` says, on a CUDA machine.

### P0. Intake and baseline (1.5 days)
Split this plan into `docs/DESIGN_*.md` one-pagers (profile, service, contract); record the starting state of every gate on the branch; confirm the branch policy; MEMORY.md and cycle log as the closure rule asks.
**Done when** the baseline gates are written down and the design docs are reviewed.

### P1. Reproduce the thesis preprocessing (3 days)
Obtain raw sample videos (Celeb-DF) and the author's command `[TO CONFIRM]`. Run GenD's `detector.py` as the reference implementation (vendored under `reference/` with the MIT notice, not imported by the service) on a fixed sample and keep the crops as the baseline.
**Done when** the reference crops reproduce the legacy folder layout and frame ids for the sample videos.

### P2. The `gend` profile (4 days)
Alignment function (5 landmarks, template, scale 1.3, 256), landmark source behind a config key (decision 3), lossless writer, 32 frames linear, `frames.json`, sidecar block, JSON Schema, tests on synthetic landmarks and on the reference sample.
**Equivalence study** (with the detector's regression and ForenFake): crops against the reference crops (landmark distance, pixel difference), embeddings (cosine between the two routes), and the yardstick that matters: the Cllr of the existing DFFD and Celeb-DF calibrations when scoring items from the profile, against their bootstrap intervals. The acceptance threshold is agreed with you **before** the study is run.
**Done when** the study is run and its result is written, whichever way it goes; if the profile is not equivalent, ForenFake recalibrates on it and that is recorded, not hidden.

### P3. Quality on the same frames (2 days)
OFIQ and MagFace for every exported frame, joined by `frame_index`; contract test with ForenFake's adapter on a real output sample.
**Done when** `forenfake/forenfake/adapters/dardcollect.py` reads the new sidecars without change, or with a stated change on both sides.

### P4. The service (5 days)
On-demand entry point for one file and profile; Kafka daemon (`preprocessing_request`), in-memory broker for tests (as ForenFake's), idempotence, restart safety, dead letter, progress; shared-volume reader (read-only media) and writer (temporary name then rename), confined paths; limits (file size, duration, frames, time); one GPU job at a time; audit with hashes; environment variables documented and checked by a docs test; security tests.
**Done when** the in-memory tests cover order, errors, restart and duplicates, and a Docker Kafka test passes locally.

### P5. Docker and CI (3 days)
GPU image (CUDA 12.1 runtime, torch cu121, `uv sync --frozen`, Python 3.12) and a CPU image for CI; non-root; weights in a volume with SHA-256 check; healthcheck. Compose example with Kafka, this service, the detector and ForenFake.
CI: today GitHub Actions runs CPU gates; the repository also has a GitLab remote (`develop`). Add a GitLab pipeline with the same CPU gates plus a docker build; GPU gates remain manual and are recorded in the commit message.
**Done when** the images build in the runner and the compose example starts with healthy services.

### P6. The chain, end to end (3 days)
Compose test: media file, preprocessing, detector, ForenFake answer, on a small real sample; contract tests in both repositories; ForenFake `demo/` using the real chain; ForenFake docs updated (findings `S-001`, `S-002`).
**Done when** a change to a field in either repository fails a test in the other.

### P7. Hardening and release (3 days)
Load test, `pip-audit`, failure injection (GPU out of memory, corrupt video, broker down), operations guide, release notes, a requirement-by-requirement audit like ForenFake's.

About 24.5 days for P0 to P7. If the equivalence study fails, add the time of recalibrating ForenFake on the new crops.

## 6. Risks

| Risk | Consequence | Mitigation |
|---|---|---|
| Crops not equivalent to the thesis' | the validated calibrations do not apply | P2 study first; recalibrate if it fails; never mix silently |
| Lossy MP4 between video and detector | compression artefacts change the embeddings | lossless profile (decision 4) |
| insightface weights licence (research only) | cannot be deployed | check in P0; option B (CigPose landmarks) if refused |
| No raw Celeb-DF or DFFD on this machine | P1 and P2 cannot be done | ask where the data is `[TO CONFIRM]`; the sample images in `deepfake-detector/datasets` are already aligned and do not test the extraction |
| ENG does not want preprocessing online | service has no client in the platform | it still serves the demo and the offline curation; the topic proposal is cheap to drop |
| GPU only on some machines | slow or impossible CI for the GPU path | CPU image for tests, GPU gates manual |
| Changing the sidecar schema breaks ForenFake's reader | silent loss of quality data | decision 7: contract test in both repositories, `schema_version` bump |

## 7. Decisions needed

1. Are the raw Celeb-DF and DFFD data (or a sample) available on this machine, and where? Who can tell the exact extraction command of the thesis?
2. Option A (RetinaFace) or B (CigPose landmarks) as the starting point? A reproduces the thesis exactly but needs a weights-licence check.
3. Is preprocessing part of the online flow (service with Kafka) or only an offline curation tool? It decides whether P4 is needed for the platform or only for the demo.
4. The equivalence threshold of P2: the proposal is "the Cllr of the existing calibrations stays within its bootstrap interval"; do you want something stricter?
5. Where do the three services run in the first deployment (same host with a shared disk, or separate), and is a GPU available there?
