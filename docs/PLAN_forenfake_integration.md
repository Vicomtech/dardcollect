# Plan: DARDcollect as the preprocessing service of the ForenFake chain

Status: **approved by the user on 2026-12-08; in execution on branch `feat/forenfake-integration` (the order and the progress are in section 10).** Nothing here changes the batch pipeline on `main`.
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

Sources: the thesis (`../sid/Siddhant_s_Master_Thesis.pdf`, section 4.1.1, 4.2), the GenD code in `../glassfake/detector.py`, and the frozen detector outputs in `../forenfake/legacy/LR_GenD_testing`.

| Question | Answer | Evidence |
|---|---|---|
| Who did the face extraction | the GenD framework's own procedure | thesis p.29: "Face extraction follows the procedure adopted by the Generalizable Deepfake Detection framework" |
| Steps | videos to frames; facial landmarks; align; crop to a standard region; resize to the network input | thesis p.29 |
| Face detector | RetinaFace, insightface `buffalo_l/det_10g.onnx`, 640x640 input, detection threshold 0.5, NMS 0.4 | `glassfake/src/retinaface.py` `prepare_model` |
| Which face | the one with the largest box (or the one that overlaps a given mask most) | `detector.py` `process_video` |
| Alignment | 5 landmarks, partial affine fit (LMEDS) to the template eyes (0.34, 0.46) and (0.66, 0.46), nose (0.50, 0.64), mouth corners (0.37, 0.82) and (0.63, 0.82), with a context scale of 1.3 | `detector.py` `align_face` |
| Crop size | 256x256 is the default of `process_video`; the model then resizes to its 224 input with CLIP's own preprocessing | `detector.py`; `src/config.py` `img_size = 224` |
| Format | PNG, lossless, one file per frame | `detector.py` `cv2.imwrite` of `frame_XXXX.png` |
| Frames per video | **32, evenly spaced**: 6,525 of 6,529 Celeb-DF video folders hold exactly 32 frames, with original frame ids 0, 14, 29, 43, 58, 72... (a linear spacing), i.e. mode `fixed_num_frames` | `legacy/.../GenD_CLIP--CDFv2-whole-dataset/test_predictions.csv`, 208,909 rows |
| Videos | 6,529 folders: 5,639 deepfake and 890 genuine. The thesis' Table 4.1 counts 590 real videos, so the other 300 are most likely Celeb-DF's YouTube-real videos (inferred, not stated) | same file; `glassfake/config/datasets/CDFv2/test/YouTube-real.txt` exists |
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
3. **Detections are DARDcollect's own; RetinaFace is out of the design (decided 2026-12-07).** Landmarks come from YOLOX (person) and CigPose-m (the five points: both eyes, nose tip and mouth corners from the COCO-WholeBody face keypoints; the nose tip is index 53, corrected in profile version 1.1). No insightface weights, no extra model and no licence question.
   The profile applies GenD's *alignment* (a pure geometric step: 5-point template, scale 1.3, 256 px) to those landmarks. How good CigPose's five points are for this is what the equivalence study measures. `face_geometry.py` falls back to two eyes when the face keypoints are weak. **Decided 2026-12-07: frames with fewer than five confident landmarks are accepted and flagged** (`landmark_count` and `low_landmarks: true` in the crop sidecar and in `faces.json`); they are never aligned silently, the flag travels to the detector and to ForenFake as quality information, and the equivalence study reports their share and their effect on the score.
4. **Lossless crops for the profile** (PNG sequence, or FFV1): never an MP4 re-encode between the video and the detector.
5. **Frames**: `fixed_num_frames` with `num_frames = 32` by default, linear spacing, keyed by the original frame index, plus a `frames.json` mapping position to original frame id. ForenFake builds its temporal windows from the position among these frames.
6. **A service layer, not a rewrite**: a new package (`dardcollect/service/`) that calls the library modules (`docs/5-LIBRARY-API.md`) for one file at a time, with time and size limits, resumability by the existing `.done` and CSV idempotence, and no change to the batch CLIs.
7. **Sidecars are standalone and consumer-agnostic.** DARDcollect is used for other things (curation, other tools) and the chain may stop at the detector, so nothing specific to ForenFake goes into the core sidecars, and the `gend` profile is one profile among others: its parameters (32 linear frames, 256 px, scale 1.3) are profile settings, not hard-coded. ForenFake is one consumer: it reads a defined set of fields (`forenfake/docs/7-INPUTS-OUTPUTS.md` section 1.4). The profile adds a `profile` block and keeps `schema_version`; a contract test in each consumer reads a real sidecar of this service.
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

### P1. Fix the baseline without RetinaFace (3 days)
The yardstick is ForenFake's validated calibrations, which were built on the thesis' crops: no RetinaFace run is needed to use it. Ask the author whether a sample of the thesis' crops (PNG, with their source videos) still exists `[TO CONFIRM]`; if it does, crops can also be compared directly, if not, the study relies on the downstream measures only and says so.
Obtain raw Celeb-DF and DFFD data (or a sample) to run DARDcollect on. Write the profile specification from the facts of section 1 (template, scale, size, 32 linear frames, lossless) and the study protocol.
**Done when** the data location, the profile specification and the protocol are fixed and you have agreed the acceptance threshold.

### P2. The `gend` profile (4 days)
Alignment function (5 landmarks from DARDcollect's detections, template, scale 1.3, 256), `landmark_count` per frame and the `low_landmarks` flag (decision 3), lossless writer, 32 frames linear, `frames.json`, sidecar block, JSON Schema, tests on synthetic landmarks.
**Equivalence study** (with the detector's regression and ForenFake): crops against the thesis' crops if a sample exists (pixel difference after alignment), the share of frames with fewer than five confident landmarks, embeddings (cosine against the thesis' embeddings where the same frames exist), and the yardstick that matters: the Cllr of the existing DFFD and Celeb-DF calibrations when scoring items from the profile, against their bootstrap intervals. The acceptance threshold is agreed with you **before** the study is run.
**Done when** the study is run and its result is written, whichever way it goes; if the profile is not equivalent, ForenFake recalibrates on it and that is recorded, not hidden.

### P3. Quality on the same frames (2 days)
OFIQ and MagFace for every exported frame, joined by `frame_index`; contract test with ForenFake's adapter on a real output sample.
**Done when** `forenfake/forenfake/adapters/dardcollect.py` reads the new sidecars without change, or with a stated change on both sides.

### PT. Provenance and FAIR (2 days in this repository, after P3, plus 1.5 days to write the base contract here, shared with the other plans)
The detection metadata of this service follow the FAIR principles and the traceability this repository already has; section 7 says what is new. Tasks: `preprocessing_analysis` sidecar and schema; `sha256` in every parent link; the input hash verified and echoed; `profile`, `landmark_count`, alignment parameters and frame selection in the crop sidecar (`face_crop_schema.json` version bump, `schema_version` changed, golden check updated on this branch only); the hashed copy of the shared context checked by a test.
**Done when** the new sidecars validate at write, the golden check of the batch pipeline on `main` is unaffected, and the trace test of section 7 passes on this service's outputs.

### PF. Interface feedback to the platform and UI team (3 days, after P3)
The mockups (`03-prototypes`, screens 04 case detail and 05 analysis) show what the interface expects from import and preprocessing; some expectations need outputs this service does not produce yet, so the feedback precedes the freeze of the service contract in P4.
It needs a real run (a video with quality on the same frames, P3) so that the screens carry true values. Content and method: section 6.
- Deliverable: a short Word document in `forenfake/docs/feedback/` (a list of what the interface lacks, each with an annotated screenshot), generated with ForenFake's `feedback` extra; nothing is committed in this repository, so `uv.lock` and its dependencies do not change.
- The user sends it; nothing is sent from here.
- **Done when** every row of section 6 has a status (fits, small change, missing, decided elsewhere) and an owner, and the contract consequences are in the P4 task list.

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

About 29.5 days for P0 to P7 including PT and PF. If the equivalence study fails, add the time of recalibrating ForenFake on the new crops.

## 6. Interface feedback: what the mockups ask of import and preprocessing

Screens: **04 case detail** (*Add resource* "only ingests it into the case: a SHA-256 hash and a chain-of-custody timestamp are recorded, the original is never altered"; per-resource states *Not analyzed*, *Analyzing...*, *Assessment ready*)
and **05 analysis** (operating conditions panel, an evidence viewer with marks on the media, explainable indicators, a frozen configuration). Requirement codes are those of the RIG (`04-detector-rig`).

| # | The interface shows or requires | What this service must supply | Today | Proposal and owner |
|---|---|---|---|---|
| 1 | Ingest with SHA-256 and custody timestamp, the original never altered (04) | verify the hash of the file it reads, echo `input_sha256` in every sidecar and response, never write into the media folder | FAIR sidecars with UUID chain and a `producer` block; no input hash echoed `[TO CONFIRM]` | the platform hashes on upload; this service verifies and echoes it; the media volume is mounted read-only and a test proves nothing is written there |
| 2 | Upload in several formats, batch upload queued (VNF2, VNF3, IMNF-02, IMNF-03) | accepted formats list, a clear per-format error, a queue with limits | batch over a corpus, no per-request queue | P4: format list and limits in the response; one GPU job at a time, queue position in progress events |
| 3 | Per-resource states and progress (04) | progress events per stage (decode, person detection, face tracking, crops, quality) with a percentage | per-stage CSV logs only | P4: progress body as in the platform's draft (`progress_type`, `queue_position`, `progress`) |
| 4 | Define video segments and analyse each (VF21, VF23 MUST; AUD-006 for audio) | crops and quality per requested segment, keys that carry original frame and time | whole clips | optional `params.segments`; `frames.json` maps position to original frame and time |
| 5 | Operating conditions panel; insufficient-quality outcome (05; IMF-12 MUST) | the **measurements** per frame and per file (OFIQ unified score, sharpness, compression artefacts, pose, occlusion; MagFace) so the UI can draw quality over time | OFIQ 7-D and MagFace on a stride | P3: quality on every exported frame. This service gives measurements, **never a verdict**: ForenFake sets no quality thresholds and the rule that decides "inconclusive" is open (`[TO CONFIRM]` with the partners). The UI needs plain-language names for each measure |
| 6 | Evidence viewer with marks on the media (05) | per frame: face boxes, landmarks and track id, so the UI can overlay them; a crop gallery | boxes and keypoints in sidecars, no viewer contract | a `faces.json` per file (bbox, five landmarks, track id, per frame). The mockups do not show it: propose a crop gallery screen |
| 7 | *Which person is analysed*: a video can hold several faces | the list of face tracks with a preview and an id, and the chosen track in the request | person clips and tracker exist; no selection in the mockups | **missing in the mockups**: add a "choose the person" step before analysis; default behaviour (largest face, as the thesis did) stated and recorded |
| 8 | File metadata on import, timestamps, device, formats (GEN-026 COULD) | extracted metadata (container, codec, resolution, duration, EXIF where present) | partly in the FAIR sidecar | an `ffprobe` and EXIF block in the response; location data filtered unless the case needs it `[TO CONFIRM]` (privacy) |
| 9 | Video with audio: extract audio and video as separate samples, analyse only one (AUD-001, AUD-003, AUD-004 MUST) | a WAV for the audio chain (16 kHz mono) beside the video crops | `extract_audio_from_clips` exists (batch) | expose it in the service: one request, two outputs, so the audio detector chain starts from the same file |
| 10 | Reference samples (the `reference` flag of a file in the request) | process the reference with **the same profile** as the questioned file | n/a | enforce by design: one profile id per request, recorded in the response; mixed profiles are refused |
| 11 | "A result within a reasonable timeframe" (VNF1, IMNF-01 SHOULD) | expected duration per minute of video | not measured per request | measure on GPU and CPU in P4 and P6 and report it |
| 12 | A frozen configuration that a re-run must reproduce (05) | configuration hash and model versions in the response | `producer` block has commit, config hash and models | echo it in the response; determinism test on the profile |

The contract consequences that follow (to P4): `input_sha256` echoed, `faces.json` and `frames.json`, quality on every exported frame, optional `params.segments` and `track_id`, progress stages, the profile id on every file, and the metadata block. Each is added to the proposal of section 4 and to this service's own schemas; the consumers (the detector, ForenFake) adapt and test against them.

## 7. FAIR principles and traceability

Requirement (2026-12-07): the detection and forensic-analysis metadata follow the FAIR principles and are traceable, as this repository's are. The full chain is in `forenfake/docs/DETECTOR-PLAN.md` section 5. **This repository owns the base of the contract** (common fields, JSON-LD context, shape of a parent link, producer block) because it is always first in the chain, already has it, and is used without the detector or ForenFake (curation); the detector owns `detection_analysis` and ForenFake `forensic_analysis`. A reader needs only `uuid`, `file` and `sha256` to follow a link, so any later layer can be absent. The written base (`PROVENANCE-CONTRACT.md`) is written here, in phase PT.

What already exists here and stays (`docs/3-ANNOTATIONS.md`, `docs/DESIGN_metadata_contract.md`): a v4 `uuid` per artifact, `schema_version` with JSON Schema validation at write, the shared JSON-LD `@context` (Dublin Core and PROV-O), `parent_*` links, the `producer` block (commit, configuration hash, model files with SHA-256), CSV event logs whose row `uuid` is the sidecar's uuid, ISO 8601 UTC timestamps, open formats.

What is new for the service mode:

| Item | Why | Note |
|---|---|---|
| `sha256` in every parent link | a link that can be verified, not only followed | additive; sidecars of `main` keep working |
| The input file's SHA-256, verified when read and echoed in the response and every sidecar | chain of custody from the platform's ingest (screen 04 records a SHA-256 at upload) to the crops | `docs/DESIGN_metadata_contract.md` deferred "the input-hash part of Phase 4 pending a cost decision": **decided 2026-12-07: required in service mode** (one pass over the file is small next to a GPU job) |
| `preprocessing_analysis.json` per request | the request-level record: input hash, profile, parameters, outputs with uuid and SHA-256, producer, timings | new schema `preprocessing_analysis_schema.json` |
| `profile`, `landmark_count`, alignment parameters, frame selection in the crop sidecar | a crop can be reproduced and the detector can refuse a crop of the wrong profile | `face_crop_schema.json` gets a new `schema_version` |
| `faces.json` and `frames.json` as FAIR sidecars | the viewer and ForenFake read them; they are evidence too | schemas validated at write |
| The platform's `analysis_id`, `case_id`, `message_id` recorded as plain fields | the platform's records and this chain can be joined | the artifact uuid stays this service's own |

**FAIR is not open data.** Questioned evidence is restricted case material: the metadata follow FAIR, the media, the faces and the quality values do not leave the case. Face boxes, landmarks and quality per person are biometric data: same access as the media, references instead of values in Kafka messages, retention follows the case `[TO CONFIRM]`.
**Acceptance: the trace test, by boundary.** This repository tests media to crops in its own CI, without the detector or ForenFake; the detector tests crops to detection and ForenFake detection to forensic result; the full chain runs in a compose test (P6). Every link resolves, every SHA-256 matches, every sidecar validates, every producer block names a commit and hashed models; a changed crop or a missing parent must fail naming the broken link.

## 8. Risks

| Risk | Consequence | Mitigation |
|---|---|---|
| Crops not equivalent to the thesis' | the validated calibrations do not apply | P2 study first; recalibrate if it fails; never mix silently |
| Lossy MP4 between video and detector | compression artefacts change the embeddings | lossless profile (decision 4) |
| CigPose's five landmarks less accurate than a dedicated face detector's | misaligned crops, embeddings off the validated domain | `landmark_count` per frame, frames below five accepted and flagged (`low_landmarks`), the equivalence study decides; no silent fallback |
| Schema change breaks `main`'s golden check or ForenFake's reader | silent loss or a red gate | additive fields, a `schema_version` bump, the golden check run on the branch, a contract test in both repositories |
| Biometric metadata in sidecars | data-protection exposure | same access as the media, references not values in messages, retention decided `[TO CONFIRM]` |
| No raw Celeb-DF or DFFD on this machine | P1 and P2 cannot be done | ask where the data is `[TO CONFIRM]`; the sample images in `glassfake/datasets` are already aligned and do not test the extraction |
| ENG does not want preprocessing online | service has no client in the platform | it still serves the demo and the offline curation; the topic proposal is cheap to drop |
| GPU only on some machines | slow or impossible CI for the GPU path | CPU image for tests, GPU gates manual |
| Changing the sidecar schema breaks ForenFake's reader | silent loss of quality data | decision 7: contract test in both repositories, `schema_version` bump |

## 9. Decisions needed

1. Are the raw Celeb-DF and DFFD data (or a sample) available on this machine, and where? Who can tell the exact extraction command of the thesis?
2. ~~Frames with fewer than five confident landmarks~~ answered 2026-12-07: accept and flag them (decision 3).
3. Is preprocessing part of the online flow (service with Kafka) or only an offline curation tool? It decides whether P4 is needed for the platform or only for the demo.
4. The equivalence threshold of P2: the proposal is "the Cllr of the existing calibrations stays within its bootstrap interval"; do you want something stricter?
5. Where do the three services run in the first deployment (same host with a shared disk, or separate), and is a GPU available there?
6. Who sends the interface feedback (section 6) to the platform and UI team, and by when? It should precede the freeze of the service contract in P4.
7. The missing "choose the person" step (row 7 of section 6) changes the case flow: do you want it raised with the UI team as a requirement?
8. Provenance (section 7): ~~input hash required in service mode~~ answered 2026-12-07: yes. Contract ownership clarified 2026-12-07: each piece owns what it writes and this repository owns the base. Retention and access rules of the biometric metadata: delegated to the assistant, provisionally the most restrictive rule (same access as the media, references not values in messages, retention tied to the case); to be confirmed with the data-protection officer.

## 10. Progress log

Baseline of the gates on this branch, recorded 2026-12-07 on Windows before any change of this plan (P0 criterion):
ruff check and format, import-linter, `quality_gates.py` and `validate_harness.py` green; `ty` 4 errors and pytest 3 failures, all Windows-only and in tests (the Unix `resource` module, CRLF in a config-hash test), fixed in `eaa4b26` (pytest then 346 passed, 1 skipped);
objective gate (fresh): pipeline EXIT 0 and golden 0 hard-fail (about 2.3 minutes, RTX 4060). Linux was not exercised.

| Phase | Date | State | Evidence |
|---|---|---|---|
| P0 intake and baseline | 2026-12-07 | done | baseline above; design docs [DESIGN_gend_profile.md](DESIGN_gend_profile.md), [DESIGN_equivalence_study.md](DESIGN_equivalence_study.md), [DESIGN_preprocessing_service.md](DESIGN_preprocessing_service.md), [PROVENANCE-CONTRACT.md](PROVENANCE-CONTRACT.md) |
| PT base contract | 2026-12-07 | **partly done**: contract, four schemas, verifier and negative tests exist (`9f2edd2`); no writer emits the new fields yet and layers 2 and 3 are validated on synthetic chains only | `tests/test_provenance_contract.py` |
| P1 baseline without RetinaFace | 2026-12-07 | **partly done**: profile specification and study protocol written; **blocked on the user** for raw Celeb-DF and DFFD data (not found on this machine), the thesis extraction command and the acceptance threshold | section 5 P1 criterion needs all three |
| P2 `gend` profile, implementation | 2026-12-07 | **done** (geometry, extraction, sidecar; real run on the fixture video: 20 of 32 frames gave a crop, 3 flagged) | `2676a57`, `0332519`; crop pixel-identical to GenD's `align_face` for the same landmarks |
| P2 equivalence study | 2026-12-07 | **not run, blocked on the user** (data, thesis command, threshold). A pilot on 12 sample crops is **negative or at least a warning**: cosine to the original crop 0.60 to 0.90 with CigPose landmarks, against 0.94 to 0.98 for resampling alone and 0.99+ for the detector's own noise floor; see the pilot section of [DESIGN_equivalence_study.md](DESIGN_equivalence_study.md) | not a result of the study |
| PF interface feedback | 2026-12-07 | **document ready, not sent** (the user sends it); every row of section 6 has a status and an owner: 1 fits (row 10, by design), 9 small change, 2 missing (rows 6 and 7, absent from the mockups), 0 decided elsewhere | `DARDcollect_UI_feedback.docx` in the ForenFake repository, `docs/feedback/` (rewritten 2026-12-09 as a short portrait list). Contract consequences are in the P4 list. Not rendered to PDF for a visual check |
| P4 service | 2026-12-07 | **done** (in-memory tests and a real Kafka test) | `423efd8`, `73054c9` |
| P5 Docker and CI | 2026-12-07 | **partly done**: CPU image built and run in the chain test; GPU image not run; compose example is in the ForenFake repository (`deploy/chain`); `.gitlab-ci.yml` written, not run (needs login) | `1a5a1b0`, `Dockerfile.cpu` |
| P6 chain end to end | 2026-12-07 | **done for the CPU path**: `scripts/chain_check.py` in ForenFake, CHAIN OK; P3 (quality on the same frames) and PT writers for OFIQ not done, so `quality_file_ids` is empty | |
| GitLab CI | 2026-12-07 | **green** on `6a2d805` after two fixes (no NVIDIA wheels on the shared runner; a test that depended on directory order). The branch is pushed to GitHub (the canonical remote) and to the GitLab mirror | pipeline #3166375180 |
| P3 quality on the same frames | 2026-12-07 | **done**: `dardcollect/gend_quality.py` renders the OFIQ crop from the same keypoints of each selected frame and measures it (OFIQ measures and MagFace); `quality.json` (`face_quality` contract artifact) is listed in the crop set and traced; the service exposes it in `quality_file_ids` (`DARDCOLLECT_SERVICE_QUALITY`); ForenFake's adapter reads it. Real run with the models on a clip: frames with a face too small or eye scores below the threshold are `measured: false`, not guessed (on the 320 px clip none could be measured; on the full-resolution clip 1 of 4) | tests in `tests/test_gend_crops.py`, `tests/test_service.py`; ForenFake `tests/test_detector_contract.py` |
| P5 GPU image | 2026-12-08 | **done**: built (34.6 GB) and run with `--gpus all`; quality and crops produced; first run 17 min for TensorRT engines (volume for the cache needed); the detector's GPU image also run (cuda device, same score as the host) | see docs/8-SERVICE.md section 3 |
| P2 equivalence study, pilot 2 | 2026-12-08 | **negative-to-inconclusive, still not the study**: with the data on this machine, GenD's own RetinaFace pipeline and the `gend` profile were compared on 32 sample crops: A against B median cosine 0.89 (below resampling noise 0.94 to 0.98); both are equally far from the original (0.79 and 0.80), so pilot 1's warning about CigPose is withdrawn; on the only real-person clip RetinaFace found 0 of 32 faces and the profile 20 of 32. The Cllr measure on the Celeb-DF and DFFD calibrations needs the raw frames, which the user could not point to (only the legacy embeddings and 32 aligned samples exist here) | DESIGN_equivalence_study.md, `scripts/studies/` |
| P2 equivalence study (real) | 2026-12-08 | **done, negative**: on a Celeb-DF v2 subset (313 videos, 3 identities, third-party Kaggle copy) 99.8 % of the frames gave a crop, but the Cllr of the legacy and the new embeddings differ by identity in opposite directions (0.493 vs 0.261, 0.279 vs 0.434, 0.274 vs 0.280); the proposed criterion is not met; the profile must not be used with the existing calibrations; recalibrate on its own output | DESIGN_equivalence_study.md section "Study run", ForenFake `docs/studies/` |
| PT writers in the batch, faces.json | 2026-12-08 | **done**: parent links of face crop, quality annotation, transcription and frame carry the SHA-256 (schema 1.1, loud failure if the parent cannot be read); the verifier resolves bare names; real fixture outputs trace quality, crop, clip and a changed parent is named; the objective gate passed fresh; `faces.json` (box and landmarks per frame) is written beside each crop set and exposed in the response | `tests/test_provenance_contract.py`, `tests/test_gend_crops.py` |
| P4 service extras | 2026-12-08 | **done**: `params.segments` (one crop set per segment), `params.person_rank` (no tracker: a rank per frame, not an identity), `params.audio` (16 kHz mono WAV, hashed in the record), `media` block read with ffmpeg without location data, progress with `stage` and a percentage that never goes back | `tests/test_service.py` |
| P7 hardening and release | 2026-12-08 | **done**: failure injection (`tests/test_service_failures.py`), real-model load test (0.43 requests/s, 2.4 GB peak, 0 errors in 30), `pip-audit` (seven packages upgraded in `uv.lock`; `pillow` and `onnx` open), `docs/9-OPERATIONS.md`, `CHANGELOG.md`, `docs/AUDIT-2026-12-08.md`; recalibration on Celeb-DF v2 gend crops done in ForenFake (validated, small sample) | see the audit |
| P4 tracker in the service | 2026-12-09 | **done**: `dardcollect/gend_tracks.py` runs the batch pipeline's OC-SORT `PersonTracker` over the video or segment (at most 600 frames, stride beyond that); `params.tracks`, `params.track_id`; `track_id` per face and `tracks` in `faces.json`; `tracks` (no boxes) in the response; tested on a scripted two-person video and on real Celeb-DF videos | `tests/test_gend_tracks.py`, `tests/test_service.py`, docs/8-SERVICE.md |
| Detector renamed | 2026-12-09 | The detector module is now **GlassFake** (repository and folder `glassfake`, previously `deepfake-detector`); references in this repository were updated. The `gend` crop profile keeps its name. | `../glassfake/CHANGELOG.md` |
