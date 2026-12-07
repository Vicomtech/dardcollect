# DESIGN — the `gend` crop profile

**Status:** implemented 2026-12-07 (`dardcollect/gend_profile.py`, `dardcollect/gend_crops.py`; phase P2 of [PLAN_forenfake_integration.md](PLAN_forenfake_integration.md)); **equivalence not yet shown**. The crop is pixel-identical to GenD's own `align_face` for the same landmarks (tested); how good CigPose's five points are is what the study measures. Facts below come from the plan, section 1, with their evidence.

## Problem

The embedding route of ForenFake rests on calibrations built from GenD's own face crops (RetinaFace, 5-landmark alignment, scale 1.3, 256 px PNG, 32 evenly spaced frames per video).
DARDcollect's crops are OFIQ 616×616 with a face about 25 % smaller, stored as lossy MP4, from YOLOX and CigPose. Embeddings from them are outside the domain the calibrations were validated on, with no visible error.

## What is added

A profile `gend`, **beside** the OFIQ crops (batch behaviour on `main` stays byte-identical). It is one profile among others: its parameters are profile settings, not constants.

| Parameter | Value | Evidence |
|---|---|---|
| landmarks | five points (both eyes, nose tip, mouth corners) taken from CigPose's COCO-WholeBody face keypoints; frames with fewer than five confident landmarks are accepted and flagged `low_landmarks: true` with `landmark_count` | decision of 2026-12-07; never aligned silently |
| template | eyes (0.34, 0.46) and (0.66, 0.46), nose (0.50, 0.64), mouth corners (0.37, 0.82) and (0.63, 0.82) | `deepfake-detector/detector.py` `align_face` |
| fit | partial affine, LMEDS | same |
| context scale | 1.3 | same |
| size | 256×256 | `process_video` default |
| storage | PNG sequence, lossless; never an MP4 re-encode between video and detector | decision 4 of the plan |
| frames | `fixed_num_frames = 32`, linear spacing, keyed by the original frame index; `frames.json` maps position to original frame id | 6,525 of 6,529 legacy folders hold 32 frames |
| face chosen | the largest box, as the thesis did; the chosen track is recorded | `detector.py` `process_video` |

## Architecture

New module `dardcollect/gend_profile.py` (pure geometry, CPU, tested on synthetic landmarks) called by the service layer; a profile block in the crop sidecar; no new pipeline stage in the batch.
Resumability: the service is per request; outputs are written to a temporary name and renamed.

## FAIR impact

New sidecar fields (`profile`, `landmark_count`, `low_landmarks`, alignment parameters, frame selection), `schema_version` bump, golden check updated on this branch only. Contract: [PROVENANCE-CONTRACT.md](PROVENANCE-CONTRACT.md).

## Test plan

Unit tests with synthetic landmarks (template maps onto itself, scale, flags). The **equivalence study** (does it reproduce the validated domain) needs raw Celeb-DF and DFFD frames and an acceptance threshold agreed with the user; until both exist the study is **not run** and the profile must not be used with the existing calibrations as evidence.
Protocol: [DESIGN_equivalence_study.md](DESIGN_equivalence_study.md).
