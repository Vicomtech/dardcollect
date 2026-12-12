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
| template | eyes (0.34, 0.46) and (0.66, 0.46), nose (0.50, 0.64), mouth corners (0.37, 0.82) and (0.63, 0.82) | `glassfake/detector.py` `align_face` |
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

## Revision 1.1 (2026-12-10): the nose point comes from the nose tip keypoint

**Problem.** Version 1.0 took the template's nose point from COCO-133 index 0. In CigPose's output that point lies between the eyebrows, above eye level, and in some frames it jumps far away (one frame of a Celeb-DF v2 clip put it on the chest). The nose tip of the face keypoints is dlib 30, which is index 23 + 30 = 53.

**Evidence.** Four Celeb-DF v2 fakes, 12 frames each, with the profile's own destination points and the same LMEDS fit. Distance of the nose point from its template position in the 256 px crop: index 0 median 26 to 44 px and maximum 38 to 182 px; index 53 median 2 to 14 px and maximum 3 to 25 px. Eyes and mouth corners were already within a few pixels. The crops looked right because the fit is robust, but the nose point still took part in the alignment.

**Change.** `KEYPOINT_INDICES = (2, 1, 53, 71, 77)` and `GendProfile.version = "1.1"`. The crops change slightly, so a crop set made with 1.0 is not equivalent to one made with 1.1 and must not be mixed in one calibration. Test: `test_keypoints_map_to_the_template_order` fails if the body nose is taken again.

**FAIR impact.** The profile block of the crop sidecar carries `version`; nothing else changes in the schema.

**Batch alignment, changed 2026-12-12.** `face_geometry.py` (`_KPT_NOSE`) built the OFIQ and ArcFace alignments of the batch pipeline, and the OFIQ quality of the `gend` frames (`gend_quality.py`), from the same index 0. Measured on 144 frames of 12 Celeb-DF v2 videos with the `ofiq` destination points: nose distance from its destination on the 616 px canvas, index 0 median 49 px (90th percentile 182, maximum 525), index 53 median 19 px (90th percentile 35, maximum 45); the crop corners move by a median of 7 px (1.1 %), 90th percentile 47 px, maximum 143 px. `_KPT_NOSE` is now 53. `pipeline_utils.py` keeps the body nose (index 0) on purpose: it only checks that the head is visible and not in sharp profile, which is what that keypoint means.

Effect on the fixture (a fresh objective gate before and after, same machine): the video crop `_test_short_00m07s-00m22s_face_6` now has a MagFace score of 8.0624 against the filter threshold 8.0 and passes (before: 0 of 5 video crops passed), so the `frames` stage ran and added 456 sidecars; the two image crops go from 27.0599 to 28.3842 and from 31.2757 to 32.3183. Three crops and one clip only show the direction (quality scores rise a little with the nose in place); they are not a measure for other data. Gates after the change: ruff and format clean, pytest 436 passed 1 skipped, fresh objective gate PASS (0 hard-fail), and the golden baseline of this machine was recaptured (10 CSVs, 462 sidecars; the file is per-machine and ignored by git). The previous one is not kept in the repository.

**Consequence for ForenFake.** Calibrations and studies made on 1.0 crops had to be repeated. They were, on 2026-12-10, on the whole Celeb-DF v2 (6,229 videos, `forenfake/docs/studies/full-celebdf-v11-2026-12-10.md`): the conclusions do not change (score route Cllr 0.261, NoID embeddings not informative, identity-based mean Cllr 0.534 at n=0 against 0.540 on 1.0), and the difference between 1.0 and 1.1 is small next to the spread between identities. The run-to-run spread of the same profile was measured on 2026-12-11 (two identical runs: identity-based mean Cllr 0.5336 and 0.5328 at n=0); the shift from 1.0 to 1.1 (-0.007) is above it at n=0 and of the same size at n=10.
