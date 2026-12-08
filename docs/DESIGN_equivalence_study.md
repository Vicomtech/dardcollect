# DESIGN — equivalence study protocol (phase P2)

**Status:** protocol written 2026-12-07 (P1). **Not run**: it needs data and a threshold that only the user can provide (see "Blocked on").

## Question

Do crops made by DARDcollect's `gend` profile (CigPose landmarks, GenD alignment) give embeddings on which the existing ForenFake calibrations (DFFD, Celeb-DF) behave as validated?

## Yardstick (the one that matters)

The Cllr of the existing calibrations when they score items from the profile, against their bootstrap intervals. The calibration outputs are frozen in the ForenFake repository (`legacy/LR_GenD_testing`); no RetinaFace run is needed to use them.

## Measures, in order

1. **Share of frames with fewer than five confident landmarks** (`low_landmarks`), per dataset, and the score effect of those frames.
2. **Crop agreement**, only if a sample of the thesis' crops exists with its source videos `[TO CONFIRM]` with the author: pixel difference after alignment.
3. **Embedding agreement**: cosine against the thesis' embeddings where the same frames exist. Reference noise floor: the detector reproduces the legacy embeddings with a worst cosine of 0.9918 in fp32 and 0.9977 to 0.9986 in bf16-mixed (`deepfake-detector/tests/test_legacy_regression.py`, 12 frames), because the legacy run used bf16-mixed. A profile effect must be read against that floor, not against 1.
4. **Calibration agreement (the decision measure)**: Cllr of the existing calibrations on profile items, same identities, same split, same seed (42), against the bootstrap interval of the published number.

## Acceptance threshold

Proposal in the plan, section 9 item 4: *Cllr stays within its bootstrap interval*. **To be agreed with the user before the study is run.** If it fails, ForenFake recalibrates on profile crops and that is recorded, not hidden.

## Blocked on (user)

- Raw Celeb-DF v2 and DFFD frames or videos (searched on this machine, 2026-12-07: not found; the 32 PNG samples in `deepfake-detector/datasets` are already aligned crops and do not test extraction).
- The exact extraction command of the thesis (`target_size`, `num_frames`) and whether DFFD images were re-aligned `[TO CONFIRM]`.
- The acceptance threshold.

## Pilot result (2026-12-07), not the study

Method. The 12 sample crops of `deepfake-detector/datasets/CDFv2` (aligned 256 px faces that are rows of the legacy export) were upscaled three times (bicubic), pasted into a larger gray frame, and re-cropped by the `gend` profile with DARDcollect's own detections (YOLOX, CigPose). Embeddings of the original and the re-made crop were computed with the detector (`bf16-mixed`, pinned GenD weights).
A control used the *template* landmarks instead of CigPose's (a perfect-landmark upper bound) to separate resampling from landmark placement.

| Re-crop | Cosine to the original crop's embedding | Pairwise cosine distances, largest difference (originals span 0.303 to 1.103) |
|---|---|---|
| noise floor: detector against the legacy rows (fp32 / bf16-mixed) | 0.9918 / 0.9977 worst | 0.012 / 0.009 |
| control, template landmarks (upscale and warp only) | 0.943 to 0.983 | 0.041 |
| CigPose landmarks (the profile) | 0.601 to 0.895 | 0.154 |

All 12 crops had five confident landmarks. Reading: GenD's embedding is sensitive to resampling alone (cosine 0.94 after an up and down scale), and CigPose's landmarks move it far more than that.
**Limits, so this is not over-read:** the source is a face-only picture upscaled and pasted on gray, which is out of CigPose's distribution (a body-pose model), the faces were already resampled once, and the template is an approximation of RetinaFace's own landmarks. The pilot says the profile is **not shown to be equivalent and has a visible risk**; it cannot say it is not equivalent on real video. The study on raw frames is what decides.

## Pilot 2 (2026-12-08): GenD's own RetinaFace pipeline against the `gend` profile, same images

What changed. The first pilot compared a re-made crop with the original. The same 32 sample crops (12 Celeb-DF v2 and 20 FaceForensics++, `deepfake-detector/datasets`) were upscaled three times, pasted on a gray canvas and re-cropped **twice**: by GenD's own `detector.py` (RetinaFace `det_10g`, `align_face`, scale 1.3, 256 px; arm A) and by the `gend` profile (YOLOX and CigPose landmarks, the same `align_face` geometry; arm B). Embeddings by the detector (bf16-mixed, CPU). Scripts: `scripts/studies/equivalence_pilot_arm_*.py`. The RetinaFace weights (`det_10g.onnx`, from the third-party mirror that upstream's `detector.py` downloads from) were used locally for this comparison only and are not in any repository; insightface weights carry their own licence terms `[TO CONFIRM]` before any other use.

| Measure (32 images, all found by both detectors) | min | median | max |
|---|---|---|---|
| cosine, original crop vs arm A (RetinaFace) | 0.579 | 0.792 | 0.884 |
| cosine, original crop vs arm B (CigPose) | 0.598 | 0.800 | 0.899 |
| cosine, arm A vs arm B | 0.726 | 0.892 | 0.970 |
| pairwise distance difference, original vs A / original vs B / A vs B (median) | | 0.031 / 0.033 / 0.024 | 0.257 / 0.180 / 0.141 |
| absolute logit-difference change, A vs B | 0.008 | 0.289 | 1.402 |

Reading, with its limits.
- **The first pilot overstated the problem.** GenD's own pipeline is as far from the original crop as the profile is (median cosine 0.79 against 0.80): most of the loss is the up-and-down resampling and the canvas, not CigPose. The warning of pilot 1 about CigPose landmarks specifically is **withdrawn**.
- **The two pipelines still differ.** A against B has a median cosine of 0.89, below the 0.94 to 0.98 seen for resampling alone and far below the detector's own noise floor (0.99+). So the profile is **not shown to be equivalent**; the two detectors place landmarks differently enough to move the embedding.
- **What this cannot say.** The images are faces already aligned once, pasted on a synthetic canvas: no real pose, blur or compression, and 32 images. It compares *procedures*; it says nothing about the Cllr of the Celeb-DF or DFFD calibrations, which is the decisive measure and still needs raw data and a threshold.
- **A second finding, on real video.** On the only real-person clip available (`tests/fixtures/media/videos/eng/_test_short.mp4`, a wide shot) GenD's RetinaFace found a face in **0 of 32** selected frames, the `gend` profile in **20 of 32**. On the other available video (a 1953 cartoon) RetinaFace found none. On small faces in wide shots the two procedures do not select the same frames at all.

## Study run (2026-12-08): the real measure, on a subset of Celeb-DF v2

**Data and its status.** Celeb-DF v2 is officially distributed by form and email. The copy used here is a **third-party upload on Kaggle** (`reubensuju/celeb-df-v2`, licence "Unknown", full structure of 6,529 videos, 10 GB), downloaded on the user's instruction for internal research. The terms of use of Celeb-DF still apply and are the user's to honour `[TO CONFIRM]` before any redistribution; no video, crop or embedding is committed. Not available: DFFD.

**Subset.** Identities 0, 1 and 2: all 30 `Celeb-real` videos of those identities and 150 `Celeb-synthesis` videos whose target is one of them (up to 50 each), 313 videos in all (the 30 `YouTube-real` videos were also cut but have no identity and are not used by the ID-based experiment). The `gend` profile made the crops of every video (YOLOX and CigPose, 32 evenly spaced frames): **6,708 of 6,720 selected frames gave a crop (99.8 %)**, 11 of them flagged `low_landmarks`, 0 videos refused. Embeddings by the detector (bf16-mixed, GPU). For the same 313 videos the legacy thesis export holds 10,024 rows; the legacy and new tables were run through the same ForenFake ID-based experiment (`scripts/equivalence_study.py` in the ForenFake repository): cosine score, 20 frames per video, window offset 0, KDE and logistic regression, the legacy fixed split of held-out videos, 30 seeds (the seed only changes the pair sampling). Result file: `docs/studies/equivalence-celebdf-2026-12-08.json` in ForenFake.

**Result: Cllr on held-out videos, mean [5th to 95th percentile over seeds].**

| Identity | Calibrated and tested on legacy | Calibrated and tested on new | Legacy calibration applied to new items (the casework situation) |
|---|---|---|---|
| 0, KDE | 0.493 [0.479-0.510] | 0.261 [0.243-0.280] | 0.270 [0.253-0.288] |
| 1, KDE | 0.279 [0.267-0.294] | 0.434 [0.424-0.443] | 0.435 [0.426-0.445] |
| 2, KDE | 0.274 [0.259-0.291] | 0.280 [0.266-0.291] | 0.277 [0.264-0.287] |
| mean of the three | 0.349 | 0.325 | 0.327 |

Logistic regression gives the same picture (0.475 / 0.275, 0.290 / 0.439 and 0.288 / 0.293 for identities 0, 1 and 2, legacy against new).

**Verdict against the proposed criterion** ("the Cllr of the existing calibrations stays within its bootstrap interval"): **not met**. For identity 2 the intervals overlap; for identities 0 and 1 they are far apart, **in opposite directions** (the new crops are better on identity 0 and worse on identity 1). The mean over the three identities is almost the same (0.349 against 0.325), but that agreement comes from the two shifts cancelling, so it is not evidence of equivalence. All values are informative (below 1) in both columns, and the ranking of the evidence is not destroyed; what changes is the calibration quality per identity.

**Limits.** Three identities and a subset of the fakes (about 50 per identity, thesis: all), so the held-out sets are small (a few genuine videos) and the intervals, which only reflect the pair sampling with a fixed split, understate the real uncertainty; the legacy mean on this subset (0.349) is not the thesis' 0.2318 because of the subset. Frames were not paired one to one (the Kaggle copy has other frame counts than the thesis' copy for some videos), so the comparison is at the decision level, not per frame. The study does **not** say which of the two preprocessings is closer to the truth, only that the existing calibrations cannot be assumed to transfer unchanged.

**Consequence.** By the rule written in this plan ("if the profile is not equivalent, ForenFake recalibrates on it and that is recorded"), the `gend` profile must not be used with the existing Celeb-DF calibrations as evidence; a system calibrated on the profile's own output is the way forward (the "new on new" column shows it works, with a Cllr between 0.26 and 0.43 on this subset).
