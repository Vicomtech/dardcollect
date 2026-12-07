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
