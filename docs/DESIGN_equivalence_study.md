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

## What can be done without them (pilot, labelled as such)

Re-embed the 12 sample crops placed in a larger frame to check that the alignment code reproduces a known aligned face. It is a sanity check of the geometry, **not** the study and not evidence of equivalence.
