"""Quality of the SAME frames that became ``gend`` crops (plan phase P3).

The ``gend`` crop (256 px, GenD's template) is not the frame OFIQ measures: OFIQ needs its own
616 px alignment. So for each selected frame this renders the OFIQ crop from the same keypoints
and measures it (OFIQ measures plus MagFace on the ArcFace region); the result is joined to the
crop by ``frame_index``. Measurements only: this never says whether a quality is acceptable.
"""

from __future__ import annotations

import numpy as np

from dardcollect.face_geometry import (
    OFIQ_SIZE,
    FaceCropSpec,
    _corners_to_warp,
    arcface_from_ofiq_frame,
    face_crop_corners,
)
from dardcollect.quality import QualityModels, score_frame_all

MIN_EYE_DISTANCE_PX = 20.0


def ofiq_scorer(models: QualityModels, keypoint_threshold: float = 0.3):
    """A callable ``(frame, keypoints, scores) -> dict | None`` for ``gend_crops.extract``."""

    def score(frame: np.ndarray, keypoints: np.ndarray, scores: np.ndarray) -> dict | None:
        spec = FaceCropSpec(keypoints, scores, "ofiq", keypoint_threshold, MIN_EYE_DISTANCE_PX)
        corners = face_crop_corners(spec)
        if corners is None:
            return None
        ofiq = _corners_to_warp(frame, corners, OFIQ_SIZE)
        measured = score_frame_all(ofiq, models, arcface_from_ofiq_frame(ofiq))
        return _plain(measured)

    return score


def _plain(value):
    """JSON-safe copy (numpy scalars to float)."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return float(value)
