"""The ``gend`` crop profile: GenD's face alignment applied to DARDcollect's landmarks.

GenD (the deepfake detector of the DETECTOR project) was calibrated on faces cropped by its own
``detector.py``: five landmarks, a fixed template, a context scale of 1.3, 256 px, 32 evenly spaced
frames per video, lossless PNG. This module holds the **pure geometry** of that procedure (no model,
no GPU) so it is testable on synthetic landmarks. The landmarks come from CigPose's COCO-WholeBody
keypoints, the same five points DARDcollect already uses for its OFIQ crops.

Frames with fewer than five confident landmarks are not dropped and not aligned silently: the crop
is made from the confident subset (at least ``min_landmarks``), and the result carries
``landmark_count`` and ``low_landmarks``. Fewer than ``min_landmarks`` gives no crop.
See ``docs/DESIGN_gend_profile.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Template of GenD's ``align_face`` in unit coordinates. Order: the viewer's left eye, the viewer's
# right eye, the nose tip, the viewer's left and right mouth corners (RetinaFace order).
TEMPLATE = np.array(
    [[0.34, 0.46], [0.66, 0.46], [0.5, 0.64], [0.37, 0.82], [0.63, 0.82]], dtype=np.float32
)
# COCO-133 keypoint index of each template point (person's right eye is the viewer's left).
# The nose tip is the face keypoint dlib 30, i.e. 23 + 30 = 53. Index 0 (the COCO body "nose") lies
# between the eyebrows in CigPose's output and sometimes far off (DESIGN_gend_profile.md, 1.1).
KEYPOINT_INDICES = (2, 1, 53, 71, 77)
# COCO-133 face keypoints (dlib-68 shifted by 23) plus the eyes, used for the face box.
_FACE_RANGE = range(23, 91)
_EYES = (1, 2)


@dataclass(frozen=True)
class GendProfile:
    """Settings of the profile. Defaults are GenD's own (thesis and ``detector.py``)."""

    id: str = "gend"
    version: str = "1.1"
    size: int = 256
    scale: float = 1.3
    num_frames: int = 32
    # Fewest confident landmarks that still give a crop. GenD always had five; the floor of three
    # is this implementation's choice `[TO CONFIRM]`: two points would fix only a similarity.
    min_landmarks: int = 3

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "version": self.version,
            "parameters": {
                "size": self.size,
                "scale": self.scale,
                "num_frames": self.num_frames,
                "frame_selection": "linear",
                "min_landmarks": self.min_landmarks,
                "template": TEMPLATE.round(4).tolist(),
                "format": "png",
            },
        }


@dataclass(frozen=True)
class Landmarks:
    points: np.ndarray  # (5, 2) float32, values where not confident are meaningless
    confident: np.ndarray  # (5,) bool

    @property
    def count(self) -> int:
        return int(self.confident.sum())


@dataclass(frozen=True)
class Aligned:
    image: np.ndarray
    matrix: np.ndarray  # (2, 3) source frame to crop
    landmark_count: int
    low_landmarks: bool


def select_frame_ids(total_frames: int, num_frames: int) -> list[int]:
    """GenD's ``fixed_num_frames``: ``linspace(0, total - 1, num_frames)`` truncated to integers.

    A video shorter than ``num_frames`` would repeat indices; repeats are removed (order kept), so
    the result holds fewer frames instead of the same frame twice.
    """
    if total_frames < 1 or num_frames < 1:
        raise ValueError("total_frames and num_frames must be at least 1")
    ids = np.linspace(0, total_frames - 1, num_frames, endpoint=True, dtype=int).tolist()
    return list(dict.fromkeys(ids))


def destination(size: int, scale: float) -> np.ndarray:
    """The template in crop pixels with GenD's context margin (``align_face``, step by step)."""
    dst = TEMPLATE.copy()
    dst[:, 0] *= size
    dst[:, 1] *= size
    margin = size * (scale - 1.0) / 2.0
    dst += margin
    dst *= size / (size + 2 * margin)
    return dst


def landmarks_from_keypoints(
    keypoints: np.ndarray, scores: np.ndarray, threshold: float
) -> Landmarks:
    """The five template points out of the 133 COCO-WholeBody keypoints of one person."""
    idx = list(KEYPOINT_INDICES)
    if len(keypoints) <= max(idx):
        return Landmarks(np.zeros((5, 2), np.float32), np.zeros(5, dtype=bool))
    points = np.asarray(keypoints, dtype=np.float32)[idx]
    confident = np.asarray(scores, dtype=np.float32)[idx] >= threshold
    return Landmarks(points, confident)


def face_box_area(keypoints: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Area of the box around the confident face keypoints; 0.0 when fewer than two are confident.

    GenD kept the face with the largest box; this is the same criterion on CigPose's keypoints.
    """
    ids = [i for i in (*_EYES, *_FACE_RANGE) if i < len(scores) and scores[i] >= threshold]
    if len(ids) < 2:
        return 0.0
    pts = np.asarray(keypoints, dtype=np.float32)[ids]
    span = pts.max(axis=0) - pts.min(axis=0)
    return float(span[0] * span[1])


def align(frame: np.ndarray, landmarks: Landmarks, profile: GendProfile) -> Aligned | None:
    """Warp ``frame`` (BGR) into the profile's crop; ``None`` if too few landmarks are confident.

    The transform is fitted on the confident points only (partial affine, LMEDS, as GenD does)
    and is never extrapolated from points that are not confident.
    """
    if landmarks.count < profile.min_landmarks:
        return None
    dst = destination(profile.size, profile.scale)
    src = landmarks.points[landmarks.confident].astype(np.float32)
    matrix, _ = cv2.estimateAffinePartial2D(src, dst[landmarks.confident], method=cv2.LMEDS)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    size = (profile.size, profile.size)
    image = cv2.warpAffine(frame, matrix, size, flags=cv2.INTER_LINEAR)
    return Aligned(image, matrix, landmarks.count, landmarks.count < len(TEMPLATE))
