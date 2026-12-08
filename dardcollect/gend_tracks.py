"""Person tracks of one video for the ``gend`` crops: who is who across frames.

The crops are cut from a few evenly spaced frames, too far apart to be tracked. So the tracker (the
same OC-SORT ``PersonTracker`` the batch pipeline uses) runs first over the person detections of the
whole video, or of the requested segment, at most ``MAX_TRACKED`` frames evenly spread (a longer
video is subsampled with a stride). A crop frame then takes the track boxes of the nearest tracked
frame at or before it. A track id is valid inside one run of this module: it is not an identity
across videos or across segments, and it says nothing about WHO the person is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from dardcollect.tracker_ocsort import PersonTracker, TrackingParams

MAX_TRACKED = 600  # frames the tracker sees at most; longer videos are subsampled
MIN_IOU = 0.3  # a detection belongs to a track when their boxes overlap at least this much


@dataclass
class TrackResult:
    """Tracked boxes of a run: ``boxes[frame_index]`` maps ``track_id`` to ``[x1, y1, x2, y2]``."""

    boxes: dict[int, dict[int, list[float]]] = field(default_factory=dict)
    stride: int = 1
    frames_tracked: int = 0

    def at(self, frame_index: int) -> dict[int, list[float]]:
        """Track boxes of the nearest tracked frame at or before ``frame_index``."""
        keys = [k for k in self.boxes if k <= frame_index]
        return self.boxes[max(keys)] if keys else {}

    def summaries(self, chosen: dict[int, int] | None = None) -> list[dict]:
        """One entry per track: where it lives and the frame where its box is largest.

        ``chosen`` counts, per track id, the crops that were cut from that track.
        """
        seen: dict[int, list[tuple[int, float]]] = {}
        for index in sorted(self.boxes):
            for tid, box in self.boxes[index].items():
                seen.setdefault(tid, []).append((index, box_area(box)))
        out = []
        for tid in sorted(seen):
            frames = seen[tid]
            best = max(frames, key=lambda f: f[1])
            out.append(
                {
                    "track_id": tid,
                    "first_frame": frames[0][0],
                    "last_frame": frames[-1][0],
                    "frames_seen": len(frames),
                    "best_frame": best[0],
                    "best_box": [round(float(v), 2) for v in self.boxes[best[0]][tid]],
                    "crops": (chosen or {}).get(tid, 0),
                }
            )
        return out


def box_area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def best_track(person_box: Sequence[float], tracks: dict[int, list[float]]) -> int | None:
    """The track whose box overlaps ``person_box`` most (at least ``MIN_IOU``), else ``None``."""
    best, best_iou = None, MIN_IOU
    for tid, box in tracks.items():
        value = iou(person_box, box)
        if value >= best_iou:
            best, best_iou = tid, value
    return best


def track_video(
    video,
    detector,
    total: int,
    frame_range: tuple[int, int] | None,
    threshold: float,
) -> TrackResult:
    """Run the tracker over the person boxes of the video (or segment) and return the tracks."""
    start, end = frame_range if frame_range else (0, total - 1)
    stride = max(1, math.ceil((end - start + 1) / MAX_TRACKED))
    result = TrackResult(stride=stride)
    tracker = PersonTracker()
    tracker.init_tracker()
    params = TrackingParams()
    cap = cv2.VideoCapture(str(video))
    try:
        for index in range(end + 1):
            if not cap.grab():
                break
            if index < start or (index - start) % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            boxes, scores = detector.get_detections(frame, threshold)
            tracklets = tracker.update(
                np.asarray(boxes, dtype=float).reshape(-1, 4).tolist(),
                np.asarray(scores, dtype=float).reshape(-1).tolist(),
                params,
            )
            result.frames_tracked += 1
            result.boxes[index] = {t.track_id: [float(v) for v in t.tlbr] for t in tracklets}
    finally:
        cap.release()
    return result
