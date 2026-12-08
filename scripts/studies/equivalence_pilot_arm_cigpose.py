"""Pilot 2 of the equivalence study (docs/DESIGN_equivalence_study.md). Run order: cigpose arm in the DARDcollect venv, then the retinaface arm in the detector venv (it needs ../deepfake-detector, its weights and weights/models/buffalo_l/det_10g.onnx). Paths are the development machine's."""

import json
import os
from pathlib import Path

import cv2
import numpy as np

from dardcollect import DetectorConfig, PersonDetector, PoseEstimator
from dardcollect import gend_profile as gp

S = Path(os.environ["STUDY_DIR"])  # a scratch folder for the pilot
M = Path("dardcollect/models")
cfg = DetectorConfig(0.5, 0.5, 3, 30, 0.3)
det = PersonDetector(cfg, str(M / "yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx"))
pose = PoseEstimator(cfg, str(M / "cigpose-m_coco-wholebody_256x192.onnx"))
srcs = sorted(Path("../deepfake-detector/datasets").rglob("*.png"))
prof = gp.GendProfile()
rows = []
for k, f in enumerate(srcs):
    crop = cv2.imread(str(f))
    name = f"{k:02d}"
    face = cv2.resize(crop, (768, 768), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((768 * 3, 768 * 2, 3), 127, np.uint8)
    canvas[0:768, 384:1152] = face
    cv2.imwrite(str(S / "canvas" / f"{name}.png"), canvas)
    cv2.imwrite(str(S / "orig" / f"{name}.png"), crop)
    boxes, _ = det.get_detections(canvas, 0.3)
    best = None
    ba = 0
    for b in boxes:
        kp, sc = pose.get_keypoints(canvas, [float(v) for v in b])
        a = gp.face_box_area(kp, sc, 0.3)
        if a > ba:
            best = (kp, sc)
            ba = a
    ok = False
    if best is not None:
        al = gp.align(canvas, gp.landmarks_from_keypoints(*best, 0.3), prof)
        if al is not None:
            cv2.imwrite(str(S / "B" / f"{name}.png"), al.image)
            ok = True
    rows.append({"id": name, "src": f.as_posix().split("datasets/")[1], "cigpose": ok})
json.dump(rows, open(S / "rows.json", "w"))
print(sum(r["cigpose"] for r in rows), "of", len(rows))
