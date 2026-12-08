"""Pilot 2 of the equivalence study (docs/DESIGN_equivalence_study.md). Run order: cigpose arm in the DARDcollect venv, then the retinaface arm in the detector venv (it needs ../deepfake-detector, its weights and weights/models/buffalo_l/det_10g.onnx). Paths are the development machine's."""

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from pathlib import Path

from deepfake_detector.model import DetectorModel
from detector import align_face
from PIL import Image
from src.retinaface import prepare_model

S = Path(os.environ["STUDY_DIR"])  # a scratch folder for the pilot
rows = json.load(open(S / "rows.json"))
rf = prepare_model()
(S / "A").mkdir(exist_ok=True)
for r in rows:
    canvas = cv2.imread(str(S / "canvas" / f"{r['id']}.png"))
    xyxy, lm = rf.detect(canvas)
    r["retina"] = False
    if len(xyxy):
        idx = int(np.argmax((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])))
        img, _ = align_face(canvas, lm[idx], target_size=(256, 256), scale=1.3)
        cv2.imwrite(str(S / "A" / f"{r['id']}.png"), img)
        r["retina"] = True
m = DetectorModel.load("models/GenD_CLIP_L_14", device="cpu")
ok = [r for r in rows if r["retina"] and r["cigpose"]]
ld = lambda d, r: Image.open(S / d / f"{r['id']}.png")
O = m.embed([ld("orig", r) for r in ok])
A = m.embed([ld("A", r) for r in ok])
B = m.embed([ld("B", r) for r in ok])
cos = lambda x, y: (x.embeddings * y.embeddings).sum(1)
fd = lambda o: o.logits[:, 1] - o.logits[:, 0]


def dist(E):
    return 1 - E @ E.T


iu = np.triu_indices(len(ok), 1)


def dd(x, y):
    return np.abs(dist(x.embeddings) - dist(y.embeddings))[iu]


def q(a):
    return "min %.3f median %.3f max %.3f" % (a.min(), np.median(a), a.max())


print(
    "faces found: RetinaFace %d/32, CigPose %d/32, both %d"
    % (sum(r["retina"] for r in rows), sum(r["cigpose"] for r in rows), len(ok))
)
print("cos(orig,A retina):", q(cos(O, A)))
print("cos(orig,B cigpose):", q(cos(O, B)))
print("cos(A,B):", q(cos(A, B)))
print(
    "pairwise dist |diff| orig vs A:",
    q(dd(O, A)),
    " orig vs B:",
    q(dd(O, B)),
    " A vs B:",
    q(dd(A, B)),
)
print(
    "logit diff |orig-A|:",
    q(np.abs(fd(O) - fd(A))),
    " |orig-B|:",
    q(np.abs(fd(O) - fd(B))),
    " |A-B|:",
    q(np.abs(fd(A) - fd(B))),
)
json.dump({"n": len(ok)}, open(S / "n.json", "w"))
