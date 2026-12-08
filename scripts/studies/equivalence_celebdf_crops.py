"""Study run, step 1: the gend crops of a subset of Celeb-DF v2 videos (one model load, many videos).

    python scripts/studies/equivalence_celebdf_crops.py <root> <subset.txt>

`<root>` holds `videos/<Celeb-real|Celeb-synthesis|YouTube-real>/<name>.mp4`; crops go to `<root>/crops/...`.
A video that gives an error is recorded in `<root>/crops/errors.json` and skipped (never a guessed crop).
"""

import json
import sys
import time
from pathlib import Path

from dardcollect import DetectorConfig, PersonDetector, PoseEstimator
from dardcollect import gend_crops as gc

root, subset = Path(sys.argv[1]), Path(sys.argv[2])
models = Path("dardcollect/models")
cfg = DetectorConfig(0.5, 0.5, 3, 30, 0.3)
detector = PersonDetector(cfg, str(models / "yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx"))
poser = PoseEstimator(cfg, str(models / "cigpose-m_coco-wholebody_256x192.onnx"))
errors, started = {}, time.time()
videos = subset.read_text().split()
for i, rel in enumerate(videos):
    out = root / "crops" / rel.replace(".mp4", "")
    if (out / "crop_set.json").exists():
        continue
    try:
        gc.extract(gc.CropRequest(root / "videos" / rel, out, root), detector, poser)
    except gc.CropError as exc:
        errors[rel] = str(exc)
    if i % 10 == 0:
        print(i, len(videos), round(time.time() - started), "s", flush=True)
(root / "crops").mkdir(exist_ok=True)
(root / "crops" / "errors.json").write_text(json.dumps(errors, indent=1))
print("done", len(videos) - len(errors), "ok", len(errors), "errors")
