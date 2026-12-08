"""Load test of the preprocessing service with the REAL models on an in-memory broker.

    python scripts/load_test_service.py <videos-dir> [--requests 30] [--frames 8]
        [--models-dir dardcollect/models]

Sends N requests (one video each, cycling through the videos of the folder) and prints requests per
second, the median and slowest request, the peak resident memory and the number of error answers.
The numbers describe this machine and these videos only.
"""

from __future__ import annotations

import argparse
import shutil
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path

import resource_usage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", type=Path)
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--models-dir", default="dardcollect/models")
    a = ap.parse_args()
    from service_helpers import InMemoryCluster  # ty: ignore[unresolved-import]

    from dardcollect.service import kit
    from dardcollect.service.__main__ import load_models
    from dardcollect.service.daemon import PreprocessingService
    from dardcollect.service.settings import Settings, Topics

    videos = sorted(a.videos.rglob("*.mp4"))
    if not videos:
        raise SystemExit("no .mp4 under the folder")
    topics, case = Topics(), str(uuid.uuid4())
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
        root = Path(tmp) / "vol"
        (root / "media").mkdir(parents=True)
        settings = Settings(root=root, state_dir=Path(tmp) / "state", models_dir=a.models_dir)
        cluster = InMemoryCluster()
        service = PreprocessingService(
            cluster.consumer("g", [topics.request]),
            cluster.producer(),
            load_models(settings),
            settings,
            topics,
        )
        for i in range(a.requests):
            name = f"media/v{i}.mp4"
            shutil.copyfile(videos[i % len(videos)], root / name)
            body = {"analysis_id": str(uuid.uuid4()), "requested_tools": [{"name": "face_crops"}],
                    "file_list": [{"path": name, "reference": False}], "params": {"num_frames": a.frames}}  # fmt: skip  # noqa: E501
            header = kit.new_header(case, "ui", ("USER", "video", "CREATE"))
            cluster.producer().publish(topics.request, kit.encode(header, body), key=case)
        times, started = [], time.time()
        while True:
            t0 = time.time()
            if not service.step(0.05):
                break
            times.append(time.time() - t0)
        total = time.time() - started
        errors = sum(1 for r in cluster.records(topics.response) if kit.decode(r.value)[1]["error"])
    print(f"{len(times)} requests in {total:.1f} s = {len(times) / total:.2f} requests/s; "
          f"median {statistics.median(times):.2f} s, slowest {max(times):.2f} s; "
          f"peak memory {resource_usage.peak_mb():.0f} MB; errors {errors}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
