"""Configuration of the preprocessing service: environment variables (``docs/8-SERVICE.md``)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dardcollect.config import DEFAULT_MODELS_PATH

TOOL_NAME = "face_crops"


@dataclass(frozen=True)
class Topics:
    """Topic names are our proposal `[TO CONFIRM]` with ENG."""

    request: str = "preprocessing_request"
    ack: str = "preprocessing_ack"
    progress: str = "preprocessing_progress"
    response: str = "preprocessing_response"
    dead_letter: str = "preprocessing_dead_letter"

    def with_prefix(self, prefix: str) -> Topics:
        names = (self.request, self.ack, self.progress, self.response, self.dead_letter)
        return Topics(*(prefix + n for n in names))

    def all(self) -> list[str]:
        return [self.request, self.ack, self.progress, self.response, self.dead_letter]


@dataclass(frozen=True)
class Settings:
    root: Path
    state_dir: Path
    output_subdir: str = "preprocessing"
    models_dir: str = DEFAULT_MODELS_PATH
    gpu_id: int = 0
    quality: bool = True
    max_file_mb: int = 2048
    max_frames: int = 200_000
    time_limit_s: float = 1800.0
    kafka_bootstrap: str | None = None
    kafka_group: str = "dardcollect-service"
    topic_prefix: str = ""
    created_by: str = "dardcollect-service"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        if not e.get("DARDCOLLECT_SERVICE_ROOT"):
            raise ValueError("DARDCOLLECT_SERVICE_ROOT is required: the provenance root")
        return cls(
            root=Path(e["DARDCOLLECT_SERVICE_ROOT"]),
            state_dir=Path(e.get("DARDCOLLECT_SERVICE_STATE_DIR", "state")),
            output_subdir=e.get("DARDCOLLECT_SERVICE_OUTPUT_SUBDIR", "preprocessing"),
            models_dir=e.get("DARDCOLLECT_SERVICE_MODELS_DIR", DEFAULT_MODELS_PATH),
            gpu_id=int(e.get("DARDCOLLECT_SERVICE_GPU_ID", "0")),
            quality=e.get("DARDCOLLECT_SERVICE_QUALITY", "1") not in {"0", "false", "no"},
            max_file_mb=int(e.get("DARDCOLLECT_SERVICE_MAX_FILE_MB", "2048")),
            max_frames=int(e.get("DARDCOLLECT_SERVICE_MAX_FRAMES", "200000")),
            time_limit_s=float(e.get("DARDCOLLECT_SERVICE_TIME_LIMIT_S", "1800")),
            kafka_bootstrap=e.get("DARDCOLLECT_SERVICE_KAFKA_BOOTSTRAP") or None,
            kafka_group=e.get("DARDCOLLECT_SERVICE_KAFKA_GROUP", "dardcollect-service"),
            topic_prefix=e.get("DARDCOLLECT_SERVICE_TOPIC_PREFIX", ""),
            created_by=e.get("DARDCOLLECT_SERVICE_CREATED_BY", "dardcollect-service"),
        )
