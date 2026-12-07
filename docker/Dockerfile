# DARDcollect preprocessing service. One image for GPU and CPU: the CUDA and TensorRT libraries come as
# Python wheels (uv.lock), so the image needs only the host's NVIDIA driver (run with `--gpus all`); without a
# GPU the models fall back to the CPU (a pre-approved fallback, AGENTS.md). Build from the repository root:
#   docker build -f docker/Dockerfile -t dardcollect-service:dev .
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.5.31 \
    && useradd --create-home --uid 10001 app
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY dardcollect ./dardcollect
COPY pipeline ./pipeline
COPY contracts ./contracts
COPY schemas ./schemas
RUN uv sync --frozen --no-dev \
    && uv pip install --no-cache confluent-kafka==2.16.2 \
    && mkdir -p /state /data /app/.cache && chown app:app /state /data /app/.cache

USER app
# /app/.cache is where TensorRT writes its engine cache (a writable path, or the TensorRT provider fails and falls back).
# The environment under /app stays owned by root and read-only at run time; only /state and /data are the
# app user's (a recursive chown of the environment would copy gigabytes into a new layer).
# data: the shared provenance root (media read-only, outputs under DARDCOLLECT_SERVICE_OUTPUT_SUBDIR writable)
ENV PATH=/app/.venv/bin:$PATH \
    DARDCOLLECT_SERVICE_ROOT=/data \
    DARDCOLLECT_SERVICE_STATE_DIR=/state \
    DARDCOLLECT_SERVICE_MODELS_DIR=/app/dardcollect/models
VOLUME ["/state", "/data"]
# the daemon touches /state/heartbeat on every poll (dardcollect.service.__main__ health)
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD python -m dardcollect.service health
ENTRYPOINT ["python", "-m", "dardcollect.service"]
CMD ["serve"]
