FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    YOLO_OFFLINE=1 \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

RUN pip install --no-cache-dir uv==0.13.4

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY --chown=appuser:appuser pitchvision/ ./pitchvision/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

COPY --chown=appuser:appuser app.py ./

COPY --chown=appuser:appuser \
    weights/e6.pt \
    weights/e7b_filter.pt \
    weights/yolov8n.pt \
    ./weights/

COPY --chown=appuser:appuser \
    assets/demo.mp4 \
    assets/preview.jpg \
    ./assets/

COPY --chown=appuser:appuser \
    reports/weights.sha256 \
    reports/final_test.json \
    ./reports/

RUN chown appuser:appuser /app

USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "pitchvision.api:app", "--host", "0.0.0.0", "--port", "8000"]
