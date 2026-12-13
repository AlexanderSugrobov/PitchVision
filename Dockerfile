FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_LINK_MODE=copy \
    YOLO_OFFLINE=1 \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

RUN pip install --no-cache-dir uv==0.13.4

COPY requirements-linux.txt ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --no-deps \
    --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements-linux.txt

COPY --chown=appuser:appuser \
    adaptive.py \
    api.py \
    app.py \
    e7_filter.py \
    evaluate.py \
    final_eval.py \
    mlops.py \
    video.py \
    ./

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

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
