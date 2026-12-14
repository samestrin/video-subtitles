FROM node:22-slim AS web-assets

WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
COPY web/scripts/vendor.js scripts/vendor.js
RUN npm ci

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY video_subtitles.py ./
COPY video_subtitles_service ./video_subtitles_service
# The locked runtime and service dependencies only, installed (not editable) into
# /app/.venv with the image's own Python.
ENV UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1
RUN uv sync --locked --no-dev --no-editable --no-cache --extra service
ENV PATH="/app/.venv/bin:$PATH" VIDEO_SUBTITLES_WEB_ROOT=/app/web

COPY web/index.html web/THIRD_PARTY.md ./web/
COPY web/src ./web/src
COPY web/samples ./web/samples
COPY --from=web-assets /app/web/vendor ./web/vendor

EXPOSE 8000
CMD ["uvicorn", "video_subtitles_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
