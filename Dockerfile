FROM node:22-slim AS web-assets

WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
COPY web/scripts/vendor.js scripts/vendor.js
RUN npm ci

FROM python:3.12-slim

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY video_subtitles.py ./
COPY service ./service
RUN pip install --no-cache-dir ".[service]"

COPY web/index.html web/THIRD_PARTY.md ./web/
COPY web/src ./web/src
COPY web/samples ./web/samples
COPY --from=web-assets /app/web/vendor ./web/vendor

EXPOSE 8000
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000"]
