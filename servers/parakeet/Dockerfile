FROM python:3.12-slim

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends ffmpeg build-essential \
    && rm -rf /var/lib/apt/lists/*

# Plain Python base: pip installs one matching set of torch packages (with CUDA)
# for NeMo. A PyTorch base image would leave its own torchvision/torchaudio behind
# when NeMo upgrades torch, and the server would crash on import.
RUN pip install --no-cache-dir "nemo_toolkit[asr]" fastapi "uvicorn[standard]" python-multipart

WORKDIR /app
COPY server.py .

EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
