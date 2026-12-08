# Parakeet server (optional)

Whisper can get stuck on long files and repeat one line for minutes. NVIDIA Parakeet TDT 0.6B v3 does not decode word by word from its own past output, so it rarely loops. It is also much faster. `servers/parakeet/` contains a small server that runs Parakeet behind the same OpenAI-compatible API that `--api-url` uses, so `video_subtitles.py` needs no change.

See [Choosing a speech-to-text setup](choosing-a-setup.md) for when to use Parakeet instead of Whisper.

## Limitations

- **Noisy speech is skipped.** Parakeet returns no text for shouting or speech over loud music. Add `--fill-gaps --fill-gaps-url <whisper-server>` to fill those spots with Whisper.
- **Always pass `--language`.** Parakeet detects the language internally but does not report it. Without `--language`, the source subtitle file is named `<name>.und.srt`.
- **No translate mode.** `--task translate` fails with Parakeet. Use `--translate-to` with a text LLM instead.
- **No decoding options.** `--temperature` and `--model` are ignored. The server always uses the model set in `PARAKEET_MODEL`.

## Run the server

You need Docker with the NVIDIA Container Toolkit on a machine with an NVIDIA GPU.

```bash
cd servers/parakeet
docker compose up -d --build
```

The first build installs NeMo and takes several minutes. The first start downloads the model to `./hf-cache`. The server listens on port 8083.

Settings (environment variables; `docker-compose.yml` sets the first two, so add `PARAKEET_BATCH_SIZE` to its `environment:` block to change it):

| Variable | Default | Description |
|---|---|---|
| `PARAKEET_MODEL` | `nvidia/parakeet-tdt-0.6b-v3` | Hugging Face model name |
| `PARAKEET_CHUNK_SECONDS` | `120` | Long audio is cut into chunks of about this length, at the quietest point near each cut |
| `PARAKEET_BATCH_SIZE` | `4` | Chunks sent to the GPU at once |

## Use it

```bash
python video_subtitles.py /path/to/french_show/ \
  --api-url http://gpu-server:8083 \
  --language fr \
  --translate-to en \
  --llm-url http://litellm:4000 \
  --llm-model your-model-name
```
