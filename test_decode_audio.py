"""test_decode_audio.py - the PyAV call under every local transcription.

faster-whisper 1.2.1 opens each local audio file with
``av.open(input_file, mode="r", metadata_errors="ignore")``
(``faster_whisper/audio.py``). PyAV 19 removed the ``metadata_errors``
argument, so an ``av>=19`` install breaks every local transcription (any run
without ``--api-url``) with a ``TypeError`` before a model is ever loaded.

The regression test here decodes a short generated clip through
``faster_whisper.decode_audio``: on av 19 that call raises the ``TypeError``
from the removed argument, on av 18 and older it passes. The clip is written
with PyAV itself (a one-second 440 Hz mono tone at 16 kHz), so the test needs
no network access and downloads no model.
"""

import math

import av
import numpy as np
from faster_whisper import decode_audio

SAMPLE_RATE = 16000


def _write_tone(path, seconds=1.0, frequency=440.0):
    """Write a mono 16 kHz sine tone to ``path`` as a WAV file, with PyAV."""
    container = av.open(str(path), mode="w", format="wav")
    try:
        stream = container.add_stream("pcm_s16le", rate=SAMPLE_RATE)
        stream.layout = "mono"

        total = int(seconds * SAMPLE_RATE)
        chunk = 1024
        for start in range(0, total, chunk):
            count = min(chunk, total - start)
            frame = av.AudioFrame(format="s16", layout="mono", samples=count)
            frame.sample_rate = SAMPLE_RATE
            frame.pts = start
            frame.planes[0].update(
                b"".join(
                    int(8000 * math.sin(2 * math.pi * frequency * (start + i) / SAMPLE_RATE))
                    .to_bytes(2, "little", signed=True)
                    for i in range(count)
                )
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    finally:
        container.close()


def test_decode_audio_survives_the_pyav_call(tmp_path):
    # This is the same call faster-whisper makes for every local transcription;
    # PyAV 19 (which dropped metadata_errors) fails it with a TypeError.
    clip = tmp_path / "tone.wav"
    _write_tone(clip, seconds=1.0)

    audio = decode_audio(str(clip))

    assert audio.ndim == 1
    assert audio.dtype == np.dtype("float32")
    assert len(audio) == SAMPLE_RATE  # one second, decoded at 16 kHz mono


def test_decode_audio_rereads_the_same_clip(tmp_path):
    # Re-decoding the same file catches a writer that left the container
    # half-open: _write_tone must produce a complete, readable WAV.
    clip = tmp_path / "tone.wav"
    _write_tone(clip, seconds=0.25)

    first = decode_audio(str(clip))
    second = decode_audio(str(clip))

    assert len(first) == int(0.25 * SAMPLE_RATE)
    assert len(second) == len(first)


def test_installed_av_accepts_metadata_errors(tmp_path):
    # faster-whisper passes metadata_errors="ignore" to av.open, so the av we
    # actually install (the pyproject pin is >=11,<19) must still accept it.
    # av 19 removed the parameter, which makes this fail with a TypeError.
    clip = tmp_path / "tone.wav"
    _write_tone(clip, seconds=0.1)

    container = av.open(str(clip), mode="r", metadata_errors="ignore")
    try:
        assert len(container.streams.audio) == 1
    finally:
        container.close()
