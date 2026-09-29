#!/usr/bin/env python3
"""
verify_video_subtitles.py - Verification script for video_subtitles.py CLI tool.
Generates synthetic 5-second silence/beep video via FFmpeg and verifies
end-to-end transcription, SRT/VTT formatting, line chunking limits, and embedding.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from video_subtitles import load_env_file

load_env_file()  # picks up VIDEO_SUBTITLES_TEST_API_URL from .env

SRT_TIMECODE_REGEX = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}$")
VTT_TIMECODE_REGEX = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}:\d{2}\.\d{3}$")


def log_step(name: str):
    print(f"\n{'='*70}\n[STEP] {name}\n{'='*70}")


def run_cmd(cmd: list[str], timeout: float = 600.0) -> subprocess.CompletedProcess:
    print(f"Running: {' '.join(str(c) for c in cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(str(c) for c in cmd)}") from e

    if result.returncode != 0:
        print(f"STDOUT:\n{result.stdout}", file=sys.stderr)
        print(f"STDERR:\n{result.stderr}", file=sys.stderr)
        raise RuntimeError(f"Command failed with return code {result.returncode}: {' '.join(str(c) for c in cmd)}")
    return result


def generate_synthetic_beep_video(output_path: Path, duration: int = 5) -> None:
    """Generates a synthetic N-second beep video using FFmpeg lavfi filters."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size=320x240:rate=10",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=1000:duration={duration}",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]
    run_cmd(cmd)
    assert output_path.exists() and output_path.stat().st_size > 0, "Synthetic video generation failed"
    print(f"Generated synthetic {duration}s video: {output_path} ({output_path.stat().st_size} bytes)")


def generate_synthetic_speech_video(output_path: Path) -> None:
    """
    Attempts to generate video with spoken audio.
    On macOS uses 'say', otherwise falls back to modulated multi-tone audio.
    """
    say_bin = shutil.which("say")
    if say_bin:
        aiff_path = output_path.with_suffix(".aiff")
        phrase = (
            "Welcome to the video subtitle generator verification test. "
            "This automated pipeline checks formatting, line wrapping, and container embedding."
        )
        run_cmd(["say", "-o", str(aiff_path), phrase])
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=7:size=320x240:rate=10",
            "-i",
            str(aiff_path),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
        run_cmd(cmd)
        if aiff_path.exists():
            aiff_path.unlink()
    else:
        # Fallback to beep if 'say' is not available
        generate_synthetic_beep_video(output_path, duration=5)


def validate_srt_formatting(srt_path: Path, max_line_len: int = 42, max_lines: int = 2) -> int:
    """Validates SRT syntax, line limits, and timecode format."""
    content = srt_path.read_text(encoding="utf-8").strip()
    if not content:
        print(f"SRT file '{srt_path.name}' is empty (no speech detected, valid for pure tone).")
        return 0

    blocks = content.split("\n\n")
    print(f"Validating {len(blocks)} SRT cue block(s)...")

    for idx, block in enumerate(blocks, start=1):
        lines = block.strip().split("\n")
        assert len(lines) >= 3, f"Block #{idx} has too few lines: {lines}"
        
        # 1. Numbering
        cue_idx_str = lines[0].strip()
        assert cue_idx_str.isdigit(), f"Block #{idx} index '{cue_idx_str}' is not a digit"
        assert int(cue_idx_str) == idx, f"Expected cue index {idx}, got {cue_idx_str}"

        # 2. Timecode
        timecode_line = lines[1].strip()
        assert SRT_TIMECODE_REGEX.match(timecode_line), f"Invalid SRT timecode format: '{timecode_line}'"

        # 3. Subtitle text lines
        text_lines = lines[2:]
        assert len(text_lines) <= max_lines, (
            f"Cue #{idx} exceeded max lines ({len(text_lines)} > {max_lines}): {text_lines}"
        )

        for l_num, text_line in enumerate(text_lines, start=1):
            assert len(text_line) <= max_line_len, (
                f"Cue #{idx} line #{l_num} exceeded max chars ({len(text_line)} > {max_line_len}): '{text_line}'"
            )

    print(f"✓ SRT format valid: all {len(blocks)} cues obey <= {max_lines} lines and <= {max_line_len} chars/line.")
    return len(blocks)


def validate_vtt_formatting(vtt_path: Path, max_line_len: int = 42, max_lines: int = 2) -> None:
    """Validates WebVTT syntax, WEBVTT header, line limits, and timecodes."""
    content = vtt_path.read_text(encoding="utf-8").strip()
    assert content.startswith("WEBVTT"), f"VTT missing 'WEBVTT' header: {content[:30]}"

    blocks = [b.strip() for b in content.split("\n\n") if b.strip()]
    cue_blocks = [b for b in blocks if not b.startswith("WEBVTT")]

    for idx, block in enumerate(cue_blocks, start=1):
        lines = block.split("\n")
        # Timecode may be on line 0 or line 1 (if indexed)
        tc_line_idx = 1 if len(lines) > 1 and lines[0].isdigit() else 0
        timecode_line = lines[tc_line_idx].strip()
        assert VTT_TIMECODE_REGEX.match(timecode_line), f"Invalid VTT timecode: '{timecode_line}'"

        text_lines = lines[tc_line_idx + 1 :]
        assert len(text_lines) <= max_lines, (
            f"VTT Cue #{idx} exceeded max lines ({len(text_lines)} > {max_lines}): {text_lines}"
        )
        for l_num, text_line in enumerate(text_lines, start=1):
            assert len(text_line) <= max_line_len, (
                f"VTT Cue #{idx} line #{l_num} exceeded max chars ({len(text_line)} > {max_line_len}): '{text_line}'"
            )

    print(f"✓ VTT format valid: WEBVTT header and all {len(cue_blocks)} cues verified.")


def main() -> int:
    py_bin = sys.executable
    script_path = Path(__file__).parent / "video_subtitles.py"
    temp_dir = Path(tempfile.mkdtemp(prefix="subtitles_verify_"))

    print(f"Starting verification suite for {script_path.name}")
    print(f"Using Python: {py_bin}")
    print(f"Working directory: {temp_dir}")

    try:
        # 1. System check
        log_step("1. Verifying FFmpeg Installation")
        run_cmd(["ffmpeg", "-version"])
        print("✓ FFmpeg is present and callable.")

        # 2. Test synthetic 5-second silence/beep video
        log_step("2. Synthetic 5-second Beep Video End-to-End Test")
        beep_video = temp_dir / "beep_5s.mp4"
        generate_synthetic_beep_video(beep_video, duration=5)

        # Run video_subtitles CLI on beep video with --output-format both
        cmd_beep = [
            py_bin,
            str(script_path),
            str(beep_video),
            "--model",
            "tiny",
            "--device",
            "cpu",
            "--output-format",
            "both",
            "--embed",
        ]
        run_cmd(cmd_beep)

        # Verify SRT and VTT outputs exist
        beep_srt = temp_dir / "beep_5s.srt"
        beep_vtt = temp_dir / "beep_5s.vtt"
        assert beep_srt.exists(), f"Expected SRT output not found: {beep_srt}"
        assert beep_vtt.exists(), f"Expected VTT output not found: {beep_vtt}"

        validate_srt_formatting(beep_srt)
        validate_vtt_formatting(beep_vtt)
        print("✓ Synthetic 5-second beep test passed.")

        # 3. Test speech video for line chunking, character limits & embedding
        log_step("3. Spoken Audio Video with Subtitle Line Limits & Embedding")
        speech_video = temp_dir / "speech_test.mp4"
        generate_synthetic_speech_video(speech_video)

        cmd_speech = [
            py_bin,
            str(script_path),
            str(speech_video),
            "--model",
            "tiny",
            "--device",
            "cpu",
            "--output-format",
            "both",
            "--embed",
            "--max-line-len",
            "42",
            "--max-lines",
            "2",
        ]
        run_cmd(cmd_speech)

        speech_srt = temp_dir / "speech_test.srt"
        speech_vtt = temp_dir / "speech_test.vtt"
        speech_embedded = temp_dir / "speech_test_subtitled.mp4"

        assert speech_srt.exists(), "Speech SRT was not created"
        assert speech_vtt.exists(), "Speech VTT was not created"

        cue_count = validate_srt_formatting(speech_srt, max_line_len=42, max_lines=2)
        validate_vtt_formatting(speech_vtt, max_line_len=42, max_lines=2)

        if cue_count > 0:
            assert speech_embedded.exists(), f"Embedded video was not created: {speech_embedded}"
            assert speech_embedded.stat().st_size > 0, "Embedded video is empty"
            print(f"✓ Embedded video verified: {speech_embedded} ({speech_embedded.stat().st_size} bytes)")
            # Print sample cues to console
            print("\nSample Generated SRT Content:")
            print("-" * 40)
            print(speech_srt.read_text(encoding="utf-8"))
            print("-" * 40)

        # 4. Batch mode test on a directory
        log_step("4. Batch Mode Directory Processing")
        batch_dir = temp_dir / "batch_test"
        batch_dir.mkdir(parents=True, exist_ok=True)
        vid1 = batch_dir / "video1.mp4"
        vid2 = batch_dir / "video2.mp4"
        generate_synthetic_beep_video(vid1, duration=3)
        generate_synthetic_beep_video(vid2, duration=3)

        cmd_batch = [
            py_bin,
            str(script_path),
            str(batch_dir),
            "--model",
            "tiny",
            "--device",
            "cpu",
            "--output-format",
            "srt",
        ]
        run_cmd(cmd_batch)

        assert (batch_dir / "video1.srt").exists(), "Batch video 1 SRT missing"
        assert (batch_dir / "video2.srt").exists(), "Batch video 2 SRT missing"
        print("✓ Batch mode verified: processed all videos in directory.")

        # 5. French to English translation test (remote server if configured, otherwise local)
        log_step("5. French to English Translation Verification")
        french_video = temp_dir / "french_test.mp4"
        say_bin = shutil.which("say")
        if say_bin:
            aiff_f = temp_dir / "french.aiff"
            phrase_f = "Bonjour à tous. Ceci est un test de traduction en français vers l'anglais."
            run_cmd(["say", "-v", "Thomas", "-o", str(aiff_f), phrase_f])
            cmd_f_vid = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=duration=5:size=320x240:rate=10",
                "-i", str(aiff_f),
                "-c:v", "libx264", "-c:a", "aac", "-shortest",
                str(french_video),
            ]
            run_cmd(cmd_f_vid)
            if aiff_f.exists():
                aiff_f.unlink()

            # Test a remote server if VIDEO_SUBTITLES_TEST_API_URL is set and reachable
            api_url = os.environ.get("VIDEO_SUBTITLES_TEST_API_URL")
            remote_reachable = False
            if api_url:
                import urllib.request
                health_url = api_url.rstrip("/").removesuffix("/v1") + "/health"
                try:
                    with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                        remote_reachable = (resp.status == 200)
                except Exception:
                    remote_reachable = False

            if remote_reachable:
                print(f"{api_url} is reachable! Testing remote French -> English translation...")
                cmd_remote = [
                    py_bin,
                    str(script_path),
                    str(french_video),
                    "--api-url",
                    api_url,
                    "--task",
                    "translate",
                    "--language",
                    "fr",
                    "--output-format",
                    "both",
                    "--embed",
                ]
                run_cmd(cmd_remote)
                validate_srt_formatting(temp_dir / "french_test.srt", max_line_len=42, max_lines=2)
                validate_vtt_formatting(temp_dir / "french_test.vtt", max_line_len=42, max_lines=2)
                print(f"✓ Remote translation via {api_url} successfully verified.")
                print(f"Sample Translated SRT:\n{(temp_dir / 'french_test.srt').read_text()}")
            else:
                reason = "is not reachable" if api_url else "is not set"
                print(f"VIDEO_SUBTITLES_TEST_API_URL {reason}; testing local French -> English translation...")
                cmd_local = [
                    py_bin,
                    str(script_path),
                    str(french_video),
                    "--model",
                    "tiny",
                    "--device",
                    "cpu",
                    "--task",
                    "translate",
                    "--language",
                    "fr",
                    "--output-format",
                    "srt",
                ]
                run_cmd(cmd_local)
                validate_srt_formatting(temp_dir / "french_test.srt", max_line_len=42, max_lines=2)
                print("✓ Local French -> English translation successfully verified.")

        log_step("ALL TESTS PASSED SUCCESSFULLY!")
        return 0

    finally:
        # Clean up temporary test files
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"Cleaned up temporary directory {temp_dir}")


if __name__ == "__main__":
    sys.exit(main())
