"""
test_video_subtitles.py - Unit and Integration Tests for video_subtitles.py
Uses Python standard library unittest.
"""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from video_subtitles import (
    SubtitleCue,
    WordTiming,
    can_fit_in_cue,
    check_ffmpeg_installed,
    check_remote_api_health,
    chunk_segment_text_into_cues,
    chunk_words_into_cues,
    detect_device_and_compute_type,
    discover_video_files,
    embed_subtitles_into_container,
    extract_audio_track,
    format_cue_lines,
    format_timestamp,
    join_words_clean,
    normalize_api_url,
    render_srt,
    render_vtt,
    split_long_word,
)


class TestTimecodeFormatting(unittest.TestCase):
    def test_srt_timecode_zero(self):
        self.assertEqual(format_timestamp(0.0, decimal_sep=","), "00:00:00,000")

    def test_srt_timecode_fractional(self):
        self.assertEqual(format_timestamp(1.5, decimal_sep=","), "00:00:01,500")
        self.assertEqual(format_timestamp(65.123, decimal_sep=","), "00:01:05,123")

    def test_srt_timecode_hours(self):
        self.assertEqual(format_timestamp(3661.045, decimal_sep=","), "01:01:01,045")

    def test_vtt_timecode_separator(self):
        self.assertEqual(format_timestamp(12.345, decimal_sep="."), "00:00:12.345")

    def test_negative_timestamp_clamped(self):
        self.assertEqual(format_timestamp(-5.0), "00:00:00,000")


class TestLineWrappingAndChunking(unittest.TestCase):
    def test_split_long_word(self):
        word = "a" * 100
        parts = split_long_word(word, max_len=42)
        self.assertEqual(len(parts), 3)
        self.assertEqual(len(parts[0]), 42)
        self.assertEqual(len(parts[1]), 42)
        self.assertEqual(len(parts[2]), 16)

    def test_short_text_single_line(self):
        text = "Hello world."
        lines = format_cue_lines(text.split(), max_line_len=42, max_lines=2)
        self.assertEqual(lines, ["Hello world."])
        self.assertTrue(can_fit_in_cue(text.split(), max_line_len=42, max_lines=2))

    def test_medium_text_two_balanced_lines(self):
        text = "This is a demonstration of how subtitles look."
        words = text.split()
        self.assertTrue(can_fit_in_cue(words, max_line_len=42, max_lines=2))
        lines = format_cue_lines(words, max_line_len=42, max_lines=2)
        self.assertLessEqual(len(lines), 2)
        for line in lines:
            self.assertLessEqual(len(line), 42)

    def test_long_sentence_fallback_chunker(self):
        long_text = (
            "We are testing the automatic subtitle chunking system to ensure that regardless "
            "of how long the speaker talks without pausing, every single subtitle cue produced "
            "contains at most two lines and neither line exceeds forty-two characters."
        )
        cues = chunk_segment_text_into_cues(
            start=0.0,
            end=12.0,
            text=long_text,
            start_index=1,
            max_line_len=42,
            max_lines=2,
        )
        self.assertGreater(len(cues), 1)
        for cue in cues:
            self.assertLessEqual(len(cue.lines), 2, f"Cue #{cue.index} has more than 2 lines")
            for line in cue.lines:
                self.assertLessEqual(
                    len(line), 42, f"Cue #{cue.index} line exceeds 42 chars: '{line}'"
                )
            self.assertGreaterEqual(cue.end, cue.start)

    def test_word_timings_chunking(self):
        words = [
            WordTiming(w, i * 0.35, (i + 1) * 0.35)
            for i, w in enumerate(
                "Artificial intelligence has revolutionized natural language processing and modern transcription models.".split()
            )
        ]
        cues = chunk_words_into_cues(
            words,
            start_index=1,
            max_line_len=42,
            max_lines=2,
            max_cue_duration=5.0,
        )
        self.assertGreaterEqual(len(cues), 2)
        for cue in cues:
            self.assertLessEqual(len(cue.lines), 2)
            for line in cue.lines:
                self.assertLessEqual(len(line), 42)


class TestSubtitleRendering(unittest.TestCase):
    def test_render_srt(self):
        cues = [
            SubtitleCue(1, 0.0, 2.5, ["First line", "Second line"]),
            SubtitleCue(2, 3.0, 5.2, ["Third line"]),
        ]
        rendered = render_srt(cues)
        self.assertIn("1\n00:00:00,000 --> 00:00:02,500\nFirst line\nSecond line", rendered)
        self.assertIn("2\n00:00:03,000 --> 00:00:05,200\nThird line", rendered)

    def test_render_vtt(self):
        cues = [SubtitleCue(1, 0.0, 2.5, ["First line"])]
        rendered = render_vtt(cues)
        self.assertTrue(rendered.startswith("WEBVTT\n\n"))
        self.assertIn("00:00:00.000 --> 00:00:02.500", rendered)

    def test_render_empty(self):
        self.assertEqual(render_srt([]), "")
        self.assertEqual(render_vtt([]), "WEBVTT\n\n")


class TestFFmpegIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_ffmpeg_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_ffmpeg_present(self):
        self.assertTrue(check_ffmpeg_installed(), "FFmpeg should be installed and on PATH")

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required for audio extraction tests")
    def test_extract_audio_cleanup(self):
        vid_path = self.temp_dir / "test.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1:size=160x120:rate=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(vid_path),
            ],
            check=True,
        )

        extracted_file_path = None
        with extract_audio_track(vid_path) as wav_path:
            extracted_file_path = wav_path
            self.assertTrue(wav_path.exists())
            self.assertGreater(wav_path.stat().st_size, 0)

        # After exiting context manager, temp WAV must be automatically removed
        self.assertFalse(extracted_file_path.exists())

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required for container embedding tests")
    def test_embed_subtitles_mkv_and_mp4(self):
        vid_path = self.temp_dir / "base.mp4"
        srt_path = self.temp_dir / "subs.srt"
        out_mp4 = self.temp_dir / "out.mp4"
        out_mkv = self.temp_dir / "out.mkv"
        out_webm = self.temp_dir / "out.webm"
        out_avi = self.temp_dir / "out.avi"

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1:size=160x120:rate=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(vid_path),
            ],
            check=True,
        )
        srt_path.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello world\n", encoding="utf-8")

        # MP4 embedding (mov_text)
        embed_subtitles_into_container(vid_path, srt_path, output_path=out_mp4, language="en")
        self.assertTrue(out_mp4.exists())
        self.assertGreater(out_mp4.stat().st_size, 0)

        # MKV embedding (srt)
        embed_subtitles_into_container(vid_path, srt_path, output_path=out_mkv, language="en")
        self.assertTrue(out_mkv.exists())
        self.assertGreater(out_mkv.stat().st_size, 0)

        # WebM embedding (webvtt) with native WebM container
        webm_vid = self.temp_dir / "base.webm"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1:size=160x120:rate=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:v",
                "libvpx-vp9",
                "-c:a",
                "libopus",
                str(webm_vid),
            ],
            check=True,
        )
        embed_subtitles_into_container(webm_vid, srt_path, output_path=out_webm, language="en")
        self.assertTrue(out_webm.exists())
        self.assertGreater(out_webm.stat().st_size, 0)

        # Incompatible stream copy (e.g. H264 MP4 to WebM container) gracefully returns None
        bad_webm = embed_subtitles_into_container(vid_path, srt_path, output_path=self.temp_dir / "bad.webm", language="en")
        self.assertIsNone(bad_webm)

        # Unsupported container (AVI) should be skipped gracefully (returns None, no error)
        result_avi = embed_subtitles_into_container(vid_path, srt_path, output_path=out_avi, language="en")
        self.assertIsNone(result_avi)

    def test_embed_collision_guard(self):
        vid_path = self.temp_dir / "base.mp4"
        srt_path = self.temp_dir / "subs.srt"
        vid_path.write_text("fake video content", encoding="utf-8")
        srt_path.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            embed_subtitles_into_container(vid_path, srt_path, output_path=vid_path)


class TestBatchDiscoveryAndPunctuation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_batch_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_join_words_clean(self):
        tokens = ["Hello", ",", "world", "!"]
        self.assertEqual(join_words_clean(tokens), "Hello, world!")

        contraction_tokens = ["It", "'s", "time", "."]
        self.assertEqual(join_words_clean(contraction_tokens), "It's time.")

    def test_discover_video_files_filtering(self):
        valid1 = self.temp_dir / "video1.mp4"
        valid2 = self.temp_dir / "video2.mkv"
        subtitled = self.temp_dir / "video1_subtitled.mp4"
        appledouble = self.temp_dir / "._video1.mp4"
        hidden = self.temp_dir / ".hidden.mp4"
        non_video = self.temp_dir / "notes.txt"

        for p in [valid1, valid2, subtitled, appledouble, hidden, non_video]:
            p.write_text("dummy", encoding="utf-8")

        discovered = discover_video_files(self.temp_dir)
        discovered_names = [p.name for p in discovered]
        self.assertIn("video1.mp4", discovered_names)
        self.assertIn("video2.mkv", discovered_names)
        self.assertNotIn("video1_subtitled.mp4", discovered_names)
        self.assertNotIn("._video1.mp4", discovered_names)
        self.assertNotIn(".hidden.mp4", discovered_names)
        self.assertNotIn("notes.txt", discovered_names)


class TestDeviceDetection(unittest.TestCase):
    def test_device_resolution(self):
        dev, compute = detect_device_and_compute_type(device_arg="cpu")
        self.assertEqual(dev, "cpu")
        self.assertEqual(compute, "int8")

        dev, compute = detect_device_and_compute_type(device_arg="cuda")
        self.assertEqual(dev, "cuda")
        self.assertEqual(compute, "float16")


class TestRemoteAPIAndTranslation(unittest.TestCase):
    def test_normalize_api_url(self):
        self.assertEqual(normalize_api_url("http://whisper.example.com:8082"), "http://whisper.example.com:8082/v1")
        self.assertEqual(normalize_api_url("http://whisper.example.com:8082/"), "http://whisper.example.com:8082/v1")
        self.assertEqual(normalize_api_url("http://whisper.example.com:8082/v1"), "http://whisper.example.com:8082/v1")
        self.assertEqual(normalize_api_url("http://whisper.example.com:8082/v1/"), "http://whisper.example.com:8082/v1")

    @unittest.skipUnless(
        check_remote_api_health("http://whisper.example.com:8082", timeout=1.0),
        "Remote Whisper server whisper.example.com:8082 is not reachable",
    )
    def test_remote_ai_jr_connectivity(self):
        is_healthy = check_remote_api_health("http://whisper.example.com:8082")
        self.assertTrue(is_healthy, "whisper.example.com:8082 should be reachable and healthy")


if __name__ == "__main__":
    unittest.main()
