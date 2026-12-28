"""
test_video_subtitles.py - Unit and Integration Tests for video_subtitles.py
Uses Python standard library unittest.
"""

import contextlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import httpx
import numpy as np
from types import SimpleNamespace
import unittest
from unittest import mock

import video_subtitles
from video_subtitles_service.tests.fake_stt import FakeSTT
from video_subtitles import (
    SubtitleCue,
    WordTiming,
    can_fit_in_cue,
    cap_cue_durations,
    fill_transcript_gaps,
    find_transcript_gaps,
    detect_repeated_cue_runs,
    detect_word_loops,
    trim_cues_to_speech,
    check_ffmpeg_installed,
    check_remote_api_health,
    build_parser,
    chunk_segment_text_into_cues,
    chunk_words_into_cues,
    detect_device_and_compute_type,
    discover_video_files,
    embed_subtitles_into_container,
    export_subtitles,
    extract_audio_track,
    format_cue_lines,
    format_timestamp,
    join_words_clean,
    load_whisper_model,
    main,
    normalize_api_url,
    render_srt,
    render_vtt,
    request_remote_inference,
    split_long_word,
    transcribe_video_file,
)


def make_test_video(path: Path) -> None:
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
            str(path),
        ],
        check=True,
    )


def subtitle_stream_language(path: Path) -> str:
    return subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "s:0",
            "-show_entries", "stream_tags=language", "-of", "csv=p=0", str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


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

    def test_render_vtt_escapes_markup(self):
        rendered = render_vtt([SubtitleCue(1, 0.0, 1.0, ["Q&A <b>"])])
        self.assertTrue(rendered.startswith("WEBVTT\n\n1\n"))
        self.assertIn("Q&amp;A &lt;b&gt;", rendered)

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
        self.assertEqual(subtitle_stream_language(out_mp4), "eng")

        # MKV embedding (srt)
        embed_subtitles_into_container(vid_path, srt_path, output_path=out_mkv, language="de")
        self.assertTrue(out_mkv.exists())
        self.assertGreater(out_mkv.stat().st_size, 0)
        self.assertEqual(subtitle_stream_language(out_mkv), "ger")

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
        embed_subtitles_into_container(webm_vid, srt_path, output_path=out_webm, language="french")
        self.assertTrue(out_webm.exists())
        self.assertGreater(out_webm.stat().st_size, 0)
        self.assertEqual(subtitle_stream_language(out_webm), "fre")

        # Incompatible stream copy (e.g. H264 MP4 to WebM container) raises
        with self.assertRaises(RuntimeError):
            embed_subtitles_into_container(vid_path, srt_path, output_path=self.temp_dir / "bad.webm", language="en")
        self.assertFalse((self.temp_dir / "bad.webm").exists(), "Partial output must be removed")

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

        quoted_tokens = ["He", "said", "'hello'", "to", "me"]
        self.assertEqual(join_words_clean(quoted_tokens), "He said 'hello' to me")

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

    def test_discover_skips_hidden_folders(self):
        trash = self.temp_dir / ".Trashes" / "501"
        trash.mkdir(parents=True)
        (trash / "deleted.mp4").write_text("dummy", encoding="utf-8")
        visible = self.temp_dir / "sub" / "kept.mp4"
        visible.parent.mkdir()
        visible.write_text("dummy", encoding="utf-8")
        self.assertEqual(discover_video_files(self.temp_dir), [visible])

    def test_discover_allows_hidden_parent_of_input(self):
        hidden_root = self.temp_dir / ".hidden_parent"
        hidden_root.mkdir()
        video = hidden_root / "clip.mp4"
        video.write_text("dummy", encoding="utf-8")
        self.assertEqual(discover_video_files(hidden_root), [video])

    def test_discover_reports_unreadable_folders_instead_of_skipping_them(self):
        video = self.temp_dir / "a.mp4"
        video.write_text("dummy", encoding="utf-8")
        locked = self.temp_dir / "locked"
        errors = {
            "top": PermissionError(13, "Permission denied", str(self.temp_dir)),
            "sub": PermissionError(13, "Permission denied", str(locked)),
            "gone": FileNotFoundError(2, "No such file or directory", str(self.temp_dir / "gone")),
        }

        def walk(names):
            def fake_walk(top, onerror):
                for name in names:
                    onerror(errors[name])
                yield str(top), [], ["a.mp4"]
            return fake_walk

        with mock.patch.object(video_subtitles.os, "walk", walk(["sub", "gone"])):
            # Generation: an unreadable subfolder raises; a subfolder removed mid-walk is not an error
            with self.assertRaises(PermissionError):
                discover_video_files(self.temp_dir)
            unreadable = []
            self.assertEqual(discover_video_files(self.temp_dir, unreadable), [video])
            self.assertEqual(unreadable, [(locked, errors["sub"])])
        with mock.patch.object(video_subtitles.os, "walk", walk(["top"])), self.assertRaises(PermissionError):
            discover_video_files(self.temp_dir, [])


class TestDeviceDetection(unittest.TestCase):
    def test_device_resolution(self):
        dev, compute = detect_device_and_compute_type(device_arg="cpu")
        self.assertEqual(dev, "cpu")
        self.assertEqual(compute, "int8")

        dev, compute = detect_device_and_compute_type(device_arg="cuda")
        self.assertEqual(dev, "cuda")
        self.assertEqual(compute, "float16")


class TestEnvFile(unittest.TestCase):
    def test_load_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "# comment\n"
                "\n"
                "VS_TEST_PLAIN=plain\n"
                "export VS_TEST_EXPORTED = 'quoted value'\n"
                'VS_TEST_DOUBLE="a=b"\n'
                "VS_TEST_SHELL=from-file\n"
                "not a variable\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"VS_TEST_SHELL": "from-shell"}):
                video_subtitles.load_env_file(env_path)
                self.assertEqual(os.environ["VS_TEST_PLAIN"], "plain")
                self.assertEqual(os.environ["VS_TEST_EXPORTED"], "quoted value")
                self.assertEqual(os.environ["VS_TEST_DOUBLE"], "a=b")
                self.assertEqual(os.environ["VS_TEST_SHELL"], "from-shell", "Shell must win over .env")
            self.assertNotIn("VS_TEST_PLAIN", os.environ)

    def test_missing_env_file_is_ignored(self):
        video_subtitles.load_env_file(Path(tempfile.gettempdir()) / "no-such-dir" / ".env")


class TestRemoteAPIAndTranslation(unittest.TestCase):
    def test_normalize_api_url(self):
        self.assertEqual(normalize_api_url("http://gpu-server:8000"), "http://gpu-server:8000/v1")
        self.assertEqual(normalize_api_url("http://gpu-server:8000/"), "http://gpu-server:8000/v1")
        self.assertEqual(normalize_api_url("http://gpu-server:8000/v1"), "http://gpu-server:8000/v1")
        self.assertEqual(normalize_api_url("http://gpu-server:8000/v1/"), "http://gpu-server:8000/v1")

    @unittest.skipUnless(
        os.environ.get("VIDEO_SUBTITLES_TEST_API_URL"),
        "Set VIDEO_SUBTITLES_TEST_API_URL to test against a live remote server",
    )
    def test_live_remote_server_is_healthy(self):
        api_url = os.environ["VIDEO_SUBTITLES_TEST_API_URL"]
        self.assertTrue(check_remote_api_health(api_url), f"{api_url} should be reachable and healthy")


class TestTranscriptionAssembly(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_assembly_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required for audio extraction")
    def test_word_pieces_merge_and_segments_do_not_overlap(self):
        vid_path = self.temp_dir / "clip.mp4"
        make_test_video(vid_path)

        def word(text, start, end):
            return SimpleNamespace(word=text, start=start, end=end, probability=0.9)

        segments = [
            SimpleNamespace(start=0.0, end=1.0, text=" Q&A time", words=[
                word(" Q", 0.0, 0.2), word("&A", 0.2, 0.4), word(" time", 0.4, 0.45),
            ]),
            # A very short word gets a 0.1s minimum duration, which would overlap the next segment
            SimpleNamespace(start=0.6, end=0.61, text=" ok", words=[word(" ok", 0.6, 0.61)]),
            SimpleNamespace(start=0.65, end=1.0, text=" next", words=[word(" next", 0.65, 1.0)]),
        ]
        info = SimpleNamespace(duration=1.0, language="en", language_probability=1.0)
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (iter(segments), info)

        result = transcribe_video_file(vid_path, model=fake_model, show_progress=False)

        self.assertEqual(result.cues[0].text, "Q&A time")
        for prev_cue, next_cue in zip(result.cues, result.cues[1:]):
            self.assertLessEqual(prev_cue.end, next_cue.start)

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required for audio extraction")
    def test_transcription_loop_logs_a_warning(self):
        # Whisper can latch onto a phrase in translate mode and repeat it for the
        # rest of the audio; the run of identical cues must be flagged loudly.
        vid_path = self.temp_dir / "clip.mp4"
        make_test_video(vid_path)

        def word(text, start, end):
            return SimpleNamespace(word=text, start=start, end=end, probability=0.9)

        segments = [
            SimpleNamespace(
                start=float(i), end=float(i) + 0.5, text=" I wasn't there.",
                words=[word(" I wasn't there.", float(i), float(i) + 0.5)],
            )
            for i in range(4)
        ]
        info = SimpleNamespace(duration=4.0, language="en", language_probability=1.0)
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (iter(segments), info)

        with self.assertLogs("video_subtitles", level="WARNING") as logs:
            transcribe_video_file(vid_path, model=fake_model, show_progress=False)
        self.assertTrue(
            any("transcription loop" in message for message in logs.output)
        )


class TestModelLoading(unittest.TestCase):
    def test_invalid_model_name_is_not_retried(self):
        with mock.patch.object(
            video_subtitles, "WhisperModel", side_effect=ValueError("Invalid model size 'mediun'")
        ) as fake:
            with self.assertRaises(ValueError):
                load_whisper_model("mediun", device="cpu")
        self.assertEqual(fake.call_count, 1)


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_cli_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_rejects_invalid_numbers(self):
        for flag in ("--max-line-len", "--max-lines", "--beam-size", "--api-timeout"):
            with self.subTest(flag=flag), mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    main([str(self.temp_dir), flag, "0"])

    def test_output_dir_mirrors_input_tree(self):
        in_dir = self.temp_dir / "in"
        out_dir = self.temp_dir / "out"
        for sub in ("a", "b"):
            (in_dir / sub).mkdir(parents=True)
            (in_dir / sub / "clip.mp4").write_text("dummy", encoding="utf-8")

        def fake_transcribe(video_path, **kwargs):
            cue = SubtitleCue(1, 0.0, 1.0, [video_path.parent.name])
            return video_subtitles.TranscriptionResult(video_path, "en", 1.0, 1.0, [cue])

        with mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")), \
                mock.patch.object(video_subtitles, "transcribe_video_file", side_effect=fake_transcribe):
            self.assertEqual(main([str(in_dir), "-o", str(out_dir)]), 0)

        self.assertIn("\na\n", (out_dir / "a" / "clip.srt").read_text(encoding="utf-8"))
        self.assertIn("\nb\n", (out_dir / "b" / "clip.srt").read_text(encoding="utf-8"))


class TestFormattingEdgeCases(unittest.TestCase):
    def test_single_line_limit(self):
        words = "one two three four five six seven eight nine ten".split()
        self.assertFalse(can_fit_in_cue(words, max_line_len=20, max_lines=1))
        self.assertTrue(can_fit_in_cue([], max_line_len=20, max_lines=1))
        self.assertEqual(format_cue_lines([], max_line_len=20), [])

    def test_three_line_limit(self):
        words = "one two three four five six seven eight nine ten".split()
        self.assertTrue(can_fit_in_cue(words, max_line_len=20, max_lines=3))
        lines = format_cue_lines(words, max_line_len=20, max_lines=3)
        self.assertLessEqual(len(lines), 3)
        for line in lines:
            self.assertLessEqual(len(line), 20)

    def test_long_word_timing_is_split(self):
        cues = chunk_words_into_cues([WordTiming("x" * 50, 0.0, 1.0)], max_line_len=20)
        self.assertEqual("".join(line for cue in cues for line in cue.lines), "x" * 50)

    def test_long_pause_starts_new_cue(self):
        words = [WordTiming("Hello", 0.0, 0.5), WordTiming("again", 3.0, 3.5)]
        self.assertEqual(len(chunk_words_into_cues(words)), 2)

    def test_word_cues_do_not_overlap(self):
        # The 0.1s minimum cue duration would overlap the next word
        words = [WordTiming("aaaa", 1.0, 1.02), WordTiming("bbbb", 1.03, 2.0)]
        cues = chunk_words_into_cues(words, max_line_len=5, max_lines=1)
        self.assertEqual(len(cues), 2)
        self.assertLessEqual(cues[0].end, cues[1].start)

    def test_out_of_order_words_never_end_before_they_start(self):
        words = [WordTiming("aaaa", 2.0, 2.5), WordTiming("bbbb", 1.0, 1.5)]
        cues = chunk_words_into_cues(words, max_line_len=5, max_lines=1)
        self.assertEqual(len(cues), 2)
        for cue in cues:
            self.assertGreaterEqual(cue.end, cue.start)

    def test_segment_text_cues_never_overlap(self):
        cues = chunk_segment_text_into_cues(0.0, 0.05, "alpha beta gamma", max_line_len=5, max_lines=1)
        self.assertEqual(len(cues), 3)
        for prev_cue, next_cue in zip(cues, cues[1:]):
            self.assertLessEqual(prev_cue.end, next_cue.start)

    def test_lingering_cue_is_cut_after_reading_time(self):
        # The last line before a long silence must not stay up until the next speaker
        cue = SubtitleCue(1, 10.0, 30.0, ["Ciao."])
        cap_cue_durations([cue])
        self.assertAlmostEqual(cue.end, 11.5)

    def test_cap_never_makes_cue_longer(self):
        cue = SubtitleCue(1, 0.0, 0.5, ["A much longer line of text here"])
        cap_cue_durations([cue])
        self.assertEqual(cue.end, 0.5)

    def test_short_cue_gets_minimum_display_time(self):
        cue = SubtitleCue(1, 10.0, 10.4, ["Sì."])
        video_subtitles.extend_short_cues([cue])
        self.assertAlmostEqual(cue.end, 11.0)

    def test_short_cue_uses_reading_time(self):
        text = "Non sono stato io, te lo giuro."  # 31 chars -> ~1.82s at 17 chars/s
        cue = SubtitleCue(1, 0.0, 0.5, [text])
        video_subtitles.extend_short_cues([cue])
        self.assertAlmostEqual(cue.end, len(text) / 17.0)

    def test_extension_stops_before_next_cue(self):
        cues = [SubtitleCue(1, 0.0, 0.3, ["Sì."]), SubtitleCue(2, 0.6, 1.6, ["No."])]
        video_subtitles.extend_short_cues(cues)
        self.assertAlmostEqual(cues[0].end, 0.52)
        self.assertAlmostEqual(cues[1].end, 1.6)

    def test_extension_never_shortens(self):
        cues = [SubtitleCue(1, 0.0, 0.5, ["Sì."]), SubtitleCue(2, 0.5, 1.5, ["No."])]
        video_subtitles.extend_short_cues(cues)
        self.assertEqual(cues[0].end, 0.5)
        long_cue = SubtitleCue(1, 0.0, 5.0, ["Sì."])
        video_subtitles.extend_short_cues([long_cue])
        self.assertEqual(long_cue.end, 5.0)

    def test_cue_ends_shortly_after_voice_stops(self):
        cue = SubtitleCue(1, 10.0, 30.0, ["Ciao, come stai oggi?"])
        trim_cues_to_speech([cue], [(9.8, 12.0), (30.0, 32.0)])
        self.assertAlmostEqual(cue.end, 12.5)

    def test_speech_trim_uses_last_region_under_cue(self):
        # A short pause mid-line must not cut the line early
        cue = SubtitleCue(1, 0.0, 10.0, ["one", "two"])
        trim_cues_to_speech([cue], [(0.0, 2.0), (3.0, 5.0)])
        self.assertAlmostEqual(cue.end, 5.5)

    def test_next_speaker_voice_does_not_hold_previous_cue(self):
        # Whisper stretched cue 1 to 7.0; the next voice starts at 6.75, just before cue 2
        first = SubtitleCue(1, 0.0, 7.0, ["Hello there, how are you today?"])
        second = SubtitleCue(2, 7.0, 9.5, ["I am fine, thank you."])
        trim_cues_to_speech([first, second], [(0.0, 1.86), (6.75, 7.86)])
        self.assertAlmostEqual(first.end, 2.36)
        self.assertAlmostEqual(second.end, 8.36)

    def test_speech_trim_never_extends_and_keeps_minimum(self):
        long_cue = SubtitleCue(1, 0.0, 2.0, ["a"])
        short_speech = SubtitleCue(2, 5.0, 9.0, ["b"])
        no_speech = SubtitleCue(3, 20.0, 25.0, ["c"])
        trim_cues_to_speech([long_cue, short_speech, no_speech], [(0.0, 4.0), (5.0, 5.1)])
        self.assertEqual(long_cue.end, 2.0)
        self.assertAlmostEqual(short_speech.end, 6.0)
        self.assertEqual(no_speech.end, 25.0)

    def test_repeated_cue_runs_are_detected(self):
        cues = [
            SubtitleCue(1, 0.0, 1.0, ["Hi there"]),
            SubtitleCue(2, 1.0, 2.0, ["I wasn't there."]),
            SubtitleCue(3, 2.0, 3.0, ["I wasn't there."]),
            SubtitleCue(4, 3.0, 4.0, ["I wasn't there."]),
            SubtitleCue(5, 4.0, 5.0, ["Something new"]),
        ]
        runs = detect_repeated_cue_runs(cues)
        self.assertEqual(runs, [(1, 3, "I wasn't there.")])

    def test_short_repeats_are_not_flagged(self):
        cues = [SubtitleCue(i, float(i), float(i) + 1.0, ["Hey hey"]) for i in range(2)]
        self.assertEqual(detect_repeated_cue_runs(cues), [])

    def test_repeated_run_matches_across_line_breaks_and_spacing(self):
        cues = [
            SubtitleCue(1, 0.0, 1.0, ["I wasn't", "there."]),
            SubtitleCue(2, 1.0, 2.0, ["I wasn't there."]),
            SubtitleCue(3, 2.0, 3.0, ["  I   wasn't there. "]),
        ]
        runs = detect_repeated_cue_runs(cues)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0][:2], (0, 2))

    def test_blank_cues_do_not_form_a_run(self):
        cues = [SubtitleCue(i, float(i), float(i) + 1.0, [""]) for i in range(4)]
        self.assertEqual(detect_repeated_cue_runs(cues), [])

    def test_multiple_repeated_runs_are_all_reported(self):
        cues = [
            SubtitleCue(i, float(i), float(i) + 0.5, ["aaa"] if i < 3 else "bbb")
            for i in range(6)
        ]
        runs = detect_repeated_cue_runs(cues)
        self.assertEqual([r[:2] for r in runs], [(0, 2), (3, 5)])

    def test_min_run_threshold_is_respected(self):
        cues = [SubtitleCue(1, 0.0, 1.0, ["same"]) for _ in range(4)]
        self.assertEqual(detect_repeated_cue_runs(cues, min_run=5), [])

    @staticmethod
    def split_phrase_loop():
        """Synthetic: normal speech, then Whisper loops 'ein kleiner Schuh' split differently per cue (review follow-up)."""
        speech = [
            "Guten Morgen, wie war die Reise?",
            "Lang, aber der Zug war pünktlich.",
            "Hast du die Schuhe mitgebracht?",
            "Nur einen, der andere ist verloren.",
        ]
        splits = [
            "ein kleiner Schuh, ein kleiner Schuh,",
            "kleiner Schuh,",
            "ein kleiner Schuh, ein kleiner Schuh, ein",
            "kleiner Schuh, ein kleiner Schuh.",
            "Ein kleiner Schuh,",
        ]
        texts = speech + [splits[i % len(splits)] for i in range(62)]
        return [SubtitleCue(i + 1, 2.0 * i, 2.0 * i + 1.5, [text]) for i, text in enumerate(texts)]

    def test_split_phrase_loop_is_flagged(self):
        cues = self.split_phrase_loop()
        self.assertEqual(detect_repeated_cue_runs(cues), [])
        loops = detect_word_loops(cues)
        self.assertEqual(len(loops), 1)
        start, end, phrase = loops[0]
        self.assertEqual((start, end), (4, len(cues) - 1))
        self.assertEqual(sorted(phrase.split()), ["ein", "kleiner", "schuh"])

    def test_varied_speech_is_not_a_word_loop(self):
        texts = [
            "Where were you last night?", "At home, I swear.", "Nobody saw you at home.",
            "I was alone, watching the game.", "Which game?", "The one with the late goal.",
            "You hate football.", "People change.", "Not that much they don't.",
            "Fine, I was out.", "Out where?", "Just out. Walking.",
        ]
        cues = [SubtitleCue(i + 1, float(i), i + 0.8, [t]) for i, t in enumerate(texts)]
        self.assertEqual(detect_word_loops(cues), [])

    def test_other_words_between_copies_are_not_a_word_loop(self):
        """review follow-up: 10 cues of the phrase, 8 cues of 'good morning topicN', then the
        phrase again. The topic words between the copies are real speech, not fragments
        of the phrase, so they must not chain into a loop. The ten identical cues at the
        start are still reported by detect_repeated_cue_runs (its job, unchanged); the
        word-loop check adds nothing on top of it."""
        texts = ["good morning"] * 10
        texts += [f"good morning topic{i + 1}" for i in range(8)]
        texts.append("good morning")
        cues = [SubtitleCue(i + 1, float(i), i + 0.8, [t]) for i, t in enumerate(texts)]
        self.assertEqual(detect_repeated_cue_runs(cues), [(0, 9, "good morning")])
        self.assertEqual(detect_word_loops(cues), [])

    def test_prefix_copy_in_a_mixed_cue_does_not_tip_the_count(self):
        """The same shape with 9 identical cues: a copy that only starts a mixed cue
        ('good morning topic3') is not loop material, so it must not bring the copy count
        up to the threshold."""
        texts = ["good morning"] * 9
        texts += [f"good morning topic{i + 1}" for i in range(8)]
        texts.append("good morning")
        cues = [SubtitleCue(i + 1, float(i), i + 0.8, [t]) for i, t in enumerate(texts)]
        self.assertEqual(detect_repeated_cue_runs(cues), [(0, 8, "good morning")])
        self.assertEqual(detect_word_loops(cues), [])

    def test_suffix_copy_in_a_leading_mixed_cue_does_not_tip_the_count(self):
        """review follow-up: the leading mirror of the case above. A copy that only ends a
        mixed cue ('topic good morning') is trimmed from the span, so it must also be
        dropped from the copy count: one mixed cue before 9 pure cues is 9 copies,
        under the threshold, and the run check warns once about the 9 identical cues."""
        texts = ["topic good morning"] + ["good morning"] * 9
        cues = [SubtitleCue(i + 1, float(i), i + 0.8, [t]) for i, t in enumerate(texts)]
        runs = detect_repeated_cue_runs(cues)
        loops = detect_word_loops(cues)
        self.assertEqual(runs, [(1, 9, "good morning")])
        self.assertEqual(loops, [])
        self.assertEqual(video_subtitles._merge_cue_spans(runs + loops), [(1, 9)])

    def test_leading_mixed_cue_keeps_one_copy_per_cue_suppression(self):
        """review follow-up: one mixed cue before 10 pure cues gives exactly 10 eligible
        copies, one per cue, so the cue-level run already reports the loop and the
        word-level check stays quiet: one warning, not two."""
        texts = ["topic good morning"] + ["good morning"] * 10
        cues = [SubtitleCue(i + 1, float(i), i + 0.8, [t]) for i, t in enumerate(texts)]
        runs = detect_repeated_cue_runs(cues)
        loops = detect_word_loops(cues)
        self.assertEqual(runs, [(1, 10, "good morning")])
        self.assertEqual(loops, [])
        self.assertEqual(video_subtitles._merge_cue_spans(runs + loops), [(1, 10)])

    def test_span_of_identical_cues_is_left_to_the_run_check(self):
        """A run of identical cues with one phrase copy per cue is
        detect_repeated_cue_runs' to report; the word-loop check stays quiet about it so
        one loop never warns twice."""
        cues = [SubtitleCue(i + 1, float(i), i + 0.8, ["hello there"]) for i in range(12)]
        self.assertEqual(detect_repeated_cue_runs(cues), [(0, 11, "hello there")])
        self.assertEqual(detect_word_loops(cues), [])

    def test_identical_cues_with_two_copies_each_are_still_a_word_loop(self):
        """A run of identical cues where the phrase repeats twice per cue is more severe
        than the cue-level run (24 copies of the phrase over 12 cues), so the word-loop
        check still flags it; the pipeline merges the two warnings into one count."""
        cues = [
            SubtitleCue(i + 1, float(i), i + 0.8, ["ein kleiner Schuh, ein kleiner Schuh,"])
            for i in range(12)
        ]
        self.assertEqual(detect_repeated_cue_runs(cues), [(0, 11, "ein kleiner Schuh, ein kleiner Schuh,")])
        self.assertEqual(detect_word_loops(cues), [(0, 11, "ein kleiner schuh")])
        self.assertEqual(video_subtitles._merge_cue_spans(
            detect_repeated_cue_runs(cues) + detect_word_loops(cues)
        ), [(0, 11)])

    def test_short_refrain_is_not_a_word_loop(self):
        texts = [
            "Come on, come on,", "come on, come on!", "We're late.",
            "Come on, come on.", "All right, I'm coming.", "Thank you, thank you, thank you.",
        ]
        cues = [SubtitleCue(i + 1, float(i), i + 0.8, [t]) for i, t in enumerate(texts)]
        self.assertEqual(detect_word_loops(cues), [])

    def test_sung_chorus_is_not_a_word_loop(self):
        cues = [
            SubtitleCue(i + 1, float(i), i + 0.8, ["\u266a Hold on, hold me, hold on, hold me \u266a"])
            for i in range(20)
        ]
        self.assertEqual(detect_word_loops(cues), [])

    def test_phrase_repeated_inside_two_cues_is_not_a_word_loop(self):
        cues = [
            SubtitleCue(1, 0.0, 3.0, ["hello there " * 6]),
            SubtitleCue(2, 3.0, 6.0, ["hello there " * 6]),
            SubtitleCue(3, 6.0, 7.0, ["Goodbye."]),
        ]
        self.assertEqual(detect_word_loops(cues), [])
        self.assertEqual(detect_word_loops(cues, min_cues=2), [(0, 1, "hello there")])

    def test_overlapping_loop_spans_are_merged(self):
        merge = video_subtitles._merge_cue_spans
        self.assertEqual(merge([]), [])
        self.assertEqual(merge([(4, 9, "a"), (0, 5, "b")]), [(0, 9)])
        self.assertEqual(merge([(0, 9, "a"), (0, 9, "b")]), [(0, 9)])
        self.assertEqual(merge([(0, 2, "a"), (3, 5, "b")]), [(0, 2), (3, 5)])

    def test_one_word_said_over_and_over_is_not_a_word_loop(self):
        cues = [SubtitleCue(i + 1, float(i), i + 0.8, ["Ha ha ha ha ha ha"]) for i in range(10)]
        self.assertEqual(detect_word_loops(cues), [])

    def test_empty_inputs(self):
        self.assertEqual(chunk_words_into_cues([]), [])
        self.assertEqual(chunk_segment_text_into_cues(0.0, 1.0, "   "), [])

    def test_bad_numbers_fall_back_to_defaults(self):
        cue = SubtitleCue(1, "bad", None, ["", "text"])
        self.assertEqual((cue.start, cue.end, cue.lines), (0.0, 0.0, ["text"]))
        self.assertIn("#1", repr(cue))

    def test_non_finite_numbers_fall_back_to_defaults(self):
        cue = SubtitleCue(1, float("nan"), float("inf"), ["text"])
        self.assertEqual((cue.start, cue.end), (0.0, 0.0))
        self.assertIn("00:00:00,000 --> 00:00:00,000", render_srt([cue]))


class TestDiscoveryAndExport(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_export_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_single_file_discovery(self):
        visible = self.temp_dir / "video.mp4"
        hidden = self.temp_dir / ".video.mp4"
        for path in (visible, hidden):
            path.write_text("dummy", encoding="utf-8")
        self.assertEqual(discover_video_files(visible), [visible])
        self.assertEqual(discover_video_files(hidden), [])
        with self.assertRaises(FileNotFoundError):
            discover_video_files(self.temp_dir / "missing.mp4")

    def test_export_both_formats(self):
        result = video_subtitles.TranscriptionResult(
            self.temp_dir / "video.mp4", "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["Hi"])]
        )
        out_dir = self.temp_dir / "out"
        saved = export_subtitles(result, output_format="both", output_dir=out_dir)
        self.assertEqual(set(saved), {"srt", "vtt"})
        self.assertTrue((out_dir / "video.srt").exists())
        self.assertTrue((out_dir / "video.vtt").exists())
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["video.srt", "video.vtt"])

    def test_lang_tag_appended_to_subtitle_filenames(self):
        result = video_subtitles.TranscriptionResult(
            self.temp_dir / "video.mp4", "it", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["Ciao"])]
        )
        out_dir = self.temp_dir / "out"
        saved = export_subtitles(result, output_format="both", output_dir=out_dir, lang_tag="en")
        self.assertEqual(set(saved), {"srt", "vtt"})
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["video.en.srt", "video.en.vtt"])
        # Without a tag the plain name is kept, so both variants can coexist
        export_subtitles(result, output_format="srt", output_dir=out_dir)
        self.assertTrue((out_dir / "video.srt").exists())

    def test_sub_lang_tag_cli_option(self):
        args = build_parser().parse_args(["--sub-lang-tag", "en", "video.mp4"])
        self.assertEqual(args.sub_lang_tag, "en")
        self.assertIsNone(build_parser().parse_args(["video.mp4"]).sub_lang_tag)

    def test_subtitle_files_get_normal_permissions(self):
        result = video_subtitles.TranscriptionResult(
            self.temp_dir / "video.mp4", "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["Hi"])]
        )
        umask = os.umask(0o022)
        try:
            export_subtitles(result, output_format="srt")
            srt_path = self.temp_dir / "video.srt"
            self.assertEqual(srt_path.stat().st_mode & 0o777, 0o644)

            os.chmod(srt_path, 0o640)
            export_subtitles(result, output_format="srt")
            self.assertEqual(srt_path.stat().st_mode & 0o777, 0o640, "Existing mode must be kept")
        finally:
            os.umask(umask)

    def test_symlinked_subtitle_is_written_through(self):
        target = self.temp_dir / "real.srt"
        target.write_text("old", encoding="utf-8")
        link = self.temp_dir / "video.srt"
        link.symlink_to(target)
        result = video_subtitles.TranscriptionResult(
            self.temp_dir / "video.mp4", "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["Hi"])]
        )
        export_subtitles(result, output_format="srt")
        self.assertTrue(link.is_symlink())
        self.assertIn("Hi", target.read_text(encoding="utf-8"))

    def test_planned_subtitle_paths_match_export_naming(self):
        for i, (fmt, tag, use_out_dir) in enumerate(
            (fmt, tag, use_out_dir)
            for fmt in ("srt", "vtt", "both")
            for tag in (None, "en")
            for use_out_dir in (False, True)
        ):
            with self.subTest(fmt=fmt, tag=tag, use_out_dir=use_out_dir):
                case_dir = self.temp_dir / f"case{i}"
                case_dir.mkdir()
                video = case_dir / "video.mp4"
                out_dir = case_dir / "out" if use_out_dir else None
                result = video_subtitles.TranscriptionResult(
                    video, "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["Hi"])]
                )
                planned = video_subtitles.planned_subtitle_paths(
                    video, output_format=fmt, output_dir=out_dir, lang_tag=tag
                )
                # Planning touches nothing on disk
                self.assertFalse(any(p.exists() for p in planned.values()))
                saved = export_subtitles(result, output_format=fmt, output_dir=out_dir, lang_tag=tag)
                self.assertEqual(planned, saved)

    def test_failed_write_keeps_existing_file(self):
        srt_path = self.temp_dir / "video.srt"
        srt_path.write_text("existing", encoding="utf-8")
        result = video_subtitles.TranscriptionResult(
            self.temp_dir / "video.mp4", "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["Hi"])]
        )
        with mock.patch.object(video_subtitles.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                export_subtitles(result, output_format="srt")
        self.assertEqual(srt_path.read_text(encoding="utf-8"), "existing")
        self.assertEqual(sorted(p.name for p in self.temp_dir.iterdir()), ["video.srt"])


class TestFFmpegErrorPaths(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_ffmpeg_errors_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_missing_ffmpeg(self):
        with mock.patch.object(video_subtitles, "check_ffmpeg_installed", return_value=False):
            with self.assertRaises(RuntimeError):
                video_subtitles.ensure_ffmpeg()

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required")
    def test_extract_audio_errors(self):
        with self.assertRaises(FileNotFoundError):
            with extract_audio_track(self.temp_dir / "missing.mp4"):
                pass

        not_video = self.temp_dir / "not_video.mp4"
        not_video.write_text("not a video", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            with extract_audio_track(not_video):
                pass

        with mock.patch.object(
            video_subtitles.subprocess, "run", side_effect=subprocess.TimeoutExpired("ffmpeg", 1)
        ):
            with self.assertRaises(RuntimeError):
                with extract_audio_track(not_video):
                    pass

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required")
    def test_embed_error_paths(self):
        vid_path = self.temp_dir / "base.mp4"
        srt_path = self.temp_dir / "subs.srt"
        make_test_video(vid_path)

        with self.assertRaises(FileNotFoundError):
            embed_subtitles_into_container(self.temp_dir / "missing.mp4", srt_path)

        srt_path.write_text("", encoding="utf-8")
        self.assertIsNone(embed_subtitles_into_container(vid_path, srt_path))

        srt_path.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
        self.assertEqual(
            embed_subtitles_into_container(vid_path, srt_path),
            self.temp_dir / "base_subtitled.mp4",
        )

        out_path = self.temp_dir / "timeout.mp4"
        out_path.write_text("previous good file", encoding="utf-8")

        def slow_ffmpeg(cmd, **kwargs):
            Path(cmd[-1]).write_text("truncated", encoding="utf-8")  # FFmpeg had started writing
            raise subprocess.TimeoutExpired("ffmpeg", 1)

        with mock.patch.object(video_subtitles.subprocess, "run", side_effect=slow_ffmpeg) as fake_run:
            with self.assertRaises(RuntimeError):
                embed_subtitles_into_container(vid_path, srt_path, output_path=out_path)
        self.assertEqual(out_path.read_text(encoding="utf-8"), "previous good file")
        written_to = Path(fake_run.call_args[0][0][-1])
        self.assertNotEqual(written_to, out_path.resolve(), "FFmpeg must not write to the final path")
        self.assertTrue(written_to.name.startswith("."), "Temp output must be hidden from discovery")
        self.assertEqual(
            sorted(p.name for p in self.temp_dir.iterdir()),
            ["base.mp4", "base_subtitled.mp4", "subs.srt", "timeout.mp4"],
        )


class TestModelLoadingFallbacks(unittest.TestCase):
    def test_auto_device_without_cuda(self):
        with mock.patch.object(
            video_subtitles.ctranslate2, "get_cuda_device_count", side_effect=RuntimeError("no driver")
        ):
            self.assertEqual(detect_device_and_compute_type("auto"), ("cpu", "int8"))
        self.assertEqual(detect_device_and_compute_type("cpu", "float32"), ("cpu", "float32"))

    def test_unsupported_compute_type_falls_back(self):
        fake_model = object()
        with mock.patch.object(
            video_subtitles,
            "WhisperModel",
            side_effect=[ValueError("Requested float16 compute type, but not supported"), fake_model],
        ):
            model, device, compute = load_whisper_model("tiny", device="cpu", compute_type="float16")
        self.assertIs(model, fake_model)
        self.assertEqual((device, compute), ("cpu", "int8"))

    def test_cuda_failure_falls_back_to_cpu(self):
        fake_model = object()
        with mock.patch.object(
            video_subtitles, "WhisperModel", side_effect=[RuntimeError("CUDA driver error"), fake_model]
        ):
            _, device, _ = load_whisper_model("tiny", device="cuda")
        self.assertEqual(device, "cpu")

    def test_all_cuda_compute_types_fail_falls_back_to_cpu(self):
        fake_model = object()
        errors = [ValueError("unsupported compute type")] * 5
        with mock.patch.object(video_subtitles, "WhisperModel", side_effect=errors + [fake_model]):
            _, device, _ = load_whisper_model("tiny", device="cuda")
        self.assertEqual(device, "cpu")

    def test_cpu_failure_is_raised(self):
        with mock.patch.object(video_subtitles, "WhisperModel", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                load_whisper_model("tiny", device="cpu")

    def test_all_cpu_compute_types_fail_is_raised(self):
        with mock.patch.object(
            video_subtitles, "WhisperModel", side_effect=ValueError("unsupported compute type")
        ):
            with self.assertRaises(ValueError):
                load_whisper_model("tiny", device="cpu")


class SlowDripSTTServer:
    def __init__(self, behavior="drip"):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    self.rfile.read(int(self.headers["Content-Length"]))
                    if server.behavior == "upload":
                        time.sleep(2)
                    if server.behavior == "late-headers":
                        time.sleep(1.5)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "5")
                    self.end_headers()
                    if server.behavior in ("headers", "late-headers"):
                        time.sleep(4)
                        return
                    for index, byte in enumerate(b"{}   "):
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                        time.sleep(1)
                        if server.behavior == "stall" and index == 1:
                            time.sleep(4)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self.behavior = behavior
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join()


class WrappedTransport(httpx.BaseTransport):
    """A transport with none of httpx's private pool attributes, as after an httpx rename."""

    def __init__(self):
        self.inner = httpx.HTTPTransport()

    def handle_request(self, request):
        return self.inner.handle_request(request)

    def close(self):
        self.inner.close()


class SlowUpload:
    def __init__(self, path):
        self.file = path.open("rb")

    def __getattr__(self, name):
        return getattr(self.file, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()

    def read(self, size=-1):
        time.sleep(0.6)
        return self.file.read(size)


def remote_http_response(status_code=200, payload=None, text=None):
    request = httpx.Request("POST", "http://host:1", extensions={"timeout": {}})
    if text is not None:
        return httpx.Response(status_code, text=text, request=request)
    return httpx.Response(status_code, json=payload, request=request)


class TestRemoteAPIClient(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_remote_"))
        self.wav_path = self.temp_dir / "audio.wav"
        self.wav_path.write_bytes(b"RIFF")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_health_check(self):
        ok = SimpleNamespace(status_code=200)
        bad = SimpleNamespace(status_code=404)
        with mock.patch.object(httpx, "get", return_value=ok) as fake_get:
            self.assertTrue(check_remote_api_health("http://host:1/v1"))
        self.assertEqual(fake_get.call_args[0][0], "http://host:1/health")

        with mock.patch.object(httpx, "get", side_effect=[httpx.ConnectError("down"), ok]):
            self.assertTrue(check_remote_api_health("http://host:1"))
        with mock.patch.object(httpx, "get", side_effect=[bad, httpx.ConnectError("down")]):
            self.assertFalse(check_remote_api_health("http://host:1"))

    def test_httpx_missing(self):
        with mock.patch.object(video_subtitles, "httpx", None):
            with self.assertRaises(RuntimeError):
                check_remote_api_health("http://host:1")
            with self.assertRaises(RuntimeError):
                request_remote_inference("http://host:1", self.wav_path)

    def test_transcription_request(self):
        resp = remote_http_response(payload={"segments": []})
        with mock.patch.object(
            httpx.Client, "stream", autospec=True, return_value=contextlib.nullcontext(resp)
        ) as fake_post:
            self.assertEqual(
                request_remote_inference("http://host:1", self.wav_path, language="fr"),
                {"segments": []},
            )
        url = fake_post.call_args[0][2]
        data = fake_post.call_args[1]["data"]
        self.assertEqual(url, "http://host:1/v1/audio/transcriptions")
        self.assertEqual(data["language"], "fr")
        self.assertEqual(data["timestamp_granularities[]"], ["segment", "word"])
        self.assertIsNone(fake_post.call_args[1]["headers"])

    def test_api_key_is_sent_as_bearer_token(self):
        resp = remote_http_response(payload={})
        with mock.patch.object(
            httpx.Client, "stream", autospec=True, return_value=contextlib.nullcontext(resp)
        ) as fake_post:
            request_remote_inference("http://host:1", self.wav_path, api_key="secret")
        self.assertEqual(fake_post.call_args[1]["headers"], {"Authorization": "Bearer secret"})

        ok = SimpleNamespace(status_code=200)
        with mock.patch.object(httpx, "get", return_value=ok) as fake_get:
            check_remote_api_health("http://host:1", api_key="secret")
        self.assertEqual(fake_get.call_args[1]["headers"], {"Authorization": "Bearer secret"})

    def test_translation_request(self):
        resp = remote_http_response(payload={})
        with mock.patch.object(
            httpx.Client, "stream", autospec=True, return_value=contextlib.nullcontext(resp)
        ) as fake_post:
            request_remote_inference("http://host:1", self.wav_path, task="translate")
        self.assertEqual(fake_post.call_args[0][2], "http://host:1/v1/audio/translations")
        self.assertNotIn("timestamp_granularities[]", fake_post.call_args[1]["data"])

    def test_request_errors(self):
        for error in (
            httpx.ReadTimeout("slow"),
            httpx.ConnectError("down"),
        ):
            with self.subTest(error=type(error).__name__):
                with mock.patch.object(httpx.Client, "stream", autospec=True, side_effect=error):
                    with self.assertRaises(RuntimeError):
                        request_remote_inference("http://host:1", self.wav_path)

        resp = remote_http_response(status_code=500, text="server error")
        with mock.patch.object(httpx.Client, "stream", autospec=True, return_value=contextlib.nullcontext(resp)):
            with self.assertRaisesRegex(RuntimeError, "500"):
                request_remote_inference("http://host:1", self.wav_path)

    def test_clock_is_checked_between_response_chunks(self):
        resp = remote_http_response(payload={})
        watchdog = mock.Mock()
        with mock.patch.object(
            httpx.Client, "stream", autospec=True, return_value=contextlib.nullcontext(resp)
        ), mock.patch.object(
            video_subtitles.threading, "Timer", return_value=watchdog
        ), mock.patch.object(
            video_subtitles.time, "monotonic", side_effect=[0, 0, 0, 3]
        ):
            with self.assertRaises(RuntimeError) as raised:
                request_remote_inference("http://host:1", self.wav_path, timeout=2)
        self.assertIn("Remote Whisper API request timed out after 2s", str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, httpx.ReadTimeout)
        watchdog.cancel.assert_called_once_with()

    def assert_overall_deadline(self, server):
        started = time.monotonic()
        with self.assertRaises(RuntimeError) as raised:
            request_remote_inference(
                server.url, self.wav_path, timeout=2, api_key="slow-secret"
            )
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 3)
        self.assertIn("Remote Whisper API request timed out after 2s", str(raised.exception))
        self.assertNotIn("slow-secret", str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, httpx.TimeoutException)
        self.assertNotIn("slow-secret", str(raised.exception.__cause__))

    def test_slow_drip_response_obeys_overall_deadline(self):
        with SlowDripSTTServer() as server:
            self.assert_overall_deadline(server)

    def test_drip_then_stall_obeys_overall_deadline(self):
        with SlowDripSTTServer("stall") as server:
            self.assert_overall_deadline(server)

    def test_empty_response_body_obeys_overall_deadline(self):
        with SlowDripSTTServer("headers") as server:
            self.assert_overall_deadline(server)

    def test_no_byte_stall_obeys_overall_deadline_without_httpx_internals(self):
        real_client = httpx.Client
        with SlowDripSTTServer("late-headers") as server:
            with mock.patch.object(
                httpx, "Client", lambda: real_client(transport=WrappedTransport())
            ):
                self.assert_overall_deadline(server)

    def test_slow_upload_obeys_overall_deadline(self):
        self.wav_path.write_bytes(b"R" * (2 * 65536))
        upload = SlowUpload(self.wav_path)
        with SlowDripSTTServer("upload") as server:
            with mock.patch("builtins.open", return_value=upload):
                self.assert_overall_deadline(server)


@unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required for audio extraction")
class TestTranscriptionPaths(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_transcribe_"))
        self.vid_path = self.temp_dir / "clip.mp4"
        make_test_video(self.vid_path)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_requires_model_or_api(self):
        with self.assertRaises(ValueError):
            transcribe_video_file(self.vid_path)

    def test_remote_segments_with_and_without_words(self):
        response = {
            "duration": 2.0,
            "language": "fr",
            "segments": [
                {"start": 0.0, "end": 1.0, "text": " Bonjour", "words": [
                    {"word": " Bonjour", "start": 0.0, "end": 0.5, "probability": 0.9},
                ]},
                {"start": 1.0, "end": 2.0, "text": " tout le monde"},
            ],
        }
        with mock.patch.object(video_subtitles, "request_remote_inference", return_value=response):
            result = transcribe_video_file(self.vid_path, api_url="http://host:1")
        self.assertEqual(result.language, "fr")
        self.assertEqual([cue.text for cue in result.cues], ["Bonjour", "tout le monde"])

    def test_translation_sets_english(self):
        with mock.patch.object(
            video_subtitles, "request_remote_inference", return_value={"language": "fr", "segments": []}
        ):
            result = transcribe_video_file(self.vid_path, api_url="http://host:1", task="translate")
        self.assertEqual(result.language, "en")

    def test_inference_errors_are_wrapped(self):
        info = SimpleNamespace(duration=1.0, language="en", language_probability=1.0)

        def failing_segments():
            raise RuntimeError("CUDA failed with error out of memory")
            yield

        load_error = mock.Mock()
        load_error.transcribe.side_effect = RuntimeError("cuDNN failed")
        lazy_error = mock.Mock()
        lazy_error.transcribe.return_value = (failing_segments(), info)
        for fake_model in (load_error, lazy_error):
            with self.subTest(model=fake_model):
                with self.assertRaises(video_subtitles.InferenceError):
                    transcribe_video_file(self.vid_path, model=fake_model, show_progress=False)

    def test_local_with_progress_bar(self):
        segment = SimpleNamespace(
            start=0.0, end=0.5, text=" A very long segment text for the progress bar", words=None
        )
        info = SimpleNamespace(duration=1.0, language="en", language_probability=0.9)
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (iter([segment]), info)
        with mock.patch("sys.stderr"):
            result = transcribe_video_file(self.vid_path, model=fake_model, show_progress=True)
        self.assertEqual(" ".join(result.cues[0].lines), "A very long segment text for the progress bar")


class TestMainFlows(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_main_"))
        self.video = self.temp_dir / "clip.mp4"
        self.video.write_text("dummy", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def fake_result(self, video_path, **kwargs):
        return video_subtitles.TranscriptionResult(
            video_path, "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["Hi"])]
        )

    def test_missing_ffmpeg(self):
        with mock.patch.object(video_subtitles, "check_ffmpeg_installed", return_value=False):
            self.assertEqual(main([str(self.video)]), 1)

    def test_missing_input(self):
        self.assertEqual(main([str(self.temp_dir / "missing.mp4")]), 2)

    def test_no_videos_found(self):
        empty_dir = self.temp_dir / "empty"
        empty_dir.mkdir()
        self.assertEqual(main([str(empty_dir)]), 2)

    def test_remote_server_unreachable(self):
        with mock.patch.object(video_subtitles, "check_remote_api_health", return_value=False):
            self.assertEqual(main([str(self.video), "--api-url", "http://host:1"]), 1)

    def test_api_key_from_environment(self):
        with mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_API_KEY": "env-secret"}), \
                mock.patch.object(video_subtitles, "check_remote_api_health", return_value=True) as fake_health, \
                mock.patch.object(
                    video_subtitles, "transcribe_video_file", side_effect=self.fake_result
                ) as fake_transcribe:
            self.assertEqual(main([str(self.video), "--api-url", "http://host:1"]), 0)
        self.assertEqual(fake_health.call_args[1]["api_key"], "env-secret")
        self.assertEqual(fake_transcribe.call_args[1]["api_key"], "env-secret")

    def test_remote_success_uses_large_model(self):
        with mock.patch.object(video_subtitles, "check_remote_api_health", return_value=True), \
                mock.patch.object(
                    video_subtitles, "transcribe_video_file", side_effect=self.fake_result
                ) as fake_transcribe:
            self.assertEqual(main([str(self.video), "--api-url", "http://host:1", "-v"]), 0)
        self.assertEqual(fake_transcribe.call_args[1]["remote_model"], "large-v3")
        self.assertTrue((self.temp_dir / "clip.srt").exists())

    def test_model_load_failure(self):
        with mock.patch.object(video_subtitles, "load_whisper_model", side_effect=RuntimeError("boom")):
            self.assertEqual(main([str(self.video)]), 1)

    def test_file_error_returns_failure(self):
        with mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")), \
                mock.patch.object(video_subtitles, "transcribe_video_file", side_effect=RuntimeError("bad file")):
            self.assertEqual(main([str(self.video)]), 1)

    def test_embed_uses_output_dir(self):
        out_dir = self.temp_dir / "out"
        with mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")), \
                mock.patch.object(video_subtitles, "transcribe_video_file", side_effect=self.fake_result), \
                mock.patch.object(video_subtitles, "embed_subtitles_into_container") as fake_embed:
            self.assertEqual(
                main([str(self.video), "-o", str(out_dir), "--output-format", "vtt", "--embed"]), 0
            )
        kwargs = fake_embed.call_args[1]
        self.assertEqual(kwargs["subtitle_path"], out_dir / "clip.vtt")
        self.assertEqual(kwargs["output_path"], out_dir / "clip_subtitled.mp4")


class TestRerunsAndFailures(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_rerun_"))
        self.video = self.temp_dir / "clip.mp4"
        self.video.write_text("dummy", encoding="utf-8")
        self.srt = self.temp_dir / "clip.srt"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def fake_result(self, video_path, **kwargs):
        return video_subtitles.TranscriptionResult(
            video_path, "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["New text"])]
        )

    def run_main(self, argv, transcribe=None, embed=None):
        self.stdout = io.StringIO()
        with mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")), \
                mock.patch.object(
                    video_subtitles, "transcribe_video_file", side_effect=transcribe or self.fake_result
                ) as fake_transcribe, \
                mock.patch.object(video_subtitles, "embed_subtitles_into_container", side_effect=embed) as fake_embed, \
                contextlib.redirect_stdout(self.stdout):
            code = main(argv)
        return code, fake_transcribe, fake_embed

    def test_embed_failure_fails_the_file(self):
        code, _, _ = self.run_main(
            [str(self.video), "--embed"], embed=RuntimeError("Failed to embed subtitles")
        )
        self.assertEqual(code, 1)
        self.assertTrue(self.srt.exists(), "Subtitles must be kept when embedding fails")

    def test_existing_outputs_are_refused(self):
        # review follow-up: the old silent skip is now an explicit refusal with exit code 3
        self.srt.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.video)])
        self.assertEqual(code, 3)
        fake_transcribe.assert_not_called()
        self.assertEqual(self.srt.read_text(encoding="utf-8"), "hand edited")
        self.assertEqual(
            self.stdout.getvalue(),
            f'subtitles for "the spoken language" already exist: {self.srt} '
            "— use --overwrite to recreate subtitles in the spoken language\n",
        )

    def test_overwrite_reprocesses(self):
        self.srt.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.video), "--overwrite"])
        self.assertEqual(code, 0)
        fake_transcribe.assert_called_once()
        self.assertIn("New text", self.srt.read_text(encoding="utf-8"))

    def test_partial_both_pair_is_refused(self):
        # review follow-up: a partial srt+vtt pair counts as existing; the missing half is not written
        self.srt.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.video), "--output-format", "both"])
        self.assertEqual(code, 3)
        fake_transcribe.assert_not_called()
        self.assertFalse((self.temp_dir / "clip.vtt").exists())
        self.assertEqual(self.srt.read_text(encoding="utf-8"), "hand edited")
        self.assertEqual(
            self.stdout.getvalue(),
            f'subtitles for "the spoken language" already exist: {self.srt} '
            "— use --overwrite to recreate subtitles in the spoken language\n",
        )

    def test_existing_embed_is_not_redone(self):
        (self.temp_dir / "clip_subtitled.mp4").write_text("existing", encoding="utf-8")
        code, fake_transcribe, fake_embed = self.run_main([str(self.video), "--embed"])
        self.assertEqual(code, 0)
        fake_transcribe.assert_called_once()
        fake_embed.assert_not_called()
        self.assertTrue(self.srt.exists())

    def test_missing_embed_reuses_existing_subtitles(self):
        self.srt.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, fake_embed = self.run_main([str(self.video), "--embed", "--language", "fr"])
        self.assertEqual(code, 0)
        fake_transcribe.assert_not_called()
        self.assertEqual(fake_embed.call_args[1]["subtitle_path"], self.srt)
        self.assertEqual(fake_embed.call_args[1]["language"], "fr")
        self.assertEqual(self.srt.read_text(encoding="utf-8"), "hand edited")

    def test_same_named_videos_are_a_usage_error(self):
        (self.temp_dir / "clip.mkv").write_text("dummy", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.temp_dir)])
        self.assertEqual(code, 2)
        fake_transcribe.assert_not_called()


class TestExistingSubtitlesGuard(unittest.TestCase):
    """review follow-up: refuse videos whose final subtitle files exist, keep the batch going, exit 3."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_guard_"))
        self.videos = [self.temp_dir / name for name in ("a.mp4", "b.mp4", "c.mp4")]
        for video in self.videos:
            video.write_text("dummy", encoding="utf-8")
        self.srt_a = self.temp_dir / "a.srt"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def fake_result(self, video_path, **kwargs):
        return video_subtitles.TranscriptionResult(
            video_path, "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["New text"])]
        )

    def run_main(self, argv, transcribe=None, embed=None):
        self.stdout = io.StringIO()
        with mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")), \
                mock.patch.object(
                    video_subtitles, "transcribe_video_file", side_effect=transcribe or self.fake_result
                ) as fake_transcribe, \
                mock.patch.object(video_subtitles, "embed_subtitles_into_container", side_effect=embed) as fake_embed, \
                contextlib.redirect_stdout(self.stdout):
            code = main(argv)
        return code, fake_transcribe, fake_embed

    def message(self, lang, path):
        return f'subtitles for "{lang}" already exist: {path} — use --overwrite to recreate subtitles in {lang}'

    def test_sub_lang_tag_names_the_language(self):
        srt = self.temp_dir / "a.fr.srt"
        srt.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main(
            [str(self.videos[0]), "--sub-lang-tag", "fr", "--language", "es"]
        )
        self.assertEqual(code, 3)
        fake_transcribe.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), self.message("fr", srt) + "\n")

    def test_language_names_the_language_without_a_tag(self):
        self.srt_a.write_text("hand edited", encoding="utf-8")
        code, _, _ = self.run_main([str(self.videos[0]), "--language", "es"])
        self.assertEqual(code, 3)
        self.assertEqual(self.stdout.getvalue(), self.message("es", self.srt_a) + "\n")

    def test_both_existing_files_get_one_line_each(self):
        vtt_a = self.temp_dir / "a.vtt"
        self.srt_a.write_text("srt", encoding="utf-8")
        vtt_a.write_text("vtt", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.videos[0]), "--output-format", "both"])
        self.assertEqual(code, 3)
        fake_transcribe.assert_not_called()
        self.assertEqual(
            self.stdout.getvalue(),
            self.message("the spoken language", self.srt_a) + "\n"
            + self.message("the spoken language", vtt_a) + "\n",
        )

    def test_output_dir_is_where_the_guard_looks(self):
        out_dir = self.temp_dir / "out"
        out_dir.mkdir()
        srt = out_dir / "a.srt"
        srt.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.videos[0]), "-o", str(out_dir)])
        self.assertEqual(code, 3)
        fake_transcribe.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), self.message("the spoken language", srt) + "\n")
        self.assertFalse((self.temp_dir / "a.srt").exists())

    def test_embed_reuses_existing_sidecar_instead_of_refusing(self):
        self.srt_a.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, fake_embed = self.run_main(
            [str(self.videos[0]), "--embed", "--language", "fr"]
        )
        self.assertEqual(code, 0)
        fake_transcribe.assert_not_called()
        self.assertEqual(fake_embed.call_args[1]["subtitle_path"], self.srt_a)
        self.assertEqual(self.stdout.getvalue(), "")

    def test_embed_partial_pair_writes_only_the_missing_half(self):
        # With --embed the sidecars are not guarded: the missing vtt is written, the srt is kept
        self.srt_a.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, fake_embed = self.run_main(
            [str(self.videos[0]), "--embed", "--output-format", "both"]
        )
        self.assertEqual(code, 0)
        fake_transcribe.assert_called_once()
        fake_embed.assert_called_once()
        self.assertTrue((self.temp_dir / "a.vtt").exists())
        self.assertEqual(self.srt_a.read_text(encoding="utf-8"), "hand edited")
        self.assertEqual(self.stdout.getvalue(), "")

    def test_existing_subtitled_video_keeps_the_quiet_skip(self):
        self.srt_a.write_text("hand edited", encoding="utf-8")
        (self.temp_dir / "a_subtitled.mp4").write_text("existing", encoding="utf-8")
        code, fake_transcribe, fake_embed = self.run_main([str(self.videos[0]), "--embed"])
        self.assertEqual(code, 0)
        fake_transcribe.assert_not_called()
        fake_embed.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), "")

    def test_batch_processes_the_rest_and_summarizes_the_refused(self):
        self.srt_a.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.temp_dir)])
        self.assertEqual(code, 3)
        self.assertEqual(fake_transcribe.call_count, 2)
        self.assertTrue((self.temp_dir / "b.srt").exists())
        self.assertTrue((self.temp_dir / "c.srt").exists())
        self.assertEqual(self.srt_a.read_text(encoding="utf-8"), "hand edited")
        self.assertEqual(
            self.stdout.getvalue(),
            self.message("the spoken language", self.srt_a) + "\n"
            + "Refused 1 video(s) with existing subtitles (use --overwrite to recreate):\n"
            + f"  {self.videos[0]}: {self.srt_a}\n",
        )

    def test_batch_with_nothing_existing_prints_nothing_new(self):
        code, fake_transcribe, _ = self.run_main([str(self.temp_dir)])
        self.assertEqual(code, 0)
        self.assertEqual(fake_transcribe.call_count, 3)
        self.assertEqual(self.stdout.getvalue(), "")

    def test_runtime_failure_keeps_exit_code_1(self):
        self.srt_a.write_text("hand edited", encoding="utf-8")

        def failing(video_path, **kwargs):
            if video_path.name == "b.mp4":
                raise RuntimeError("boom")
            return self.fake_result(video_path)

        code, _, _ = self.run_main([str(self.temp_dir)], transcribe=failing)
        self.assertEqual(code, 1)
        self.assertIn(f"  {self.videos[0]}: {self.srt_a}", self.stdout.getvalue())


def ffprobe_json(*tags):
    """What `ffprobe -select_streams s -of json` prints for subtitle streams with these tags."""
    return json.dumps({"streams": [{"index": i + 2, "tags": t} for i, t in enumerate(tags)]})


class TestEmbeddedTrackGuard(unittest.TestCase):
    """review follow-up: refuse videos that already carry a subtitle track in the known language."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_track_guard_"))
        self.video = self.temp_dir / "a.mkv"
        self.video.write_text("dummy", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def fake_result(self, video_path, **kwargs):
        return video_subtitles.TranscriptionResult(
            video_path, "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["New text"])]
        )

    def message(self, lang, number, video):
        """The refusal line for track number of ffprobe_json's streams, whose indexes start at 2."""
        return (
            f'subtitles for "{lang}" already exist: embedded track #{number} '
            f"(counting subtitle streams from 1; ffprobe stream index {number + 1}) in {video} "
            f"— use --overwrite to recreate subtitles in {lang}"
        )

    def run_main(self, argv, probe=None, embed=True):
        """Runs main with transcription faked; probe is ffprobe's stdout, or an exception to raise."""
        self.stdout = io.StringIO()
        self.probe_calls = []

        def fake_run(cmd, **kwargs):
            self.probe_calls.append((cmd, kwargs))
            if isinstance(probe, BaseException):
                raise probe
            if isinstance(probe, subprocess.CompletedProcess):
                return probe
            return subprocess.CompletedProcess(cmd, 0, probe or ffprobe_json(), "")

        patches = [
            mock.patch.object(video_subtitles, "check_ffmpeg_installed", return_value=True),
            mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")),
            mock.patch.object(video_subtitles, "check_llm_api", return_value=True),
            mock.patch.object(video_subtitles, "transcribe_video_file", side_effect=self.fake_result),
            mock.patch.object(video_subtitles, "translate_cues", side_effect=lambda cues, **kw: cues),
        ]
        if embed:
            patches.append(mock.patch.object(video_subtitles, "embed_subtitles_into_container"))
        if probe is not None:
            patches.append(mock.patch.object(video_subtitles.subprocess, "run", side_effect=fake_run))
        with contextlib.ExitStack() as stack:
            fakes = [stack.enter_context(p) for p in patches]
            stack.enter_context(contextlib.redirect_stdout(self.stdout))
            code = main(argv)
        self.fake_transcribe = fakes[3]
        return code

    def test_track_in_the_language_refuses_the_video(self):
        probe = ffprobe_json({"language": "fre"}, {"language": "eng"})
        code = self.run_main([str(self.video), "--language", "en"], probe=probe)
        self.assertEqual(code, 3)
        self.fake_transcribe.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), self.message("en", 2, self.video) + "\n")
        self.assertFalse((self.temp_dir / "a.srt").exists())

    def test_message_names_the_track_number_and_the_stream_index(self):
        # Epic 17 T2: the second subtitle stream, at ffprobe index 4, is track #2 with index 4
        probe = json.dumps({"streams": [
            {"index": 2, "tags": {"language": "fre"}}, {"index": 4, "tags": {"language": "eng"}}]})
        code = self.run_main([str(self.video), "--language", "en"], probe=probe)
        self.assertEqual(code, 3)
        self.assertEqual(
            self.stdout.getvalue(),
            f'subtitles for "en" already exist: embedded track #2 (counting subtitle streams from 1; '
            f"ffprobe stream index 4) in {self.video} — use --overwrite to recreate subtitles in en\n",
        )
        with mock.patch.object(video_subtitles, "probe_subtitle_streams",
                               return_value=json.loads(probe)["streams"]):
            self.assertEqual(video_subtitles.embedded_tracks_in_language(self.video, "en"), [(2, 4)])

    def test_chi_track_matches_yue(self):
        code = self.run_main([str(self.video), "--language", "yue"], probe=ffprobe_json({"language": "chi"}))
        self.assertEqual(code, 3)
        self.fake_transcribe.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), self.message("yue", 1, self.video) + "\n")

    def test_jv_track_matches_jw(self):
        code = self.run_main([str(self.video), "--language", "jw"], probe=ffprobe_json({"language": "jv"}))
        self.assertEqual(code, 3)
        self.fake_transcribe.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), self.message("jw", 1, self.video) + "\n")

    def test_track_language_tag_is_normalised(self):
        cases = [
            ({"language": "chi"}, "chi"),
            ({"LANGUAGE": " CHI-HK "}, "chi"),
            ({"language": "pt_BR"}, "pt"),
            ({"title": "English"}, ""),
        ]
        for tags, tag in cases:
            with self.subTest(tags=tags):
                self.assertEqual(video_subtitles._track_language_tag(tags), tag)
        self.assertTrue(video_subtitles.subtitle_track_matches_language({"LANGUAGE": " CHI-HK "}, "yue"))
        self.assertFalse(video_subtitles.subtitle_track_matches_language({"language": "zho"}, "yue"))

    def test_probe_is_an_argument_list_on_the_resolved_path(self):
        self.run_main([str(self.video), "--language", "en"], probe=ffprobe_json())
        (cmd, kwargs), = self.probe_calls
        self.assertIsInstance(cmd, list)
        self.assertEqual(cmd[0], "ffprobe")
        self.assertIn(["-select_streams", "s"], [cmd[i:i + 2] for i in range(len(cmd))])
        self.assertIn(["-of", "json"], [cmd[i:i + 2] for i in range(len(cmd))])
        self.assertEqual(cmd[-1], str(self.video.resolve()))
        self.assertTrue(Path(cmd[-1]).is_absolute())
        self.assertNotIn("shell", kwargs)
        self.assertEqual(kwargs["timeout"], 30)
        self.assertEqual(video_subtitles.FFPROBE_TIMEOUT, 30)

    def test_language_codes_and_titles_match(self):
        cases = [
            (["--language", "de"], {"language": "ger"}, "de"),  # ISO 639-2/B
            (["--language", "de"], {"language": "deu"}, "de"),  # ISO 639-2/T and 639-3
            (["--language", "german"], {"language": "de"}, "de"),  # ISO 639-1, name on the command line
            (["--language", "zh"], {"language": "chi"}, "zh"),
            (["--language", "zh"], {"language": "zho"}, "zh"),
            (["--language", "pt"], {"language": "pt-BR"}, "pt"),
            (["--language", "en"], {"title": "English"}, "en"),
            (["--language", "en"], {"language": "und", "title": "English (SDH)"}, "en"),
            (["--language", "en"], {"LANGUAGE": "ENG"}, "en"),
        ]
        for extra, tags, lang in cases:
            with self.subTest(tags=tags):
                code = self.run_main([str(self.video), *extra], probe=ffprobe_json(tags))
                self.assertEqual(code, 3)
                self.assertEqual(self.stdout.getvalue(), self.message(lang, 1, self.video) + "\n")

    def test_track_in_another_language_does_not_block(self):
        code = self.run_main([str(self.video), "--language", "en"], probe=ffprobe_json({"language": "fre"}))
        self.assertEqual(code, 0)
        self.fake_transcribe.assert_called_once()
        self.assertEqual(self.stdout.getvalue(), "")

    def test_task_translate_means_english(self):
        code = self.run_main([str(self.video), "--task", "translate"], probe=ffprobe_json({"language": "eng"}))
        self.assertEqual(code, 3)
        self.assertEqual(self.stdout.getvalue(), self.message("en", 1, self.video) + "\n")

    def test_translate_to_is_the_known_language(self):
        argv = [str(self.video), "--language", "en", "--translate-to", "fr",
                "--llm-url", "http://llm:1", "--llm-model", "m"]
        code = self.run_main(argv, probe=ffprobe_json({"language": "eng"}, {"language": "fre"}))
        self.assertEqual(code, 3)
        self.fake_transcribe.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), self.message("fr", 2, self.video) + "\n")

    def test_untagged_track_only_warns(self):
        with self.assertLogs("video_subtitles", level="WARNING") as logs:
            code = self.run_main([str(self.video), "--language", "en"], probe=ffprobe_json({}, {"language": "und"}))
        self.assertEqual(code, 0)
        self.fake_transcribe.assert_called_once()
        self.assertEqual(self.stdout.getvalue(), "")
        warnings = "\n".join(logs.output)
        self.assertIn("untagged subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2); cannot tell its language", warnings)
        self.assertIn("untagged subtitle track #2 (counting subtitle streams from 1; ffprobe stream index 3); cannot tell its language", warnings)

    def test_no_known_language_only_warns(self):
        with self.assertLogs("video_subtitles", level="WARNING") as logs:
            code = self.run_main([str(self.video)], probe=ffprobe_json({"language": "eng"}))
        self.assertEqual(code, 0)
        self.fake_transcribe.assert_called_once()
        self.assertEqual(self.stdout.getvalue(), "")
        self.assertIn("cannot tell", "\n".join(logs.output))

    def test_no_tracks_no_warning(self):
        with mock.patch.object(video_subtitles.logger, "warning") as fake_warning:
            code = self.run_main([str(self.video)], probe=ffprobe_json())
        self.assertEqual(code, 0)
        fake_warning.assert_not_called()

    def test_overwrite_does_not_probe(self):
        code = self.run_main([str(self.video), "--language", "en", "--overwrite"],
                             probe=ffprobe_json({"language": "eng"}))
        self.assertEqual(code, 0)
        self.assertEqual(self.probe_calls, [])
        self.fake_transcribe.assert_called_once()

    def test_embed_still_checks_the_tracks(self):
        code = self.run_main([str(self.video), "--language", "en", "--embed"],
                             probe=ffprobe_json({"language": "eng"}))
        self.assertEqual(code, 3)
        self.assertEqual(self.stdout.getvalue(), self.message("en", 1, self.video) + "\n")

    def test_batch_summary_names_the_track(self):
        (self.temp_dir / "b.mkv").write_text("dummy", encoding="utf-8")

        def probe_a_only(cmd, **kwargs):
            out = ffprobe_json({"language": "eng"}) if cmd[-1].endswith("a.mkv") else ffprobe_json()
            return subprocess.CompletedProcess(cmd, 0, out, "")

        with mock.patch.object(video_subtitles.subprocess, "run", side_effect=probe_a_only):
            code = self.run_main([str(self.temp_dir), "--language", "en"])
        self.assertEqual(code, 3)
        self.assertEqual(self.fake_transcribe.call_count, 1)
        self.assertEqual(
            self.stdout.getvalue(),
            self.message("en", 1, self.video) + "\n"
            + "Refused 1 video(s) with existing subtitles (use --overwrite to recreate):\n"
            + f"  {self.video}: embedded track #1 (counting subtitle streams from 1; ffprobe stream index 2)\n",
        )

    def test_probe_failures_warn_and_fall_back_to_the_sidecar_check(self):
        failures = {
            "missing": FileNotFoundError(2, "No such file or directory", "ffprobe"),
            "timeout": subprocess.TimeoutExpired(["ffprobe"], 30),
            "exit code": subprocess.CompletedProcess(["ffprobe"], 1, "", "Invalid data found"),
            "not json": subprocess.CompletedProcess(["ffprobe"], 0, "garbage", ""),
            "not an object": subprocess.CompletedProcess(["ffprobe"], 0, "[]", ""),
        }
        for name, probe in failures.items():
            with self.subTest(failure=name):
                srt = self.temp_dir / "a.srt"
                srt.unlink(missing_ok=True)
                # No sidecar: the video is processed, with a warning
                with self.assertLogs("video_subtitles", level="WARNING") as logs:
                    code = self.run_main([str(self.video), "--language", "en"], probe=probe)
                self.assertEqual(code, 0)
                self.fake_transcribe.assert_called_once()
                self.assertIn("subtitle files only", "\n".join(logs.output))
                # An existing sidecar is still refused
                code = self.run_main([str(self.video), "--language", "en"], probe=probe)
                self.assertEqual(code, 3)
                self.fake_transcribe.assert_not_called()
                self.assertIn(f'already exist: {srt} ', self.stdout.getvalue())

    def test_no_shell_true_anywhere(self):
        import ast
        root = Path(video_subtitles.__file__).resolve().parent
        sources = [root / "video_subtitles.py", *sorted((root / "video_subtitles_service").rglob("*.py"))]
        offenders = []
        for source in sources:
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "shell" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                            offenders.append(f"{source.name}:{node.lineno}")
        self.assertEqual(offenders, [])

    def make_video_with_tracks(self, path, *languages):
        """A real 1 s video at path with one subtitle track per language: srt in MKV, mov_text in MP4."""
        srt = self.temp_dir / "track.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nOld text\n", encoding="utf-8")
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=1",
               "-f", "lavfi", "-i", "sine=frequency=440:duration=1"]
        for _ in languages:
            cmd += ["-i", str(srt)]
        cmd += ["-map", "0:v", "-map", "1:a"]
        for i, _ in enumerate(languages):
            cmd += ["-map", f"{i + 2}:0"]
        cmd += ["-c:v", "libx264", "-c:a", "aac", "-c:s", video_subtitles.EMBED_SUBTITLE_CODECS[path.suffix]]
        for i, lang in enumerate(languages):
            cmd += [f"-metadata:s:s:{i}", f"language={lang}"]
        subprocess.run(cmd + [str(path)], check=True)

    @unittest.skipUnless(
        check_ffmpeg_installed() and shutil.which("ffprobe"), "FFmpeg and ffprobe are required"
    )
    def test_real_mkv_with_an_eng_track_is_refused(self):
        self.make_video_with_tracks(self.video, "fre", "eng")
        code = self.run_main([str(self.video), "--language", "en"])
        self.assertEqual(code, 3)
        self.fake_transcribe.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), self.message("en", 2, self.video) + "\n")

    @unittest.skipUnless(
        check_ffmpeg_installed() and shutil.which("ffprobe"), "FFmpeg and ffprobe are required"
    )
    def test_real_embed_overwrite_keeps_only_the_new_track(self):
        self.make_video_with_tracks(self.video, "eng", "fre")
        code = self.run_main([str(self.video), "--language", "en", "--embed", "--overwrite"], embed=False)
        self.assertEqual(code, 0)
        out = self.temp_dir / "a_subtitled.mkv"
        streams = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries", "stream=index:stream_tags",
             "-of", "json", str(out)],
            capture_output=True, text=True, check=True,
        ).stdout)["streams"]
        self.assertEqual([s["tags"].get("language") for s in streams], ["eng"])

    @unittest.skipUnless(
        check_ffmpeg_installed() and shutil.which("ffprobe"), "FFmpeg and ffprobe are required"
    )
    def test_real_mp4_with_a_mov_text_eng_track_is_refused(self):
        self.video = self.temp_dir / "a.mp4"
        self.make_video_with_tracks(self.video, "eng")
        code = self.run_main([str(self.video), "--language", "en"])
        self.assertEqual(code, 3)
        self.fake_transcribe.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), self.message("en", 1, self.video) + "\n")

    @unittest.skipUnless(
        check_ffmpeg_installed() and shutil.which("ffprobe"), "FFmpeg and ffprobe are required"
    )
    def test_real_mp4_embed_overwrite_keeps_only_the_new_track(self):
        self.video = self.temp_dir / "a.mp4"
        self.make_video_with_tracks(self.video, "eng")
        code = self.run_main([str(self.video), "--language", "en", "--embed", "--overwrite"], embed=False)
        self.assertEqual(code, 0)
        out = self.temp_dir / "a_subtitled.mp4"
        streams = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries", "stream=codec_name:stream_tags",
             "-of", "json", str(out)],
            capture_output=True, text=True, check=True,
        ).stdout)["streams"]
        self.assertEqual([(s["codec_name"], s["tags"].get("language")) for s in streams], [("mov_text", "eng")])


def audio_ffprobe_json(*streams):
    """What `ffprobe -select_streams a -of json` prints; each stream is (tags, default flag)."""
    return json.dumps({"streams": [
        {"index": i + 1, "disposition": {"default": default}, "tags": tags}
        for i, (tags, default) in enumerate(streams)
    ]})


class TestSpokenLanguage(unittest.TestCase):
    """epic 09 T1: --language, else the default audio track's tag, else a 30 s probe, else unknown."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_spoken_lang_"))
        self.video = self.temp_dir / "ep.mkv"
        self.video.write_text("dummy", encoding="utf-8")
        self.model = mock.MagicMock()
        self.model.detect_language.return_value = ("ko", 0.9, [])
        self.loader = mock.MagicMock(return_value=self.model)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def lookup(self, probe=None, language=None, loader="default", extract_error=None):
        """Runs spoken_language with ffprobe faked (stdout, CompletedProcess or exception) and audio extraction faked."""
        self.probe_calls = []
        self.wav = self.temp_dir / "probe.wav"

        def fake_run(cmd, **kwargs):
            self.probe_calls.append((cmd, kwargs))
            if isinstance(probe, BaseException):
                raise probe
            if isinstance(probe, subprocess.CompletedProcess):
                return probe
            return subprocess.CompletedProcess(cmd, 0, probe or audio_ffprobe_json(), "")

        @contextlib.contextmanager
        def fake_extract(video_path, **kwargs):
            self.extract_kwargs = kwargs
            if extract_error is not None:
                raise extract_error
            yield self.wav

        self.extract = mock.MagicMock(side_effect=fake_extract)
        with mock.patch.object(video_subtitles.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(video_subtitles, "extract_audio_track", self.extract), \
                mock.patch.object(video_subtitles, "_read_wav_16k", return_value=np.zeros(960000, dtype=np.float32)), \
                self.assertLogs("video_subtitles", level="INFO") as logs:
            result = video_subtitles.spoken_language(
                self.video, language=language, model_loader=self.loader if loader == "default" else loader
            )
        self.logs = "\n".join(logs.output)
        return result

    def test_language_option_wins_over_a_tagged_audio_track(self):
        result = self.lookup(audio_ffprobe_json(({"language": "eng"}, 1)), language="ko")
        self.assertEqual(result, ("ko", "--language"))
        self.assertEqual(self.probe_calls, [])
        self.loader.assert_not_called()
        self.assertIn("spoken language: ko (from --language)", self.logs)

    def test_language_option_is_normalised(self):
        self.assertEqual(self.lookup(language="Korean"), ("ko", "--language"))

    def test_eng_default_audio_track_maps_to_en(self):
        result = self.lookup(audio_ffprobe_json(({"language": "eng"}, 1)))
        self.assertEqual(result, ("en", "audio track"))
        self.loader.assert_not_called()
        self.extract.assert_not_called()
        self.assertIn("spoken language: en (from audio track)", self.logs)

    def test_audio_probe_is_an_argument_list_on_the_resolved_path(self):
        self.lookup(audio_ffprobe_json(({"language": "eng"}, 1)))
        (cmd, kwargs), = self.probe_calls
        self.assertIsInstance(cmd, list)
        self.assertEqual(cmd[0], "ffprobe")
        self.assertIn(["-select_streams", "a"], [cmd[i:i + 2] for i in range(len(cmd))])
        self.assertIn(["-of", "json"], [cmd[i:i + 2] for i in range(len(cmd))])
        self.assertEqual(cmd[-1], str(self.video.resolve()))
        self.assertTrue(Path(cmd[-1]).is_absolute())
        self.assertNotIn("shell", kwargs)
        self.assertEqual(kwargs["timeout"], video_subtitles.FFPROBE_TIMEOUT)

    def test_two_audio_tracks_pick_the_default_one(self):
        probe = audio_ffprobe_json(({"language": "kor"}, 0), ({"language": "swe"}, 1))
        self.assertEqual(self.lookup(probe), ("sv", "audio track"))

    def test_no_default_flag_uses_the_first_audio_track(self):
        probe = audio_ffprobe_json(({"language": "kor"}, 0), ({"language": "swe"}, 0))
        self.assertEqual(self.lookup(probe), ("ko", "audio track"))

    def test_untagged_default_track_does_not_borrow_another_tracks_tag(self):
        probe = audio_ffprobe_json(({"language": "swe"}, 0), ({}, 1))
        self.assertEqual(self.lookup(probe), ("ko", "detected"))

    def test_und_and_missing_tags_fall_through_to_the_probe(self):
        cases = [
            {"language": "und"}, {"language": "zxx"}, {"language": "mis"}, {"language": ""},
            {"language": "xyz"}, {}, {"title": "English"},
        ]
        for tags in cases:
            with self.subTest(tags=tags):
                self.loader.reset_mock()
                result = self.lookup(audio_ffprobe_json((tags, 1)))
                self.assertEqual(result, ("ko", "detected"))
                self.loader.assert_called_once_with()
                self.assertIn("spoken language: ko (from detected)", self.logs)

    def test_no_audio_streams_fall_through_to_the_probe(self):
        self.assertEqual(self.lookup(json.dumps({"streams": []})), ("ko", "detected"))

    def test_probe_is_the_30_second_detect_language_call(self):
        self.lookup(audio_ffprobe_json(({"language": "und"}, 1)))
        self.extract.assert_called_once()
        self.assertEqual(self.extract.call_args[0][0], self.video)
        self.assertEqual(self.extract_kwargs["duration"], 30)
        kwargs = self.model.detect_language.call_args[1]
        self.assertEqual(len(kwargs["audio"]), 30 * 16000)
        self.assertEqual(kwargs["language_detection_segments"], 1)

    def test_no_local_model_skips_the_probe_and_reports_unknown(self):
        result = self.lookup(audio_ffprobe_json(({"language": "und"}, 1)), loader=None)
        self.assertEqual(result, (None, "unknown"))
        self.extract.assert_not_called()
        self.assertIn("spoken language: unknown", self.logs)

    def test_ffprobe_failure_or_timeout_warns_and_moves_to_the_probe(self):
        cases = [
            subprocess.CompletedProcess([], 1, "", "Invalid data found when processing input"),
            subprocess.TimeoutExpired("ffprobe", 30),
            FileNotFoundError("ffprobe"),
            subprocess.CompletedProcess([], 0, "not json", ""),
        ]
        for probe in cases:
            with self.subTest(probe=probe):
                self.assertEqual(self.lookup(probe), ("ko", "detected"))
                self.assertIn("WARNING", self.logs)
                self.assertIn("Could not read the audio tracks of 'ep.mkv'", self.logs)

    def test_ffprobe_timeout_and_no_local_model_reports_unknown(self):
        result = self.lookup(subprocess.TimeoutExpired("ffprobe", 30), loader=None)
        self.assertEqual(result, (None, "unknown"))
        self.assertIn("timed out", self.logs)

    def test_language_probe_failure_warns_and_reports_unknown(self):
        failures = {
            "loader": (self.loader, RuntimeError("no model")),
            "detect": (self.model.detect_language, RuntimeError("bad audio")),
            "extract": ("extract", RuntimeError("no audio stream")),
        }
        for name, (target, error) in failures.items():
            with self.subTest(failure=name):
                self.loader.side_effect = None
                self.loader.return_value = self.model
                self.model.detect_language.side_effect = None
                if target == "extract":
                    result = self.lookup(extract_error=error)
                else:
                    target.side_effect = error
                    result = self.lookup()
                self.assertEqual(result, (None, "unknown"))
                self.assertIn("WARNING", self.logs)
                self.assertIn(f"Language probe failed for 'ep.mkv': {error}", self.logs)
                self.assertIn("spoken language: unknown", self.logs)

    def test_extract_audio_track_duration_limits_the_ffmpeg_output(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            Path(cmd[-1]).write_bytes(b"RIFF")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(video_subtitles, "check_ffmpeg_installed", return_value=True), \
                mock.patch.object(video_subtitles.subprocess, "run", side_effect=fake_run):
            with video_subtitles.extract_audio_track(self.video, duration=30):
                pass
            with video_subtitles.extract_audio_track(self.video):
                pass
        limited, full = calls
        self.assertIn(["-t", "30"], [limited[i:i + 2] for i in range(len(limited))])
        self.assertLess(limited.index("-t"), len(limited) - 1)
        self.assertNotIn("-t", full)

    def make_video_with_audio(self, *tracks):
        """A real 1 s MKV with one audio track per (language, default) pair."""
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=1"]
        for _ in tracks:
            cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=1"]
        cmd += ["-map", "0:v"]
        for i, _ in enumerate(tracks):
            cmd += ["-map", f"{i + 1}:a"]
        cmd += ["-c:v", "libx264", "-c:a", "aac"]
        for i, (lang, default) in enumerate(tracks):
            cmd += [f"-metadata:s:a:{i}", f"language={lang}", f"-disposition:a:{i}", "default" if default else "0"]
        subprocess.run(cmd + [str(self.video)], check=True)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and ffprobe are required")
    def test_real_mkv_with_an_eng_default_audio_track(self):
        self.make_video_with_audio(("eng", True))
        with self.assertLogs("video_subtitles", level="INFO") as logs:
            result = video_subtitles.spoken_language(self.video, model_loader=self.loader)
        self.assertEqual(result, ("en", "audio track"))
        self.assertIn("spoken language: en (from audio track)", "\n".join(logs.output))
        self.loader.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and ffprobe are required")
    def test_real_mkv_with_two_audio_tracks_picks_the_default(self):
        self.make_video_with_audio(("kor", False), ("swe", True))
        with self.assertLogs("video_subtitles", level="INFO"):
            result = video_subtitles.spoken_language(self.video, model_loader=self.loader)
        self.assertEqual(result, ("sv", "audio track"))


class TestDetectSpokenLanguage(unittest.TestCase):
    """epic 09 T1: the 30 s probe has one home, shared with EngineRuntime.select."""

    def test_reads_30_seconds_and_returns_the_normalised_code(self):
        model = mock.MagicMock()
        model.detect_language.return_value = ("sv", 0.8, [])
        with mock.patch.object(video_subtitles, "_read_wav_16k", return_value=np.zeros(960000, dtype=np.float32)):
            code = video_subtitles.detect_spoken_language(model, Path("x.wav"))
        self.assertEqual(code, "sv")
        kwargs = model.detect_language.call_args[1]
        self.assertEqual(len(kwargs["audio"]), 30 * 16000)
        self.assertEqual(kwargs["language_detection_segments"], 1)

    def test_select_uses_the_shared_probe(self):
        config = video_subtitles.parse_engines_config(
            {"engines": {"w": {"type": "local", "model": "small"}}, "default": ["w"]}, "test"
        )
        runtime = video_subtitles.EngineRuntime(config)
        model = mock.MagicMock()
        with mock.patch.object(video_subtitles, "load_whisper_model", return_value=(model, "cpu", "int8")), \
                mock.patch.object(video_subtitles, "detect_spoken_language", return_value="ko") as probe:
            _, language = runtime.select(Path("x.wav"), None)
        probe.assert_called_once_with(model, Path("x.wav"))
        self.assertEqual(language, "ko")


class TestCudaFallbackDuringTranscription(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_cuda_"))
        for name in ("a.mp4", "b.mp4"):
            (self.temp_dir / name).write_text("dummy", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def fake_result(self, video_path, **kwargs):
        return video_subtitles.TranscriptionResult(
            video_path, "en", 1.0, 1.0, [SubtitleCue(1, 0.0, 1.0, ["Hi"])]
        )

    def run_with(self, gpu_error):
        gpu_model, cpu_model = object(), object()

        def fake_transcribe(video_path, model, **kwargs):
            if model is gpu_model:
                raise gpu_error
            return self.fake_result(video_path)

        with mock.patch.object(
            video_subtitles,
            "load_whisper_model",
            side_effect=[(gpu_model, "cuda", "float16"), (cpu_model, "cpu", "int8")],
        ) as fake_load, mock.patch.object(
            video_subtitles, "transcribe_video_file", side_effect=fake_transcribe
        ) as fake_transcribe:
            code = main([str(self.temp_dir)])
        return code, fake_load, fake_transcribe, cpu_model

    def test_cuda_error_switches_to_cpu_once(self):
        code, fake_load, fake_transcribe, cpu_model = self.run_with(
            video_subtitles.InferenceError("Library libcublas.so.12 is not found or cannot be loaded")
        )
        self.assertEqual(code, 0)
        self.assertEqual(fake_load.call_count, 2)
        self.assertEqual(fake_load.call_args[1]["device"], "cpu")
        # One failed GPU attempt, one CPU retry, then the second file on CPU
        self.assertEqual(fake_transcribe.call_count, 3)
        self.assertIs(fake_transcribe.call_args[1]["model"], cpu_model)

    def test_file_name_containing_cuda_does_not_switch_to_cpu(self):
        code, fake_load, _, _ = self.run_with(
            RuntimeError("Failed to extract audio track from 'barracuda.mp4': moov atom not found")
        )
        self.assertEqual(code, 1)
        self.assertEqual(fake_load.call_count, 1)

    def test_cpu_run_does_not_reload(self):
        cpu_model = object()

        def fake_transcribe(video_path, model, **kwargs):
            raise video_subtitles.InferenceError("CUDA driver version is insufficient")

        with mock.patch.object(
            video_subtitles, "load_whisper_model", return_value=(cpu_model, "cpu", "int8")
        ) as fake_load, mock.patch.object(
            video_subtitles, "transcribe_video_file", side_effect=fake_transcribe
        ):
            self.assertEqual(main([str(self.temp_dir)]), 1)
        self.assertEqual(fake_load.call_count, 1)

    def test_other_errors_do_not_switch_to_cpu(self):
        code, fake_load, fake_transcribe, _ = self.run_with(RuntimeError("Failed to extract audio track"))
        self.assertEqual(code, 1)
        self.assertEqual(fake_load.call_count, 1)
        self.assertEqual(fake_transcribe.call_count, 2)


class TestLanguageCodes(unittest.TestCase):
    def test_normalize_language_code(self):
        self.assertEqual(video_subtitles.normalize_language_code("english"), "en")
        self.assertEqual(video_subtitles.normalize_language_code("Haitian Creole"), "ht")
        self.assertEqual(video_subtitles.normalize_language_code("FR"), "fr")
        self.assertEqual(video_subtitles.normalize_language_code("xx"), "xx")
        self.assertIsNone(video_subtitles.normalize_language_code(None))

    def test_every_whisper_language_has_a_three_letter_tag(self):
        from faster_whisper.tokenizer import _LANGUAGE_CODES
        self.assertEqual(set(video_subtitles.WHISPER_LANGUAGES), set(_LANGUAGE_CODES))
        for code, (name, tag) in video_subtitles.WHISPER_LANGUAGES.items():
            self.assertRegex(tag, r"^[a-z]{3}$", code)


@unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required")
class TestUnusualFileNames(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_names_"))
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.temp_dir)

    def test_relative_names_are_not_read_as_ffmpeg_options(self):
        for name in ("-clip.mp4", "file:clip.mp4"):
            with self.subTest(name=name):
                make_test_video(self.temp_dir / name)
                video = Path(name)
                with extract_audio_track(video) as wav_path:
                    self.assertGreater(wav_path.stat().st_size, 0)

                srt = Path(name).with_suffix(".srt")
                srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
                out = embed_subtitles_into_container(video, srt, language="en")
                self.assertTrue(out.exists())


@unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required for audio extraction")
class TestOpenAIStyleResponses(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_openai_"))
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)
        self.vid_path = self.temp_dir / "clip.mp4"
        make_test_video(self.vid_path)

    def transcribe_response(self, response):
        with mock.patch.object(video_subtitles, "request_remote_inference", return_value=response):
            return transcribe_video_file(self.vid_path, api_url="http://host:1")

    def test_top_level_words_without_segments(self):
        words = [
            {"word": w, "start": i * 0.3, "end": i * 0.3 + 0.25}
            for i, w in enumerate(["Hello", "everyone,", "this", "is", "a", "test."])
        ]
        result = self.transcribe_response(
            {"language": "english", "text": "Hello everyone, this is a test.", "words": words}
        )
        self.assertEqual([cue.text for cue in result.cues], ["Hello everyone, this is a test."])
        self.assertEqual(result.language, "en")
        self.assertAlmostEqual(result.cues[0].start, 0.0)

    def test_cjk_words_are_joined_without_spaces(self):
        chars = ["今", "天", "很", "好"]
        words = [{"word": c, "start": i * 0.3, "end": i * 0.3 + 0.25} for i, c in enumerate(chars)]
        result = self.transcribe_response(
            {"segments": [{"start": 0.0, "end": 1.2, "text": "今天很好", "words": words}]}
        )
        self.assertEqual(result.cues[0].text, "今天很好")

    def test_word_pieces_follow_segment_text(self):
        words = [
            {"word": " Q", "start": 0.0, "end": 0.2},
            {"word": "&A", "start": 0.2, "end": 0.4},
            {"word": " time.", "start": 0.4, "end": 0.8},
        ]
        result = self.transcribe_response(
            {"segments": [{"start": 0.0, "end": 0.8, "text": " Q&A time.", "words": words}]}
        )
        self.assertEqual(result.cues[0].text, "Q&A time.")

    def test_leading_space_fallback_without_segment_text(self):
        words = [
            {"word": " Q", "start": 0.0, "end": 0.2},
            {"word": "&A", "start": 0.2, "end": 0.4},
            {"word": " time.", "start": 0.4, "end": 0.8},
        ]
        result = self.transcribe_response({"segments": [{"start": 0.0, "end": 0.8, "words": words}]})
        self.assertEqual(result.cues[0].text, "Q&A time.")

    def test_top_level_words_replace_segments_without_words(self):
        words = [{"word": "Bonjour", "start": 0.0, "end": 0.4}, {"word": "tous", "start": 3.0, "end": 3.4}]
        result = self.transcribe_response({
            "text": "Bonjour tous",
            "segments": [{"start": 0.0, "end": 3.4, "text": "Bonjour tous"}],
            "words": words,
        })
        # Word timings are used, so the long pause splits the text into two cues
        self.assertEqual([cue.text for cue in result.cues], ["Bonjour", "tous"])


def echo_reply(prefix="EN "):
    """Fake request_llm_json that translates each cue as prefix + source text, with the right IDs."""
    def fake(system_prompt, payload, **kwargs):
        return {"translations": [{"id": c["id"], "text": prefix + c["text"]} for c in payload["cues"]]}
    return fake


def make_cues(texts, step=2.0):
    return [SubtitleCue(i, (i - 1) * step, (i - 1) * step + 1.5, [t]) for i, t in enumerate(texts, start=1)]


class TestSubtitleParsing(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_parse_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_srt_round_trip(self):
        cues = [
            SubtitleCue(1, 0.5, 2.25, ["Non sono stato io."]),
            SubtitleCue(2, 3723.004, 3725.0, ["Prima riga", "seconda riga"]),
        ]
        path = self.temp_dir / "a.srt"
        path.write_text(render_srt(cues), encoding="utf-8")
        parsed = video_subtitles.parse_subtitle_file(path)
        self.assertEqual(render_srt(parsed), render_srt(cues))

    def test_vtt_round_trip_unescapes_markup(self):
        cues = [SubtitleCue(1, 0.0, 1.0, ["Q&A <tag>"])]
        path = self.temp_dir / "a.vtt"
        path.write_text(render_vtt(cues), encoding="utf-8")
        parsed = video_subtitles.parse_subtitle_file(path)
        self.assertEqual(parsed[0].lines, ["Q&A <tag>"])

    def test_crlf_bom_and_renumbering(self):
        path = self.temp_dir / "b.srt"
        path.write_bytes(
            "﻿7\r\n00:00:01,000 --> 00:00:02,000\r\nCiao\r\n\r\n9\r\n00:00:03,000 --> 00:00:04,000 \r\nA dopo\r\n".encode()
        )
        parsed = video_subtitles.parse_subtitle_file(path)
        self.assertEqual([(c.index, c.start, c.text) for c in parsed], [(1, 1.0, "Ciao"), (2, 3.0, "A dopo")])

    def test_bad_timecode_raises(self):
        path = self.temp_dir / "c.srt"
        path.write_text("1\n00:00:01 --> 00:00:02,000\nCiao\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            video_subtitles.parse_subtitle_file(path)


class TestReadSourceSubtitles(unittest.TestCase):
    CP1252_SRT = "1\r\n00:00:01,000 --> 00:00:02,500\r\nCafé – “déjà vu”\r\n\r\n2\r\n00:00:03,000 --> 00:00:04,000\r\nNästa\r\n"

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_source_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cp1252_srt_parses_with_a_warning_naming_the_file(self):
        path = self.temp_dir / "ep.sv.srt"
        path.write_bytes(self.CP1252_SRT.encode("cp1252"))
        with self.assertLogs("video_subtitles", level="WARNING") as logs:
            cues = video_subtitles.read_source_subtitles(path)
        self.assertEqual(
            [(c.index, c.start, c.end, c.lines) for c in cues],
            [(1, 1.0, 2.5, ["Café – “déjà vu”"]), (2, 3.0, 4.0, ["Nästa"])],
        )
        self.assertEqual(len(logs.output), 1)
        self.assertIn(str(path), logs.output[0])
        self.assertIn("cp1252", logs.output[0])

    def test_utf8_file_logs_no_warning(self):
        path = self.temp_dir / "ep.sv.srt"
        path.write_text(self.CP1252_SRT, encoding="utf-8")
        with mock.patch.object(video_subtitles.logger, "warning") as warning:
            cues = video_subtitles.read_source_subtitles(path)
        warning.assert_not_called()
        self.assertEqual(cues[0].lines, ["Café – “déjà vu”"])

    def test_parse_subtitle_file_still_refuses_cp1252(self):
        path = self.temp_dir / "ep.sv.srt"
        path.write_bytes(self.CP1252_SRT.encode("cp1252"))
        with self.assertRaises(UnicodeDecodeError):
            video_subtitles.parse_subtitle_file(path)

    def test_styling_tags_are_stripped_and_other_text_kept(self):
        path = self.temp_dir / "ep.ko.srt"
        path.write_text(
            "1\n00:00:01,000 --> 00:00:02,000\n{\\an8}<i>Top</i> <b>bold</b> <u>under</u>\n"
            "<font color=\"#fff\">White</font> {\\pos(10,20)\\c&H00FFFF&}text\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nQ&A <tag> {not a tag}\n<I>Upper</I> <FONT face=\"Arial\">case</FONT>\n",
            encoding="utf-8",
        )
        cues = video_subtitles.read_source_subtitles(path)
        self.assertEqual(
            [c.lines for c in cues],
            [["Top bold under", "White text"], ["Q&A <tag> {not a tag}", "Upper case"]],
        )

    def test_vtt_file_works(self):
        path = self.temp_dir / "ep.da.vtt"
        path.write_text(
            "WEBVTT\n\n00:00:01.000 --> 00:00:02.000 align:start\n<i>Hej</i> Q&amp;A &lt;tag&gt;\n\n"
            "00:00:03.000 --> 00:00:04.000\n&lt;i&gt;literal&lt;/i&gt; <b>fed</b>\n",
            encoding="utf-8",
        )
        cues = video_subtitles.read_source_subtitles(path)
        self.assertEqual(
            [(c.index, c.start, c.end, c.lines) for c in cues],
            [(1, 1.0, 2.0, ["Hej Q&A <tag>"]), (2, 3.0, 4.0, ["<i>literal</i> fed"])],
        )

    def test_line_left_empty_by_stripping_is_dropped(self):
        path = self.temp_dir / "ep.ko.srt"
        path.write_text("1\n00:00:01,000 --> 00:00:02,000\n{\\an8}\nHello\n", encoding="utf-8")
        self.assertEqual(video_subtitles.read_source_subtitles(path)[0].lines, ["Hello"])


class TestLLMRequest(unittest.TestCase):
    def reply(self, content, status=200):
        return httpx.Response(
            status, json={"choices": [{"message": {"content": content}}]},
            request=httpx.Request("POST", "http://llm/v1/chat/completions"),
        )

    def call(self, response=None, side_effect=None):
        with mock.patch.object(video_subtitles.httpx, "post", return_value=response, side_effect=side_effect) as post:
            result = video_subtitles.request_llm_json(
                llm_url="http://llm:4000", model="m", system_prompt="sys", payload={"cues": []}, api_key="k"
            )
        return result, post

    def test_sends_chat_request_and_parses_json(self):
        result, post = self.call(self.reply('{"translations": []}'))
        self.assertEqual(result, {"translations": []})
        self.assertEqual(post.call_args[0][0], "http://llm:4000/v1/chat/completions")
        body = post.call_args[1]["json"]
        self.assertEqual(body["model"], "m")
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(post.call_args[1]["headers"], {"Authorization": "Bearer k"})

    def test_strips_think_block_and_code_fence(self):
        content = '<think>{"not": "this"}</think>\n```json\n{"translations": [{"id": 1, "text": "Hi"}]}\n```'
        result, _ = self.call(self.reply(content))
        self.assertEqual(result["translations"][0]["text"], "Hi")

    def test_an_error_body_that_echoes_the_api_key_is_redacted(self):
        key = "sk-fake-chat-key-echoed-back-0123456789"
        request = httpx.Request("POST", "http://llm/v1/chat/completions")
        for response in (
            httpx.Response(401, text=f"invalid api key: {key}", request=request),
            httpx.Response(200, text=f"<html>bad gateway for {key}</html>", request=request),
        ):
            with self.subTest(status=response.status_code), \
                    mock.patch.object(video_subtitles.httpx, "post", return_value=response), \
                    self.assertRaises(video_subtitles.TranslationError) as raised:
                video_subtitles.request_llm_json(
                    llm_url="http://llm:4000", model="m", system_prompt="sys", payload={}, api_key=key
                )
            self.assertNotIn(key, str(raised.exception))
            self.assertIn("<redacted>", str(raised.exception))

    def test_errors_raise_translation_error(self):
        cases = [
            dict(response=self.reply("no json here")),
            dict(response=self.reply("{broken")),
            dict(response=self.reply('{"a": 1}', status=500)),
            dict(response=httpx.Response(200, json={"choices": []}, request=httpx.Request("POST", "http://x"))),
            dict(response=self.reply(None)),
            dict(side_effect=httpx.ConnectError("down")),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(video_subtitles.TranslationError):
                self.call(**case)

    def test_timeout_raises_translation_timeout(self):
        with self.assertRaises(video_subtitles.TranslationTimeout) as ctx:
            self.call(side_effect=httpx.ReadTimeout("timed out"))
        self.assertIsInstance(ctx.exception, video_subtitles.TranslationError)

    def test_check_llm_api(self):
        ok = httpx.Response(200, request=httpx.Request("GET", "http://x"))
        with mock.patch.object(video_subtitles.httpx, "get", return_value=ok) as get:
            self.assertTrue(video_subtitles.check_llm_api("http://llm:4000/v1", api_key="k"))
        self.assertEqual(get.call_args[0][0], "http://llm:4000/v1/models")
        with mock.patch.object(video_subtitles.httpx, "get", side_effect=httpx.ConnectError("down")):
            self.assertFalse(video_subtitles.check_llm_api("http://llm:4000"))


class TestTranslateCues(unittest.TestCase):
    def translate(self, cues, fake, **kwargs):
        with mock.patch.object(video_subtitles, "request_llm_json", side_effect=fake) as req:
            result = video_subtitles.translate_cues(
                cues, "it", "en", llm_url="http://llm", llm_model="m", **kwargs
            )
        return result, req

    def test_keeps_count_index_and_timecodes(self):
        cues = make_cues([f"riga {i}" for i in range(1, 96)])
        result, req = self.translate(cues, echo_reply())
        self.assertEqual(len(result), 95)
        self.assertEqual(req.call_count, 3)  # batches of 40
        for src, out in zip(cues, result):
            self.assertEqual((out.index, out.start, out.end), (src.index, src.start, src.end))
            self.assertEqual(out.text, "EN " + src.text)

    def test_context_carries_previous_translations(self):
        cues = make_cues([f"riga {i}" for i in range(1, 46)])
        _, req = self.translate(cues, echo_reply())
        second_payload = req.call_args_list[1][1]["payload"]
        self.assertEqual(len(second_payload["context"]), video_subtitles.TRANSLATION_CONTEXT_CUES)
        self.assertEqual(second_payload["context"][-1], {"source": "riga 40", "translation": "EN riga 40"})
        self.assertEqual(second_payload["cues"][0]["id"], 41)

    def test_bad_replies_are_retried(self):
        bad_replies = [
            {"translations": [{"id": 2, "text": "x"}, {"id": 1, "text": "y"}]},  # wrong order
            {"translations": [{"id": 1, "text": "x"}]},  # missing ID
            {"translations": [{"id": 1, "text": "x"}, {"id": 2, "text": "y"}, {"id": 3, "text": "z"}]},  # extra
            {"translations": [{"id": 1, "text": "  "}, {"id": 2, "text": "y"}]},  # empty text
            {"wrong": []},
        ]
        for bad in bad_replies:
            calls = []

            def fake(system_prompt, payload, **kwargs):
                calls.append(payload)
                return bad if len(calls) == 1 else echo_reply()(system_prompt, payload)

            with self.subTest(bad=bad):
                result, _ = self.translate(make_cues(["uno", "due"]), fake)
                self.assertEqual([c.text for c in result], ["EN uno", "EN due"])
                self.assertEqual(len(calls), 2)

    def test_stats_count_every_chat_call(self):
        calls = []

        def fake(system_prompt, payload, **kwargs):
            calls.append(payload)
            if len(calls) == 1:
                return {"wrong": []}
            if "shorten" in system_prompt:
                return {"translations": [{"id": c["id"], "text": "Short."} for c in payload["cues"]]}
            return {"translations": [{"id": c["id"], "text": "word " * 30} for c in payload["cues"]]}

        stats = {}
        self.translate(make_cues(["uno", "due"]), fake, stats=stats)
        self.assertEqual(len(calls), 3)  # bad reply, retry, shorten
        self.assertEqual(stats, {"chat_calls": 3})

    def test_stats_keep_the_count_when_translation_fails(self):
        calls = []

        def fake(system_prompt, payload, **kwargs):
            calls.append(payload)
            raise video_subtitles.TranslationError("bad")

        stats = {}
        with self.assertRaises(video_subtitles.TranslationError):
            self.translate(make_cues(["uno"]), fake, stats=stats)
        self.assertEqual(stats, {"chat_calls": len(calls)})

    def test_timeout_is_retried_by_default(self):
        calls = []

        def fake(system_prompt, payload, **kwargs):
            calls.append(payload)
            if len(calls) == 1:
                raise video_subtitles.TranslationTimeout("slow")
            return echo_reply()(system_prompt, payload)

        result, _ = self.translate(make_cues(["uno"]), fake)
        self.assertEqual(result[0].text, "EN uno")
        self.assertEqual(len(calls), 2)

    def test_timeout_stops_at_once_without_retry_timeouts(self):
        calls = []

        def fake(system_prompt, payload, **kwargs):
            calls.append(payload)
            raise video_subtitles.TranslationTimeout("slow")

        with self.assertRaises(video_subtitles.TranslationTimeout):
            self.translate(make_cues(["uno", "due", "tre"]), fake, retry_timeouts=False)
        self.assertEqual(len(calls), 1)  # no retry, no split

    def test_timeout_after_a_split_stops_without_retry_timeouts(self):
        calls = []

        def fake(system_prompt, payload, **kwargs):
            calls.append(payload)
            if len(payload["cues"]) == 4:
                raise video_subtitles.TranslationError("too many")
            raise video_subtitles.TranslationTimeout("slow")

        with self.assertRaises(video_subtitles.TranslationTimeout):
            self.translate(make_cues(["uno", "due", "tre", "quattro"]), fake, retry_timeouts=False)
        self.assertEqual(len(calls), 1 + video_subtitles.TRANSLATION_RETRIES + 1)

    def test_failing_batch_is_split_then_fails_on_single_cue(self):
        calls = []

        def fake(system_prompt, payload, **kwargs):
            ids = [c["id"] for c in payload["cues"]]
            calls.append(ids)
            if 2 in ids:
                raise video_subtitles.TranslationError("bad")
            return echo_reply()(system_prompt, payload)

        with self.assertRaisesRegex(video_subtitles.TranslationError, "Cue 2 could not be translated"):
            self.translate(make_cues(["uno", "due", "tre", "quattro"]), fake)
        attempts = 1 + video_subtitles.TRANSLATION_RETRIES
        self.assertEqual(calls[:attempts], [[1, 2, 3, 4]] * attempts)
        self.assertEqual(calls[attempts:attempts * 2], [[1, 2]] * attempts)
        self.assertEqual(calls[attempts * 2:], [[1]] + [[2]] * attempts)

    def test_split_recovers_when_halves_succeed(self):
        def fake(system_prompt, payload, **kwargs):
            if len(payload["cues"]) == 4:
                raise video_subtitles.TranslationError("too many")
            return echo_reply()(system_prompt, payload)

        result, _ = self.translate(make_cues(["uno", "due", "tre", "quattro"]), fake)
        self.assertEqual([c.text for c in result], ["EN uno", "EN due", "EN tre", "EN quattro"])

    def test_long_translation_is_shortened(self):
        long_text = "word " * 30

        def fake(system_prompt, payload, **kwargs):
            if "shorten" in system_prompt:
                return {"translations": [{"id": c["id"], "text": "Short."} for c in payload["cues"]]}
            return {"translations": [{"id": c["id"], "text": long_text} for c in payload["cues"]]}

        result, req = self.translate(make_cues(["lungo"]), fake)
        self.assertEqual(result[0].lines, ["Short."])
        self.assertEqual(req.call_count, 2)

    def test_long_translation_keeps_all_text_when_shortening_fails(self):
        long_text = " ".join(f"w{i}" for i in range(40))

        def fake(system_prompt, payload, **kwargs):
            if "shorten" in system_prompt:
                raise video_subtitles.TranslationError("no")
            return {"translations": [{"id": c["id"], "text": long_text} for c in payload["cues"]]}

        with self.assertLogs(video_subtitles.logger, "WARNING") as logs:
            result, _ = self.translate(make_cues(["lungo"]), fake, max_line_len=42, max_lines=2)
        self.assertEqual(" ".join(result[0].lines), long_text)
        self.assertGreater(len(result[0].lines), 2)
        self.assertTrue(any("no text is dropped" in line for line in logs.output))

    def test_empty_source_cue_is_not_sent(self):
        cues = make_cues(["uno", "due"])
        cues[1].lines = []
        result, req = self.translate(cues, echo_reply())
        self.assertEqual([c["id"] for c in req.call_args[1]["payload"]["cues"]], [1])
        self.assertEqual(result[1].lines, [])

    def test_repeated_translations_are_flagged(self):
        def fake(system_prompt, payload, **kwargs):
            return {"translations": [{"id": c["id"], "text": "Same."} for c in payload["cues"]]}

        with self.assertLogs(video_subtitles.logger, "WARNING") as logs:
            self.translate(make_cues(["a", "b", "c"]), fake)
        self.assertTrue(any("repeat the same text" in line for line in logs.output))

    def test_prompt_names_languages(self):
        _, req = self.translate(make_cues(["uno"]), echo_reply())
        prompt = req.call_args[1]["system_prompt"]
        self.assertIn("from Italian to English", prompt)
        self.assertEqual(video_subtitles.language_name("xx"), "xx")


class TestTwoPassMain(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_twopass_"))
        self.video = self.temp_dir / "clip.mkv"
        self.video.write_text("dummy", encoding="utf-8")
        self.source_cues = make_cues(["Non sono stato io.", "Quale strada?"])

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def fake_result(self, video_path, **kwargs):
        return video_subtitles.TranscriptionResult(video_path, "it", 1.0, 4.0, self.source_cues)

    def run_main(self, extra, transcribe=None, llm=None, llm_ok=True, path=None):
        argv = [str(path or self.video), "--translate-to", "en", "--llm-url", "http://llm", "--llm-model", "m", *extra]
        self.stdout = io.StringIO()
        with mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")), \
                mock.patch.object(video_subtitles, "check_llm_api", return_value=llm_ok), \
                mock.patch.object(
                    video_subtitles, "transcribe_video_file", side_effect=transcribe or self.fake_result
                ) as fake_transcribe, \
                mock.patch.object(video_subtitles, "request_llm_json", side_effect=llm or echo_reply()) as fake_llm, \
                mock.patch.object(video_subtitles, "embed_subtitles_into_container") as fake_embed, \
                contextlib.redirect_stdout(self.stdout):
            code = main(argv)
        return code, fake_transcribe, fake_llm, fake_embed

    def test_invalid_option_mixes(self):
        cases = [
            ["--translate-to", "en", "--task", "translate", "--llm-url", "u", "--llm-model", "m"],
            ["--translate-to", "en", "--sub-lang-tag", "en", "--llm-url", "u", "--llm-model", "m"],
            ["--translate-to", "en", "--llm-model", "m"],
            ["--translate-to", "en", "--llm-url", "u"],
            ["--translate-to", "klingon", "--llm-url", "u", "--llm-model", "m"],
        ]
        for extra in cases:
            with self.subTest(extra=extra), mock.patch.dict(os.environ, {}, clear=False), \
                    mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                main([str(self.video), *extra])

    def test_llm_options_default_from_environment(self):
        env = {
            "VIDEO_SUBTITLES_LLM_URL": "http://env-llm",
            "VIDEO_SUBTITLES_LLM_MODEL": "env-model",
            "VIDEO_SUBTITLES_LLM_API_KEY": "env-key",
        }
        with mock.patch.dict(os.environ, env):
            args = build_parser().parse_args(["x"])
        self.assertEqual((args.llm_url, args.llm_model, args.llm_api_key), ("http://env-llm", "env-model", "env-key"))

    def test_help_never_prints_api_keys(self):
        env = {"VIDEO_SUBTITLES_API_KEY": "secret-stt", "VIDEO_SUBTITLES_LLM_API_KEY": "secret-llm"}
        with mock.patch.dict(os.environ, env):
            text = build_parser().format_help()
        self.assertNotIn("secret-stt", text)
        self.assertNotIn("secret-llm", text)
        self.assertIn("(default: srt)", text)

    def test_writes_source_and_target_files(self):
        code, fake_transcribe, _, _ = self.run_main([])
        self.assertEqual(code, 0)
        self.assertEqual(fake_transcribe.call_args[1]["task"], "transcribe")
        source = (self.temp_dir / "clip.it.srt").read_text(encoding="utf-8")
        target = (self.temp_dir / "clip.en.srt").read_text(encoding="utf-8")
        self.assertIn("Non sono stato io.", source)
        self.assertIn("EN Non sono stato io.", target)
        # Same timecodes in both files
        timing = lambda s: re.findall(r".* --> .*", s)  # noqa: E731
        self.assertEqual(timing(source), timing(target))

    def test_existing_source_file_skips_whisper(self):
        (self.temp_dir / "clip.it.srt").write_text(render_srt(self.source_cues), encoding="utf-8")
        code, fake_transcribe, _, _ = self.run_main(["--language", "it"])
        self.assertEqual(code, 0)
        fake_transcribe.assert_not_called()
        self.assertTrue((self.temp_dir / "clip.en.srt").exists())

    def test_reused_source_and_target_keep_the_original_timing(self):
        short = [SubtitleCue(1, 0.0, 0.3, ["Sì."]), SubtitleCue(2, 5.0, 6.5, ["Quale strada?"])]
        source_path = self.temp_dir / "clip.it.srt"
        source_path.write_text(render_srt(short), encoding="utf-8")
        code, _, _, _ = self.run_main(["--language", "it"])
        self.assertEqual(code, 0)
        target = (self.temp_dir / "clip.en.srt").read_text(encoding="utf-8")
        timing = lambda s: re.findall(r".* --> .*", s)  # noqa: E731
        source = source_path.read_text(encoding="utf-8")
        self.assertEqual(source, render_srt(short))
        self.assertEqual(timing(source), timing(target))
        self.assertIn("00:00:00,000 --> 00:00:00,300", target)

    def test_overwrite_transcribes_again(self):
        (self.temp_dir / "clip.it.srt").write_text(render_srt(self.source_cues), encoding="utf-8")
        code, fake_transcribe, _, _ = self.run_main(["--language", "it", "--overwrite"])
        self.assertEqual(code, 0)
        fake_transcribe.assert_called_once()

    def test_existing_target_is_refused(self):
        # review follow-up: the target-language file is a final output, so it is guarded
        target = self.temp_dir / "clip.en.srt"
        target.write_text("done", encoding="utf-8")
        code, fake_transcribe, fake_llm, _ = self.run_main([])
        self.assertEqual(code, 3)
        fake_transcribe.assert_not_called()
        fake_llm.assert_not_called()
        self.assertEqual(target.read_text(encoding="utf-8"), "done")
        self.assertEqual(
            self.stdout.getvalue(),
            f'subtitles for "the spoken language" already exist: {target} '
            "— use --overwrite to recreate subtitles in the spoken language\n",
        )

    def test_existing_source_and_target_refuses_without_touching_either(self):
        source = self.temp_dir / "clip.it.srt"
        target = self.temp_dir / "clip.en.srt"
        source.write_text(render_srt(self.source_cues), encoding="utf-8")
        target.write_text("done", encoding="utf-8")
        before = source.read_bytes()
        code, fake_transcribe, fake_llm, _ = self.run_main(["--language", "it"])
        self.assertEqual(code, 3)
        fake_transcribe.assert_not_called()
        fake_llm.assert_not_called()
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(target.read_text(encoding="utf-8"), "done")
        self.assertIn('subtitles for "it" already exist:', self.stdout.getvalue())

    def test_loop_gate_stops_translation(self):
        self.source_cues = make_cues(["Non sono stato io."] * video_subtitles.LOOP_GATE_MIN_RUN)
        code, _, fake_llm, _ = self.run_main([])
        self.assertEqual(code, 1)
        fake_llm.assert_not_called()
        self.assertTrue((self.temp_dir / "clip.it.srt").exists(), "Source file is kept for inspection")
        self.assertFalse((self.temp_dir / "clip.en.srt").exists())

    def test_loop_gate_allows_short_real_repeats(self):
        self.source_cues = make_cues(["Non sono stato io."] * 5)
        code, _, fake_llm, _ = self.run_main([])
        self.assertEqual(code, 0)
        fake_llm.assert_called()

    def test_loop_gate_lists_every_long_run_worst_first(self):
        # review follow-up: several loops in one episode must all be named, not only the worst
        self.source_cues = make_cues(["Prima."] * 10 + ["Ponte."] + ["Seconda."] * 12)
        with self.assertLogs("video_subtitles", level="WARNING") as logs:
            code, _, fake_llm, _ = self.run_main([])
        self.assertEqual(code, 1)
        fake_llm.assert_not_called()
        message = "\n".join(logs.output)
        # Exact listed lines: cue range, length, timecodes, text (make_cues: step 2.0, 1.5 s cues)
        self.assertIn("  cues 12-23 (12 cues, 00:00:22,000 --> 00:00:45,500): 'Seconda.'", message)
        self.assertIn("  cues 1-10 (10 cues, 00:00:00,000 --> 00:00:19,500): 'Prima.'", message)
        # Worst first: the 12-run is listed before the 10-run
        self.assertLess(message.index("cues 12-23"), message.index("cues 1-10"))
        # Every run is listed, so there is no rest count (guards `if rest > 0`)
        self.assertNotIn("more loop runs", message)
        # No short runs here, so no short-run warning at all (guards `if short`)
        self.assertFalse(any("Short repeated-cue runs" in m for m in logs.output))

    def test_loop_gate_errors_on_long_run_and_warns_on_short_ones(self):
        # review follow-up: the 12-run stops the file; the 5-run and 3-run get one warning summary line
        self.source_cues = make_cues(
            ["Lunga."] * 12 + ["Ponte."] + ["Corta."] * 5 + ["Ponte due."] + ["Breve."] * 3
        )
        with self.assertLogs("video_subtitles", level="WARNING") as logs:
            code, _, fake_llm, _ = self.run_main([])
        self.assertEqual(code, 1)
        fake_llm.assert_not_called()
        errors = [m for m in logs.output if m.startswith("ERROR")]
        self.assertTrue(any("cues 1-12" in m for m in errors))
        self.assertFalse(any("cues 14-18" in m or "cues 20-22" in m for m in errors))
        short_warnings = [m for m in logs.output if m.startswith("WARNING") and "cues 14-18" in m]
        self.assertEqual(len(short_warnings), 1, "One summary line for all short runs")
        self.assertIn("cues 20-22", short_warnings[0])
        self.assertIn("Corta.", short_warnings[0])
        self.assertIn("Breve.", short_warnings[0])

    def test_loop_gate_caps_the_list_at_20_and_truncates_text(self):
        texts = ["X" * 80] * 10 + ["Ponte 0."]
        for k in range(1, 25):
            texts += [f"Ripetizione numero {k}."] * 10 + [f"Ponte {k}."]
        self.source_cues = make_cues(texts)
        with self.assertLogs("video_subtitles", level="ERROR") as logs:
            code, _, _, _ = self.run_main([])
        self.assertEqual(code, 1)
        message = "\n".join(logs.output)
        self.assertEqual(message.count(" --> "), 20, "At most 20 runs listed")
        self.assertIn("and 5 more loop runs", message)
        self.assertIn("X" * 60, message)
        self.assertNotIn("X" * 61, message)

    def test_loop_gate_exit_code_is_one_in_file_and_directory_mode(self):
        self.source_cues = make_cues(["Non sono stato io."] * video_subtitles.LOOP_GATE_MIN_RUN)
        for target in (self.video, self.temp_dir):
            with self.subTest(target=target):
                code, _, fake_llm, _ = self.run_main([], path=target)
                self.assertEqual(code, 1)
                fake_llm.assert_not_called()

    def test_same_language_writes_one_file_without_llm(self):
        def english(video_path, **kwargs):
            return video_subtitles.TranscriptionResult(video_path, "en", 1.0, 4.0, self.source_cues)

        code, _, fake_llm, _ = self.run_main([], transcribe=english)
        self.assertEqual(code, 0)
        fake_llm.assert_not_called()
        self.assertEqual(sorted(p.name for p in self.temp_dir.glob("*.srt")), ["clip.en.srt"])

    def test_translation_failure_keeps_source(self):
        def broken(system_prompt, payload, **kwargs):
            raise video_subtitles.TranslationError("down")

        code, _, _, _ = self.run_main([], llm=broken)
        self.assertEqual(code, 1)
        self.assertTrue((self.temp_dir / "clip.it.srt").exists())
        self.assertFalse((self.temp_dir / "clip.en.srt").exists())

    def test_unreachable_llm_fails_before_work(self):
        code, fake_transcribe, _, _ = self.run_main([], llm_ok=False)
        self.assertEqual(code, 1)
        fake_transcribe.assert_not_called()

    def test_embed_uses_target_file(self):
        code, _, _, fake_embed = self.run_main(["--embed"])
        self.assertEqual(code, 0)
        kwargs = fake_embed.call_args[1]
        self.assertEqual(kwargs["subtitle_path"], self.temp_dir / "clip.en.srt")
        self.assertEqual(kwargs["language"], "en")

    def test_embed_only_reuses_target_language(self):
        (self.temp_dir / "clip.en.srt").write_text(render_srt(self.source_cues), encoding="utf-8")
        code, fake_transcribe, _, fake_embed = self.run_main(["--embed"])
        self.assertEqual(code, 0)
        fake_transcribe.assert_not_called()
        self.assertEqual(fake_embed.call_args[1]["language"], "en")

    def test_both_formats(self):
        code, _, _, _ = self.run_main(["--output-format", "both"])
        self.assertEqual(code, 0)
        names = sorted(p.name for p in self.temp_dir.iterdir() if p.suffix in (".srt", ".vtt"))
        self.assertEqual(names, ["clip.en.srt", "clip.en.vtt", "clip.it.srt", "clip.it.vtt"])


LANG_GATE_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "lang_gate"


def lang_gate_cues(name):
    return video_subtitles.parse_subtitle_file(LANG_GATE_FIXTURES / name)


class TestLanguageDrift(unittest.TestCase):
    """detect_language_drift scores each long enough cue with an offline detector."""

    def test_clean_spanish_passes(self):
        report = video_subtitles.detect_language_drift(lang_gate_cues("es_clean.srt"), "es")
        self.assertTrue(report.supported)
        self.assertEqual(report.scored, 30)
        self.assertEqual(report.off_language, 0)
        self.assertEqual(report.share, 0.0)
        self.assertEqual(report.ranges, [])
        self.assertIsNone(video_subtitles.language_drift_error(report, threshold=0.10))

    def test_thirty_percent_english_fails_with_the_right_ranges(self):
        report = video_subtitles.detect_language_drift(lang_gate_cues("es_30pct_english.srt"), "es")
        self.assertEqual((report.scored, report.off_language), (30, 9))
        self.assertAlmostEqual(report.share, 0.3)
        self.assertEqual(report.languages, {"en": 9})
        # The short "OK." cue 16 is not scored, so it does not split the 14-17 block.
        self.assertEqual(report.ranges, [(4, 6), (14, 17), (28, 30)])
        self.assertEqual(report.examples[0], "I don't know what you're doing here.")
        message = video_subtitles.language_drift_error(report, threshold=0.10)
        self.assertIsNotNone(message)
        for part in ("9 of 30", "English", "4-6, 14-17, 28-30", "I don't know what you're doing here.",
                     "Whisper with --language es"):
            self.assertIn(part, message)
        # 2-3 example lines, not the whole list
        self.assertLessEqual(len(report.examples), 3)

    def test_short_cues_are_not_scored(self):
        cues = make_cues(["OK.", "Thank you.", "Hey, Johnny!", "Sí."])
        report = video_subtitles.detect_language_drift(cues, "es")
        self.assertEqual((report.scored, report.off_language), (0, 0))
        self.assertIsNone(video_subtitles.language_drift_error(report, threshold=0.10))
        # The same English lines are scored once min_chars allows them.
        report = video_subtitles.detect_language_drift(
            make_cues(["Thank you very much, sir.", "I really do not know."]), "es", min_chars=5
        )
        self.assertEqual((report.scored, report.off_language), (2, 2))

    def test_min_chars_counts_letters_only(self):
        # 19 letters plus digits and punctuation: not scored at min_chars=20.
        report = video_subtitles.detect_language_drift(make_cues(["Where is my 12345 car now?!"]), "es")
        self.assertEqual(report.scored, 0)

    def test_short_english_song_under_threshold_passes(self):
        report = video_subtitles.detect_language_drift(lang_gate_cues("es_short_english_song.srt"), "es")
        self.assertEqual((report.scored, report.off_language), (32, 2))
        self.assertIsNone(video_subtitles.language_drift_error(report, threshold=0.10))

    def test_lyrics_cues_are_not_counted(self):
        cues = lang_gate_cues("es_english_lyrics.srt")
        report = video_subtitles.detect_language_drift(cues, "es")
        self.assertEqual(report.lyrics_skipped, 8)
        self.assertEqual((report.scored, report.off_language), (30, 0))
        self.assertIsNone(video_subtitles.language_drift_error(report, threshold=0.10))

    def test_same_lyrics_without_notes_fail(self):
        cues = lang_gate_cues("es_english_lyrics.srt")
        for cue in cues:
            cue.lines = [line.replace("♪", "").strip() for line in cue.lines]
        report = video_subtitles.detect_language_drift(cues, "es")
        self.assertEqual((report.lyrics_skipped, report.scored, report.off_language), (0, 38, 8))
        self.assertEqual(report.ranges, [(16, 23)])
        self.assertIsNotNone(video_subtitles.language_drift_error(report, threshold=0.10))

    def test_lyrics_marker_in_any_line_skips_the_cue(self):
        cues = [SubtitleCue(1, 0.0, 2.0, ["♪ Hold me closer, never", "let me go tonight"])]
        report = video_subtitles.detect_language_drift(cues, "es")
        self.assertEqual((report.lyrics_skipped, report.scored), (1, 0))

    def test_error_lists_at_most_ten_ranges(self):
        spanish = "Pero eso no tiene nada que ver contigo."
        english = "Where is the money I gave you yesterday?"
        report = video_subtitles.detect_language_drift(make_cues([spanish, english] * 15), "es")
        self.assertEqual(len(report.ranges), 15)
        message = video_subtitles.language_drift_error(report, threshold=0.10)
        self.assertIn("Cues 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 and 5 more.", message)

    def test_threshold_changes_the_outcome(self):
        mixed = video_subtitles.detect_language_drift(lang_gate_cues("es_30pct_english.srt"), "es")
        self.assertIsNone(video_subtitles.language_drift_error(mixed, threshold=0.5))
        song = video_subtitles.detect_language_drift(lang_gate_cues("es_short_english_song.srt"), "es")
        self.assertIsNotNone(video_subtitles.language_drift_error(song, threshold=0.05))

    def test_share_equal_to_threshold_passes(self):
        mixed = video_subtitles.detect_language_drift(lang_gate_cues("es_30pct_english.srt"), "es")
        self.assertIsNone(video_subtitles.language_drift_error(mixed, threshold=0.3))

    def test_unsupported_language_is_not_scored(self):
        for code in ("haw", "xx", "", None):
            with self.subTest(code=code):
                report = video_subtitles.detect_language_drift(lang_gate_cues("es_30pct_english.srt"), code)
                self.assertFalse(report.supported)
                self.assertEqual(report.scored, 0)
                self.assertIsNone(video_subtitles.language_drift_error(report, threshold=0.10))

    def test_expected_language_code_is_normalized(self):
        report = video_subtitles.detect_language_drift(lang_gate_cues("es_30pct_english.srt"), "ES")
        self.assertTrue(report.supported)
        self.assertEqual(report.off_language, 9)

    def test_no_network_call(self):
        video_subtitles._language_detector.cache_clear()

        def no_network(*args, **kwargs):
            raise AssertionError("network call during the language check")

        with mock.patch("socket.socket.connect", side_effect=no_network), \
                mock.patch("socket.create_connection", side_effect=no_network), \
                mock.patch("socket.getaddrinfo", side_effect=no_network):
            report = video_subtitles.detect_language_drift(lang_gate_cues("es_30pct_english.srt"), "es")
        self.assertEqual(report.off_language, 9)


class TestLanguageGateMain(unittest.TestCase):
    """The language gate in two-pass mode: on by default, before translate_cues."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_langgate_"))
        self.video = self.temp_dir / "clip.mkv"
        self.video.write_text("dummy", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def run_main(self, fixture, extra=(), lang="es"):
        cues = lang_gate_cues(fixture)

        def fake_result(video_path, **kwargs):
            return video_subtitles.TranscriptionResult(video_path, lang, 1.0, 120.0, cues)

        argv = [str(self.video), "--translate-to", "en", "--llm-url", "http://llm", "--llm-model", "m", *extra]
        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")), \
                mock.patch.object(video_subtitles, "check_llm_api", return_value=True), \
                mock.patch.object(video_subtitles, "transcribe_video_file", side_effect=fake_result), \
                mock.patch.object(video_subtitles, "request_llm_json", side_effect=echo_reply()) as fake_llm, \
                self.assertLogs(video_subtitles.logger, level="INFO") as logs:
            code = main(argv)
        return code, fake_llm, "\n".join(logs.output)

    def test_gate_is_on_by_default_and_stops_before_translation(self):
        code, fake_llm, logs = self.run_main("es_30pct_english.srt")
        self.assertEqual(code, 1)
        fake_llm.assert_not_called()
        self.assertIn("9 of 30", logs)
        self.assertIn("4-6, 14-17, 28-30", logs)
        self.assertIn("Whisper with --language es", logs)
        self.assertTrue((self.temp_dir / "clip.es.srt").exists(), "Source file is kept for inspection")
        self.assertFalse((self.temp_dir / "clip.en.srt").exists())

    def test_clean_file_is_translated(self):
        code, fake_llm, _ = self.run_main("es_clean.srt")
        self.assertEqual(code, 0)
        fake_llm.assert_called()
        self.assertTrue((self.temp_dir / "clip.en.srt").exists())

    def test_english_lyrics_section_passes(self):
        code, fake_llm, logs = self.run_main("es_english_lyrics.srt")
        self.assertEqual(code, 0)
        fake_llm.assert_called()
        self.assertIn("8 lyrics cues", logs)

    def test_skip_lang_check_skips_it(self):
        with mock.patch.object(video_subtitles, "detect_language_drift") as fake_detect:
            code, fake_llm, _ = self.run_main("es_30pct_english.srt", ["--skip-lang-check"])
        self.assertEqual(code, 0)
        fake_detect.assert_not_called()
        fake_llm.assert_called()

    def test_threshold_flag_changes_the_outcome(self):
        code, fake_llm, _ = self.run_main("es_30pct_english.srt", ["--lang-check-threshold", "0.5"])
        self.assertEqual(code, 0)
        fake_llm.assert_called()
        code, fake_llm, _ = self.run_main("es_short_english_song.srt", ["--lang-check-threshold", "0.05", "--overwrite"])
        self.assertEqual(code, 1)
        fake_llm.assert_not_called()

    def test_threshold_must_be_between_0_and_1(self):
        for value in ("-0.1", "1.5", "nan"):
            with self.subTest(value=value), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                main([str(self.video), "--lang-check-threshold", value])

    def test_unsupported_language_warns_and_passes(self):
        code, fake_llm, logs = self.run_main("es_30pct_english.srt", lang="haw")
        self.assertEqual(code, 0)
        fake_llm.assert_called()
        self.assertIn("WARNING", logs)
        self.assertIn("cannot check 'haw'", logs)

    def test_source_lang_flag_sets_the_expected_language(self):
        # --language es is the expected language even when the result reports another code.
        code, fake_llm, _ = self.run_main("es_30pct_english.srt", ["--language", "es"], lang="haw")
        self.assertEqual(code, 1)
        fake_llm.assert_not_called()

    def test_flags_are_in_help(self):
        text = build_parser().format_help()
        self.assertIn("--skip-lang-check", text)
        self.assertIn("--lang-check-threshold", text)


@unittest.skipUnless(
    os.environ.get("VIDEO_SUBTITLES_TEST_LLM_URL") and os.environ.get("VIDEO_SUBTITLES_TEST_LLM_MODEL"),
    "Set VIDEO_SUBTITLES_TEST_LLM_URL and VIDEO_SUBTITLES_TEST_LLM_MODEL to test a live chat API.",
)
class TestLiveLLMTranslation(unittest.TestCase):
    def test_translates_three_italian_cues(self):
        cues = make_cues(["Non sono stato io.", "Dove hai incontrato la ragazza?", "Quale strada?"])
        result = video_subtitles.translate_cues(
            cues, "it", "en",
            llm_url=os.environ["VIDEO_SUBTITLES_TEST_LLM_URL"],
            llm_model=os.environ["VIDEO_SUBTITLES_TEST_LLM_MODEL"],
            llm_api_key=os.environ.get("VIDEO_SUBTITLES_LLM_API_KEY"),
        )
        self.assertEqual([(c.index, c.start, c.end) for c in result], [(c.index, c.start, c.end) for c in cues])
        self.assertTrue(all(c.text for c in result))
        self.assertIn("girl", result[1].text.lower())



class TestGapFill(unittest.TestCase):
    def test_finds_gaps_at_start_middle_and_end(self):
        segs = [
            {"start": 5.0, "end": 8.0, "text": "uno"},
            {"start": 8.5, "end": 9.0, "text": "dos"},
            {"start": 20.0, "end": 22.0, "text": "tres"},
            {"start": 12.0, "end": 13.0, "text": "   "},  # empty text does not cover anything
        ]
        self.assertEqual(find_transcript_gaps(segs, 30.0), [(0.0, 5.0), (9.0, 20.0), (22.0, 30.0)])

    def test_word_times_reveal_gap_hidden_by_stretched_segment(self):
        # The segment claims 0-20s, but its words end at 4s
        segs = [{"start": 0.0, "end": 20.0, "text": "hola amigo",
                 "words": [{"word": " hola", "start": 0.0, "end": 2.0}, {"word": " amigo", "start": 2.0, "end": 4.0}]}]
        self.assertEqual(find_transcript_gaps(segs, 20.0), [(4.0, 20.0)])

    def test_short_gaps_are_ignored(self):
        segs = [{"start": 0.0, "end": 4.0, "text": "a"}, {"start": 6.0, "end": 10.0, "text": "b"}]
        self.assertEqual(find_transcript_gaps(segs, 11.0), [])

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required to cut gap clips")
    def test_fill_shifts_times_and_drops_noise_and_repeats(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_gapfill_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        wav = tmp / "a.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "30", str(wav)],
            check=True,
        )
        main_pass = [{"start": 0.0, "end": 10.0, "text": "hola"}, {"start": 20.0, "end": 30.0, "text": "adios"}]
        good = {"start": 1.0, "end": 2.0, "text": " ¡Auxilio!", "no_speech_prob": 0.1, "avg_logprob": -0.3,
                "compression_ratio": 1.2, "words": [{"word": " ¡Auxilio!", "start": 1.0, "end": 2.0}]}
        noise = dict(good, text=" Gracias.", no_speech_prob=0.9)
        loop = [dict(good, text=" ¡Vamos!", start=3.0 + i, end=3.5 + i) for i in range(3)]
        reply = {"segments": [good, noise, *loop]}
        with mock.patch.object(video_subtitles, "request_remote_inference", return_value=reply) as req:
            added = fill_transcript_gaps(wav, main_pass, 30.0, api_url="http://whisper")
        self.assertFalse(req.call_args.kwargs["vad_filter"])
        self.assertEqual([seg["text"] for seg in added], [" ¡Auxilio!"])
        # The gap starts at 10.0, the clip 0.3s earlier
        self.assertAlmostEqual(added[0]["start"], 10.7)
        self.assertAlmostEqual(added[0]["words"][0]["end"], 11.7)

    def test_no_gaps_means_no_requests(self):
        main_pass = [{"start": 0.0, "end": 10.0, "text": "hola"}]
        with mock.patch.object(video_subtitles, "request_remote_inference") as req:
            self.assertEqual(fill_transcript_gaps(Path("unused.wav"), main_pass, 10.0, api_url="http://w"), [])
        req.assert_not_called()

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required to cut gap clips")
    def test_local_model_fill_drops_empty_and_low_confidence_lines(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_gapfill_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        wav = tmp / "a.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "10", str(wav)],
            check=True,
        )
        seg = lambda text, logprob: SimpleNamespace(  # noqa: E731
            start=0.5, end=1.0, text=text, no_speech_prob=0.1, avg_logprob=logprob,
            compression_ratio=1.0, words=None,
        )
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (iter([seg("  ", -0.2), seg(" Mumble", -1.5), seg(" Hola", -0.2)]), None)
        added = fill_transcript_gaps(wav, [], 10.0, model=fake_model)
        self.assertFalse(fake_model.transcribe.call_args.kwargs["vad_filter"])
        self.assertEqual([a["text"] for a in added], [" Hola"])
        self.assertIsNone(added[0]["words"])

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required for audio extraction")
    def test_failed_gap_fill_keeps_main_pass(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_gapfill_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        vid = tmp / "clip.mp4"
        make_test_video(vid)
        info = SimpleNamespace(duration=2.0, language="es", language_probability=1.0)
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (iter([SimpleNamespace(start=0.0, end=0.4, text=" Hola", words=None)]), info)
        with mock.patch.object(video_subtitles, "fill_transcript_gaps", side_effect=RuntimeError("server down")), \
                self.assertLogs(video_subtitles.logger, "WARNING") as logs:
            result = transcribe_video_file(vid, model=fake_model, show_progress=False, vad_filter=False, fill_gaps=True)
        self.assertEqual([c.text for c in result.cues], ["Hola"])
        self.assertIn("Gap fill failed", "\n".join(logs.output))

    @unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required for audio extraction")
    def test_gap_segments_become_cues_in_order(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_gapfill_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        vid = tmp / "clip.mp4"
        make_test_video(vid)
        segments = [SimpleNamespace(start=0.0, end=0.4, text=" Hola", words=None)]
        info = SimpleNamespace(duration=2.0, language="es", language_probability=1.0)
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (iter(segments), info)
        extra = [{"start": 1.0, "end": 1.5, "text": " ¡Auxilio!", "words": None}]
        with mock.patch.object(video_subtitles, "fill_transcript_gaps", return_value=extra) as fill:
            result = transcribe_video_file(
                vid, model=fake_model, show_progress=False, vad_filter=False, fill_gaps=True
            )
        self.assertIs(fill.call_args.kwargs["model"], fake_model)
        self.assertEqual([c.text for c in result.cues], ["Hola", "¡Auxilio!"])

STT_REPLY = {
    "duration": 1.0,
    "language": "french",
    "text": "Bonjour tout le monde. Encore une fois",
    "segments": [
        {"start": 0.0, "end": 0.6, "text": " Bonjour tout le monde.", "words": [
            {"word": " Bonjour", "start": 0.0, "end": 0.2, "probability": 0.9},
            {"word": " tout", "start": 0.2, "end": 0.3, "probability": 0.9},
            {"word": " le", "start": 0.3, "end": 0.4, "probability": 0.9},
            {"word": " monde.", "start": 0.4, "end": 0.6, "probability": 0.9},
        ]},
        {"start": 0.6, "end": 1.0, "text": " Encore une fois"},
    ],
}


def cue_tuples(cues):
    return [(c.index, round(c.start, 6), round(c.end, 6), tuple(c.lines)) for c in cues]


@unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required for audio extraction")
class TestBuildCues(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_build_cues_"))
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)
        self.vid_path = self.temp_dir / "clip.mp4"
        make_test_video(self.vid_path)

    def test_same_cues_as_the_cli_path(self):
        with FakeSTT(STT_REPLY) as server:
            cli = transcribe_video_file(self.vid_path, api_url=server.url, api_key="k")
            with extract_audio_track(self.vid_path) as wav_path:
                result = video_subtitles.build_cues(wav_path, api_url=server.url, api_key="k")
        self.assertEqual(cue_tuples(result.cues), cue_tuples(cli.cues))
        self.assertEqual(len(result.cues), 2)
        self.assertEqual(result.language, cli.language)
        self.assertEqual(result.language, "fr")
        self.assertEqual(result.duration, cli.duration)
        # Without stt_audio_path both paths send the 16 kHz WAV, as before
        for upload in server.requests:
            self.assertEqual(upload["content_type"], "audio/wav")
            self.assertTrue(upload["filename"].endswith(".wav"))
            self.assertEqual(upload["path"], "/v1/audio/transcriptions")

    def test_compressed_upload_goes_to_stt_with_its_real_content_type(self):
        upload = self.temp_dir / "visitor upload.m4a"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(self.vid_path), "-vn", "-c:a", "aac", str(upload)],
            check=True,
        )
        with FakeSTT(STT_REPLY) as server:
            with extract_audio_track(self.vid_path) as wav_path:
                result = video_subtitles.build_cues(
                    wav_path, stt_audio_path=upload, stt_content_type="audio/mp4",
                    api_url=server.url, remote_model="demo-stt", language="fr",
                )
        self.assertEqual(len(server.requests), 1)
        sent = server.requests[0]
        self.assertEqual(sent["filename"], "visitor upload.m4a")
        self.assertEqual(sent["content_type"], "audio/mp4")
        self.assertEqual(sent["data"], upload.read_bytes())
        self.assertEqual(sent["fields"]["model"], ["demo-stt"])
        self.assertEqual(sent["fields"]["language"], ["fr"])
        self.assertEqual(len(result.cues), 2)

    def test_content_type_is_guessed_from_the_name_when_not_given(self):
        upload = self.temp_dir / "voice.mp3"
        upload.write_bytes(b"ID3 not really mp3")
        with FakeSTT(STT_REPLY) as server:
            with extract_audio_track(self.vid_path) as wav_path:
                video_subtitles.build_cues(wav_path, stt_audio_path=upload, api_url=server.url)
        self.assertEqual(server.requests[0]["filename"], "voice.mp3")
        self.assertEqual(server.requests[0]["content_type"], "audio/mpeg")

    def test_unknown_extension_is_sent_as_octet_stream(self):
        upload = self.temp_dir / "voice.unknownaudio"
        upload.write_bytes(b"\x00\x01")
        real_stream = httpx.Client.stream
        with mock.patch.object(httpx.Client, "stream", autospec=True, side_effect=real_stream) as fake_post:
            with FakeSTT(STT_REPLY) as server:
                with extract_audio_track(self.vid_path) as wav_path:
                    video_subtitles.build_cues(wav_path, stt_audio_path=upload, api_url=server.url)
        self.assertEqual(server.requests[0]["content_type"], "application/octet-stream")
        files = fake_post.call_args[1]["files"]["file"]
        self.assertEqual(files[0], "voice.unknownaudio")
        self.assertIsNone(files[2])

    def test_stages_report_counts_and_timings(self):
        with FakeSTT(STT_REPLY) as server:
            with extract_audio_track(self.vid_path) as wav_path:
                result = video_subtitles.build_cues(wav_path, api_url=server.url)
        stages = result.stages
        self.assertEqual(stages["transcribed"]["segments"], 2)
        self.assertEqual(stages["transcribed"]["words"], 4)
        self.assertEqual(stages["gap_fill"]["segments_added"], 0)
        self.assertIsInstance(stages["speech_regions"]["found"], int)
        self.assertEqual(stages["line_rules"]["segments_in"], 2)
        self.assertEqual(stages["line_rules"]["cues_out"], 2)
        self.assertEqual(stages["line_rules"]["cues_in"], 2)
        self.assertEqual(stages["repetition_guard"]["runs"], 0)
        self.assertEqual(stages["repetition_guard"]["longest"], 0)
        for name, stage in stages.items():
            with self.subTest(stage=name):
                self.assertGreaterEqual(stage["seconds"], 0.0)
        # Counts and timings only: no transcript text in the stages
        self.assertNotIn("Bonjour", json.dumps(stages))

    def test_stages_without_voice_detection_and_with_a_loop(self):
        reply = {"duration": 4.0, "segments": [
            {"start": float(i), "end": i + 0.5, "text": " Again."} for i in range(4)
        ]}
        with FakeSTT(reply) as server:
            with extract_audio_track(self.vid_path) as wav_path:
                with self.assertLogs("video_subtitles", level="WARNING"):
                    result = video_subtitles.build_cues(wav_path, api_url=server.url, vad_filter=False)
        self.assertIsNone(result.stages["speech_regions"]["found"])
        self.assertEqual(result.stages["transcribed"]["words"], 0)
        self.assertEqual(result.stages["repetition_guard"], {
            "runs": 1, "longest": 4, "seconds": result.stages["repetition_guard"]["seconds"],
        })

    def test_local_model_transcribes_the_stt_audio(self):
        upload = self.temp_dir / "voice.ogg"
        upload.write_bytes(b"OggS")
        info = SimpleNamespace(duration=1.0, language="en", language_probability=0.8)
        segment = SimpleNamespace(start=0.0, end=0.5, text=" Hello", words=None)
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (iter([segment]), info)
        with extract_audio_track(self.vid_path) as wav_path:
            result = video_subtitles.build_cues(
                wav_path, stt_audio_path=upload, model=fake_model, show_progress=False
            )
        self.assertEqual(fake_model.transcribe.call_args[0][0], str(upload))
        self.assertEqual(result.language, "en")
        self.assertEqual(result.language_probability, 0.8)
        self.assertEqual([c.text for c in result.cues], ["Hello"])

    def test_requires_model_or_api(self):
        with self.assertRaises(ValueError):
            video_subtitles.build_cues(self.temp_dir / "audio.wav")


class TestRemoteInferenceContentType(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_content_type_"))
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)

    def test_default_is_audio_wav_and_explicit_type_is_sent(self):
        wav = self.temp_dir / "audio.wav"
        wav.write_bytes(b"RIFF")
        flac = self.temp_dir / "audio.flac"
        flac.write_bytes(b"fLaC")
        resp = remote_http_response(payload={})
        with mock.patch.object(
            httpx.Client, "stream", autospec=True, return_value=contextlib.nullcontext(resp)
        ) as fake_post:
            request_remote_inference("http://host:1", wav)
            self.assertEqual(fake_post.call_args[1]["files"]["file"][0], "audio.wav")
            self.assertEqual(fake_post.call_args[1]["files"]["file"][2], "audio/wav")
            resp = remote_http_response(payload={})
            fake_post.return_value = contextlib.nullcontext(resp)
            request_remote_inference("http://host:1", flac, content_type="audio/flac")
            self.assertEqual(fake_post.call_args[1]["files"]["file"][0], "audio.flac")
            self.assertEqual(fake_post.call_args[1]["files"]["file"][2], "audio/flac")


def source_srt(texts, step=2.0):
    """An SRT file body with one cue per text, step seconds apart (third-party layout, CRLF)."""
    blocks = [
        f"{i}\r\n{format_timestamp((i - 1) * step)} --> {format_timestamp((i - 1) * step + 1.5)}\r\n{text}\r\n"
        for i, text in enumerate(texts, start=1)
    ]
    return "\r\n".join(blocks)


KOREAN_LINES = ["안녕하세요", "어디 가세요?", "괜찮아요", "고마워요"]
SWEDISH_LINES = ["Hej där", "Vart ska du?", "Det är bra", "Tack så mycket"]


class TestFromSubs(unittest.TestCase):
    """Epic 09 T3: --from-subs translates existing sidecar subtitles and never transcribes."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_fromsubs_"))
        self.addCleanup(shutil.rmtree, self.temp_dir, True)
        self.video = self.temp_dir / "ep.mkv"
        self.video.write_bytes(b"video")
        # What the mocked probe_subtitle_streams returns (an exception is raised); None runs the real ffprobe
        self.tracks = []

    def write(self, name, texts=None, content=None, folder=None):
        path = (folder or self.temp_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if content is not None else source_srt(texts or SWEDISH_LINES), encoding="utf-8")
        return path

    def run_main(self, extra=(), audio_tag="kor", target="en", from_subs="auto", input_path=None, load=None):
        streams = [{"index": 1, "tags": {"language": audio_tag}}] if audio_tag else []
        argv = [str(input_path or self.video)]
        if from_subs is not None:
            argv += ["--from-subs", from_subs]
        if target is not None:
            argv += ["--translate-to", target]
        argv += ["--llm-url", "http://llm", "--llm-model", "m", *extra]
        if self.tracks is None:
            tracks = contextlib.nullcontext()
        elif isinstance(self.tracks, Exception):
            tracks = mock.patch.object(video_subtitles, "probe_subtitle_streams", side_effect=self.tracks)
        else:
            tracks = mock.patch.object(video_subtitles, "probe_subtitle_streams", return_value=self.tracks)
        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), tracks, \
                mock.patch.object(video_subtitles, "probe_audio_streams", return_value=streams), \
                mock.patch.object(video_subtitles, "embedded_tracks_in_language", return_value=[]), \
                mock.patch.object(video_subtitles, "check_llm_api", return_value=True), \
                mock.patch.object(video_subtitles, "check_remote_api_health", return_value=True) as health, \
                mock.patch.object(
                    video_subtitles, "load_whisper_model", side_effect=load,
                    return_value=(object(), "cpu", "int8"),
                ) as load, \
                mock.patch.object(video_subtitles, "transcribe_video_file") as transcribe, \
                mock.patch.object(video_subtitles, "request_llm_json", side_effect=echo_reply()) as llm, \
                self.assertLogs(video_subtitles.logger, level="INFO") as logs:
            code = main(argv)
        self.mocks = SimpleNamespace(health=health, load=load, transcribe=transcribe, llm=llm)
        return code, "\n".join(logs.output)

    def translated_sources(self):
        """The source texts the fake LLM was asked to translate, in call order."""
        return [c["text"] for call in self.mocks.llm.call_args_list for c in call.kwargs["payload"]["cues"]]

    def test_spoken_language_file_is_used_first_with_no_warning(self):
        ko = self.write("ep.ko.srt", KOREAN_LINES)
        self.write("ep.sv.srt", SWEDISH_LINES)
        code, logs = self.run_main(["--skip-lang-check"])
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), KOREAN_LINES)
        self.assertNotIn("a translation of a translation", logs)
        self.assertNotIn("may be a translation", logs)
        self.assertIn(str(ko.name), logs)
        self.assertTrue((self.temp_dir / "ep.en.srt").exists())

    def test_other_language_file_warns_translation_of_a_translation(self):
        sv = self.write("ep.sv.srt", SWEDISH_LINES)
        code, logs = self.run_main(["--skip-lang-check"])
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)
        self.assertIn(
            f"WARNING:video_subtitles:no \"ko\" subtitles; translating from \"sv\" subtitles '{sv}' "
            "(a translation of a translation can lose meaning)",
            logs,
        )

    def test_unknown_spoken_language_warns_it_may_be_a_translation(self):
        sv = self.write("ep.swe.srt", SWEDISH_LINES)
        # --api-url alone: no local model for the 30 s probe, so the spoken language stays unknown
        code, logs = self.run_main(["--skip-lang-check", "--api-url", "http://whisper"], audio_tag=None)
        self.assertEqual(code, 0, logs)
        self.assertIn(
            f"WARNING:video_subtitles:spoken language unknown; translating from \"sv\" subtitles '{sv}', "
            "which may be a translation",
            logs,
        )
        self.mocks.health.assert_not_called()
        self.mocks.transcribe.assert_not_called()

    def run_with_probe(self, extra=(), detect=None, input_path=None, load=None):
        """No audio tag: the 30 s probe decides, with audio extraction and detection mocked."""
        wav = contextlib.nullcontext(self.temp_dir / "probe.wav")
        with mock.patch.object(video_subtitles, "extract_audio_track", return_value=wav), \
                mock.patch.object(video_subtitles, "detect_spoken_language", side_effect=detect) as detected:
            code, logs = self.run_main(
                ["--skip-lang-check", *extra], audio_tag=None, input_path=input_path, load=load
            )
        return code, logs, detected

    def make_batch(self):
        self.video.unlink()
        videos = [self.temp_dir / "one.mkv", self.temp_dir / "two.mkv"]
        for video in videos:
            video.write_bytes(b"video")
            self.write(f"{video.stem}.sv.srt", SWEDISH_LINES)
        return videos

    def test_probe_loads_the_local_model_once_for_the_batch(self):
        self.make_batch()
        code, logs, detected = self.run_with_probe(detect=lambda model, wav: "sv", input_path=self.temp_dir)
        self.assertEqual(code, 0, logs)
        self.assertEqual(detected.call_count, 2)
        self.mocks.load.assert_called_once()
        self.mocks.transcribe.assert_not_called()
        self.assertIn("spoken language: sv (from detected)", logs)
        self.assertNotIn("may be a translation", logs)

    def test_failed_model_load_is_tried_once_and_the_language_stays_unknown(self):
        self.make_batch()
        code, logs, detected = self.run_with_probe(
            detect=lambda model, wav: "sv", input_path=self.temp_dir, load=RuntimeError("no model")
        )
        self.assertEqual(code, 0, logs)
        self.mocks.load.assert_called_once()
        detected.assert_not_called()
        self.assertEqual(logs.count("spoken language unknown; translating from"), 2)

    def test_engines_config_probe_uses_its_local_default_engine_only(self):
        self.write("ep.sv.srt", SWEDISH_LINES)
        local = self.temp_dir / "local.yaml"
        local.write_text("engines:\n  w:\n    type: local\n    model: small\ndefault: [w]\n", encoding="utf-8")
        remote = self.temp_dir / "remote.yaml"
        remote.write_text("engines:\n  p:\n    type: api\n    url: http://stt/v1\ndefault: [p]\n", encoding="utf-8")
        code, logs, detected = self.run_with_probe(["--engines-file", str(local)], detect=lambda model, wav: "sv")
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.mocks.load.call_args.kwargs["model_size"], "small")
        detected.assert_called_once()
        code, logs, detected = self.run_with_probe(["--engines-file", str(remote), "--overwrite"])
        self.assertEqual(code, 0, logs)
        detected.assert_not_called()
        self.mocks.load.assert_not_called()
        self.mocks.health.assert_not_called()
        self.assertIn("spoken language unknown; translating from", logs)

    def test_language_list_order_wins_when_no_spoken_language_file(self):
        self.write("ep.sv.srt", SWEDISH_LINES)
        self.write("ep.da.srt", ["Hej med dig", "Hvor skal du hen?", "Det er godt", "Mange tak"])
        code, logs = self.run_main(["--skip-lang-check"], from_subs="da,sv")
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources()[0], "Hej med dig")
        self.assertIn('translating from "da" subtitles', logs)

    def test_language_list_without_the_spoken_language_skips_its_subtitles(self):
        # Spoken "ko" (audio tag) is not in the list: only the listed languages, in list order
        self.write("ep.ko.srt", KOREAN_LINES)
        sv = self.write("ep.sv.srt", SWEDISH_LINES)
        code, logs = self.run_main(["--skip-lang-check"], from_subs="sv")
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)
        # The Korean file exists and was left out on purpose: the warning must not say there is none
        self.assertIn(
            f"WARNING:video_subtitles:the spoken language \"ko\" is not in the --from-subs list; "
            f"translating from \"sv\" subtitles '{sv}' (a translation of a translation can lose meaning)",
            logs,
        )
        self.assertNotIn('no "ko" subtitles', logs)

    def test_language_list_with_the_spoken_language_takes_it_first(self):
        self.write("ep.ko.srt", KOREAN_LINES)
        self.write("ep.sv.srt", SWEDISH_LINES)
        code, logs = self.run_main(["--skip-lang-check"], from_subs="sv,ko")
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), KOREAN_LINES)
        self.assertNotIn("a translation of a translation", logs)

    def test_an_unparseable_sidecar_is_skipped_for_the_next_one(self):
        bad = self.write("ep.sv.srt", content="1\nHemlig rad --> 00:00:01,000\nHemlig text\n")
        self.write("ep.da.srt", ["Hej med dig", "Hvor skal du hen?", "Det er godt", "Mange tak"])
        code, logs = self.run_main(["--skip-lang-check"], from_subs="sv,da")
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources()[0], "Hej med dig")
        self.assertIn(f"WARNING:video_subtitles:Could not read '{bad.name}' (ValueError); trying the next candidate.", logs)
        self.assertNotIn("Hemlig", logs)

    def test_an_unreadable_sidecar_is_skipped_for_the_next_one(self):
        bad = self.write("ep.sv.srt", SWEDISH_LINES)
        self.write("ep.da.srt", ["Hej med dig", "Hvor skal du hen?", "Det er godt", "Mange tak"])
        real_read = video_subtitles.read_source_subtitles

        def read(path):
            if path == bad:
                raise PermissionError(13, "Permission denied", str(path))
            return real_read(path)

        with mock.patch.object(video_subtitles, "read_source_subtitles", side_effect=read):
            code, logs = self.run_main(["--skip-lang-check"], from_subs="sv,da")
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources()[0], "Hej med dig")
        self.assertIn(f"Could not read '{bad.name}' (PermissionError); trying the next candidate.", logs)

    def test_auto_takes_other_languages_in_name_order(self):
        self.write("ep.sv.srt", SWEDISH_LINES)
        self.write("ep.da.srt", ["Hej med dig", "Hvor skal du hen?", "Det er godt", "Mange tak"])
        code, logs = self.run_main(["--skip-lang-check"])
        self.assertEqual(code, 0, logs)
        self.assertIn('translating from "da" subtitles', logs)

    def test_target_language_file_is_refused_by_the_existing_guard(self):
        self.write("ep.sv.srt", SWEDISH_LINES)
        self.write("ep.en.srt", ["Hello"])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code, _ = self.run_main(["--skip-lang-check"])
        self.assertEqual(code, video_subtitles.EXIT_SUBTITLES_EXIST)
        self.assertIn(
            video_subtitles.existing_subtitles_message("the spoken language", self.temp_dir / "ep.en.srt"),
            out.getvalue(),
        )
        self.mocks.llm.assert_not_called()

    def test_output_keeps_source_timecodes_and_source_is_untouched(self):
        sv = self.write("ep.sv.srt", SWEDISH_LINES)
        before = sv.read_bytes()
        code, logs = self.run_main(["--skip-lang-check", "--language", "sv"])
        self.assertEqual(code, 0, logs)
        self.assertEqual(sv.read_bytes(), before)
        source = video_subtitles.read_source_subtitles(sv)
        target = video_subtitles.parse_subtitle_file(self.temp_dir / "ep.en.srt")
        self.assertEqual(len(target), len(source))
        self.assertEqual([(c.start, c.end) for c in target], [(c.start, c.end) for c in source])
        self.assertEqual(sorted(p.name for p in self.temp_dir.iterdir()), ["ep.en.srt", "ep.mkv", "ep.sv.srt"])

    def test_no_model_or_transcriber_when_language_is_known(self):
        self.write("ep.ko.srt", KOREAN_LINES)
        for extra, tag in ((["--language", "ko"], None), ([], "kor")):
            with self.subTest(extra=extra):
                code, logs = self.run_main(["--skip-lang-check", "--overwrite", *extra], audio_tag=tag)
                self.assertEqual(code, 0, logs)
                self.mocks.load.assert_not_called()
                self.mocks.transcribe.assert_not_called()
                self.mocks.health.assert_not_called()

    def test_server_is_never_contacted_with_api_url(self):
        self.write("ep.ko.srt", KOREAN_LINES)
        code, logs = self.run_main(["--skip-lang-check", "--api-url", "http://whisper"])
        self.assertEqual(code, 0, logs)
        self.mocks.health.assert_not_called()
        self.mocks.transcribe.assert_not_called()

    def test_vtt_source_works(self):
        self.write("ep.sv.vtt", content=(
            "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\n<i>Hej där</i>\n\n00:00:03.000 --> 00:00:04.000\nTack\n"
        ))
        code, logs = self.run_main(["--skip-lang-check"])
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), ["Hej där", "Tack"])
        target = video_subtitles.parse_subtitle_file(self.temp_dir / "ep.en.srt")
        self.assertEqual([(c.start, c.end) for c in target], [(1.0, 2.5), (3.0, 4.0)])

    def test_srt_is_preferred_to_vtt_and_video_folder_to_output_dir(self):
        out_dir = self.temp_dir / "out"
        self.write("ep.sv.vtt", content="WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nfrom vtt\n")
        self.write("ep.sv.srt", ["from out dir"], folder=out_dir)
        self.write("ep.sv.srt", ["from video folder"])
        code, logs = self.run_main(["--skip-lang-check", "--output-dir", str(out_dir)])
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), ["from video folder"])
        self.assertTrue((out_dir / "ep.en.srt").exists())

    def test_output_dir_is_searched_when_the_video_folder_has_none(self):
        out_dir = self.temp_dir / "out"
        self.write("ep.sv.srt", ["from out dir"], folder=out_dir)
        code, logs = self.run_main(["--skip-lang-check", "--output-dir", str(out_dir)])
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), ["from out dir"])

    def test_untagged_and_unmapped_files_are_not_used(self):
        self.write("ep.srt", SWEDISH_LINES)
        self.write("ep.xx.srt", SWEDISH_LINES)
        code, logs = self.run_main(["--skip-lang-check"])
        self.assertEqual(code, 1)
        self.assertIn("'ep.srt' has no language tag; not used as a source", logs)
        self.assertIn("'ep.xx.srt': tag 'xx' is not a known language; not used as a source", logs)
        self.mocks.transcribe.assert_not_called()

    def test_target_language_file_is_never_a_source_with_overwrite(self):
        # --overwrite skips 06's guard, so the target-language file must be left out here too
        self.write("ep.en.srt", ["Hello", "Where are you going?"])
        code, logs = self.run_main(["--skip-lang-check", "--overwrite"])
        self.assertEqual(code, 1)
        self.assertIn(f"no usable subtitles for {self.video}: looked for ko in {self.temp_dir}", logs)
        self.mocks.llm.assert_not_called()
        self.mocks.transcribe.assert_not_called()

    def test_upper_case_extensions_are_found(self):
        for name, content in (("ep.sv.SRT", source_srt(SWEDISH_LINES)),
                              ("ep.sv.VTT", "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHej där\n")):
            with self.subTest(name=name):
                source = self.write(name, content=content)
                code, logs = self.run_main(["--skip-lang-check", "--overwrite"])
                self.assertEqual(code, 0, logs)
                self.assertEqual(self.translated_sources()[0], "Hej där")
                self.assertIn(f"'{source}'", logs)
                source.unlink()

    def test_source_with_no_cue_text_is_skipped_for_the_next_candidate(self):
        self.write("ep.da.srt", ["Hej med dig", "Mange tak"])
        for name, content in (("ep.sv.srt", ""), ("ep.sv.vtt", "WEBVTT\n\n")):
            with self.subTest(name=name):
                empty = self.write(name, content=content)
                code, logs = self.run_main(["--skip-lang-check", "--overwrite"], from_subs="sv,da")
                self.assertEqual(code, 0, logs)
                self.assertIn(f"'{empty.name}' has no subtitle text; not used as a source.", logs)
                self.assertEqual(self.translated_sources(), ["Hej med dig", "Mange tak"])
                empty.unlink()

    def test_only_empty_sources_fail_with_no_usable_subtitles(self):
        self.write("ep.sv.srt", content="1\r\n00:00:01,000 --> 00:00:02,000\r\n<i></i>\r\n")
        code, logs = self.run_main(["--skip-lang-check"])
        self.assertEqual(code, 1)
        self.assertIn(f"no usable subtitles for {self.video}: looked for ko, sv in {self.temp_dir}", logs)
        self.mocks.llm.assert_not_called()
        self.assertFalse((self.temp_dir / "ep.en.srt").exists())

    def test_looping_source_stops_at_the_loop_gate(self):
        self.write("ep.sv.srt", ["Hej"] + ["Vi ses"] * 12 + ["Tack"])
        code, logs = self.run_main(["--skip-lang-check"])
        self.assertEqual(code, 1)
        self.assertIn("cues 2-13", logs)
        self.mocks.llm.assert_not_called()
        self.assertFalse((self.temp_dir / "ep.en.srt").exists())

    def test_wrong_language_source_stops_at_the_language_check(self):
        # A file tagged Spanish that is 30% English: the expected language is the file's language
        shutil.copy(LANG_GATE_FIXTURES / "es_30pct_english.srt", self.temp_dir / "ep.es.srt")
        code, logs = self.run_main([], audio_tag="spa")
        self.assertEqual(code, 1)
        self.assertIn("9 of 30", logs)
        self.mocks.llm.assert_not_called()
        self.assertFalse((self.temp_dir / "ep.en.srt").exists())

    def test_skip_lang_check_still_turns_the_check_off(self):
        shutil.copy(LANG_GATE_FIXTURES / "es_30pct_english.srt", self.temp_dir / "ep.es.srt")
        with mock.patch.object(video_subtitles, "detect_language_drift") as drift:
            code, logs = self.run_main(["--skip-lang-check"], audio_tag="spa")
        self.assertEqual(code, 0, logs)
        drift.assert_not_called()

    def test_no_candidate_fails_that_video_and_the_batch_goes_on(self):
        (self.temp_dir / "a").mkdir()
        (self.temp_dir / "b").mkdir()
        self.video.unlink()
        (self.temp_dir / "a" / "one.mkv").write_bytes(b"video")
        (self.temp_dir / "b" / "two.mkv").write_bytes(b"video")
        self.write("two.sv.srt", SWEDISH_LINES, folder=self.temp_dir / "b")
        code, logs = self.run_main(["--skip-lang-check"], from_subs="da,sv", input_path=self.temp_dir)
        self.assertEqual(code, 1)
        self.assertIn(
            f"no usable subtitles for {self.temp_dir / 'a' / 'one.mkv'}: looked for da, sv in "
            f"{self.temp_dir / 'a'}",
            logs,
        )
        self.assertTrue((self.temp_dir / "b" / "two.en.srt").exists())
        self.assertFalse((self.temp_dir / "a" / "one.en.srt").exists())
        self.mocks.transcribe.assert_not_called()
        self.mocks.load.assert_not_called()

    def test_no_usable_subtitles_message(self):
        self.assertEqual(
            video_subtitles.no_usable_subtitles_message(Path("/v/ep.mkv"), [], [Path("/v"), Path("/o")]),
            "no usable subtitles for /v/ep.mkv: looked for any language in /v, /o",
        )

    def test_each_usage_error_exits_2(self):
        cases = {
            "without --translate-to": (["--from-subs", "auto"], False),
            "--repair-only": (["--from-subs", "auto", "--translate-to", "en", "--language", "ko", "--repair-only"], True),
            "--task translate": (["--from-subs", "auto", "--translate-to", "en", "--task", "translate"], True),
            "unknown language": (["--from-subs", "sv,klingon", "--translate-to", "en"], True),
            "empty item": (["--from-subs", "sv,", "--translate-to", "en"], True),
            "empty value": (["--from-subs", "", "--translate-to", "en"], True),
        }
        for name, (flags, llm) in cases.items():
            with self.subTest(name), mock.patch("sys.stderr", new_callable=io.StringIO) as err, \
                    mock.patch.object(video_subtitles, "ensure_ffmpeg") as ffmpeg:
                argv = [str(self.video), *flags] + (["--llm-url", "http://llm", "--llm-model", "m"] if llm else [])
                with self.assertRaises(SystemExit) as raised:
                    main(argv)
            self.assertEqual(raised.exception.code, 2, err.getvalue())
            self.assertIn("--from-subs", err.getvalue())
            ffmpeg.assert_not_called()

    def test_value_is_normalised(self):
        self.write("ep.sv.srt", SWEDISH_LINES)
        code, logs = self.run_main(["--skip-lang-check"], from_subs="Swedish")
        self.assertEqual(code, 0, logs)

    def test_check_refuses_from_subs(self):
        srt = self.write("ep.en.srt", ["Hello"])
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit) as raised:
            main([str(srt), "--check", "--from-subs", "auto"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("cannot be combined with --from-subs", err.getvalue())

    def test_flag_is_in_help(self):
        self.assertIn("--from-subs", build_parser().format_help())

    # Epic 09 T4: embedded text tracks are candidates after the sidecars of their language

    def track(self, index, lang, codec="subrip", title=None):
        tags = {"language": lang} if lang else {}
        if title:
            tags["title"] = title
        return {"index": index, "codec_name": codec, "tags": tags}

    def fake_ffmpeg(self, texts=SWEDISH_LINES, returncode=0, timeout=False, content=None):
        """A stand-in for subprocess.run that writes texts (or content) as SRT to the output path (the last argument)."""
        calls = []

        def run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            Path(cmd[-1]).write_text(source_srt(texts) if content is None else content, encoding="utf-8")
            if timeout:
                raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
            return subprocess.CompletedProcess(cmd, returncode, "", "Invalid data" if returncode else "")
        return run, calls

    def run_with_tracks(self, run, extra=(), **kwargs):
        """run_main with ffmpeg replaced by run, and temp files kept in their own folder."""
        self.temp_files = self.temp_dir / "tmp"
        self.temp_files.mkdir(exist_ok=True)
        with mock.patch.object(tempfile, "tempdir", str(self.temp_files)), \
                mock.patch.object(video_subtitles.subprocess, "run", side_effect=run):
            return self.run_main(["--skip-lang-check", *extra], **kwargs)

    def test_text_track_is_used_with_the_translation_of_a_translation_warning(self):
        self.tracks = [self.track(2, "swe")]
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)
        self.assertIn(
            "WARNING:video_subtitles:no \"ko\" subtitles; translating from \"sv\" subtitles 'track #1 (counting subtitle streams from 1; ffprobe stream index 2)' "
            "(a translation of a translation can lose meaning)",
            logs,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(self.temp_files.iterdir()), [])

    def test_track_messages_name_the_track_number_and_the_stream_index(self):
        # Epic 17 T2: the second subtitle stream, at ffprobe index 4, is track #2 with index 4
        self.tracks = [self.track(2, "kor", "hdmv_pgs_subtitle"), self.track(4, "swe")]
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertIn(
            "no \"ko\" subtitles; translating from \"sv\" subtitles "
            "'track #2 (counting subtitle streams from 1; ffprobe stream index 4)'",
            logs,
        )
        self.assertIn(
            "Translating from existing subtitles: track #2 (counting subtitle streams from 1; "
            "ffprobe stream index 4) of 'ep.mkv' (no transcription).",
            logs,
        )
        self.assertIn(["-map", "0:4"], [calls[0][0][i:i + 2] for i in range(len(calls[0][0]))])

    def test_extraction_timeout_is_the_named_constant(self):
        self.assertEqual(video_subtitles.SUBTITLE_EXTRACT_TIMEOUT, 600)
        default = inspect.signature(video_subtitles.extract_subtitle_track).parameters["timeout"].default
        self.assertIs(default, video_subtitles.SUBTITLE_EXTRACT_TIMEOUT)
        self.assertNotRegex(inspect.getsource(video_subtitles.extract_subtitle_track), r"\b600\b")
        self.tracks = [self.track(2, "swe")]
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertEqual(calls[0][1]["timeout"], video_subtitles.SUBTITLE_EXTRACT_TIMEOUT)

    def test_extraction_command_is_an_argument_list_on_the_resolved_path(self):
        self.tracks = [self.track(3, "swe", "ass")]
        run, calls = self.fake_ffmpeg()
        relative = Path(os.path.relpath(self.video))
        code, logs = self.run_with_tracks(run, input_path=relative)
        self.assertEqual(code, 0, logs)
        (cmd, kwargs), = calls
        self.assertIsInstance(cmd, list)
        self.assertEqual(cmd[0], "ffmpeg")
        self.assertIn(str(self.video.resolve()), cmd)
        self.assertIn(["-map", "0:3"], [cmd[i:i + 2] for i in range(len(cmd))])
        self.assertTrue(cmd[-1].endswith(".srt"))
        self.assertNotIn("shell", kwargs)
        self.assertGreater(kwargs["timeout"], 0)

    def test_sidecar_in_the_same_language_as_a_track_is_used_first(self):
        self.tracks = [self.track(2, "swe")]
        sv = self.write("ep.sv.srt", ["from sidecar"])
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), ["from sidecar"])
        self.assertIn(f"'{sv}'", logs)
        self.assertEqual(calls, [])

    def test_auto_tries_track_languages_after_every_sidecar(self):
        self.tracks = [self.track(2, "swe")]
        self.write("ep.da.srt", ["Hej med dig", "Mange tak"])
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), ["Hej med dig", "Mange tak"])
        self.assertEqual(calls, [])

    def test_language_list_takes_a_track_before_a_later_sidecar(self):
        self.tracks = [self.track(2, "swe")]
        self.write("ep.da.srt", ["Hej med dig", "Mange tak"])
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run, from_subs="sv,da")
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)

    def test_spoken_language_track_is_used_with_no_warning(self):
        # Matched by its title, as 06's guard does it; tracks in track order
        self.tracks = [self.track(2, "swe"), self.track(3, None, title="Korean")]
        run, calls = self.fake_ffmpeg(KOREAN_LINES)
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), KOREAN_LINES)
        self.assertNotIn("a translation of a translation", logs)
        self.assertIn(["-map", "0:3"], [calls[0][0][i:i + 2] for i in range(len(calls[0][0]))])

    def test_image_track_is_skipped_with_the_exact_line(self):
        self.tracks = [self.track(2, "kor", "hdmv_pgs_subtitle"), self.track(3, "swe")]
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertIn(
            'INFO:video_subtitles:the "ko" subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2) is an image track (hdmv_pgs_subtitle); '
            "it cannot be translated as text",
            logs,
        )
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)
        self.assertEqual(len(calls), 1)

    def test_only_image_tracks_fail_with_no_usable_subtitles(self):
        self.tracks = [self.track(2, "kor", "dvd_subtitle"), self.track(3, "swe", "dvb_subtitle")]
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run, from_subs="sv,ko")
        self.assertEqual(code, 1)
        self.assertIn('the "ko" subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2) is an image track (dvd_subtitle)', logs)
        self.assertIn('the "sv" subtitle track #2 (counting subtitle streams from 1; ffprobe stream index 3) is an image track (dvb_subtitle)', logs)
        self.assertIn(f"no usable subtitles for {self.video}: looked for ko, sv in {self.temp_dir}", logs)
        self.assertEqual(calls, [])
        self.mocks.llm.assert_not_called()
        self.mocks.transcribe.assert_not_called()

    def test_auto_does_not_add_languages_that_have_only_image_tracks(self):
        self.tracks = [self.track(2, "swe", "hdmv_pgs_subtitle")]
        code, logs = self.run_with_tracks(self.fake_ffmpeg()[0])
        self.assertEqual(code, 1)
        self.assertIn(f"looked for ko in {self.temp_dir}", logs)

    def test_untagged_tracks_are_not_used(self):
        self.tracks = [self.track(2, None), self.track(3, "und")]
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 1)
        self.assertIn("untagged subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2); not used as a source", logs)
        self.assertIn("untagged subtitle track #2 (counting subtitle streams from 1; ffprobe stream index 3); not used as a source", logs)
        self.assertEqual(calls, [])

    def test_track_with_an_unknown_codec_is_not_extracted(self):
        self.tracks = [self.track(2, "swe", "eia_608"), self.track(3, "swe")]
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertIn('the "sv" subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2) has codec eia_608, which is not a text subtitle codec', logs)
        self.assertEqual(len(calls), 1)

    def test_track_with_no_stream_index_is_not_extracted(self):
        no_index = self.track(2, "swe")
        del no_index["index"]
        self.tracks = [no_index, self.track(3, "swe")]
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertIn('the "sv" subtitle track #1 (counting subtitle streams from 1; no ffprobe stream index); not used as a source.', logs)
        self.assertEqual(len(calls), 1)
        self.assertIn(["-map", "0:3"], [calls[0][0][i:i + 2] for i in range(len(calls[0][0]))])

    def test_target_language_track_is_never_a_source(self):
        self.tracks = [self.track(2, "eng")]
        for from_subs in ("auto", "en"):
            with self.subTest(from_subs=from_subs):
                run, calls = self.fake_ffmpeg(["Hello", "Where are you going?"])
                code, logs = self.run_with_tracks(run, from_subs=from_subs)
                self.assertEqual(code, 1)
                # auto still takes the spoken language; a list without it takes only the listed ones
                looked_for = "ko" if from_subs == "auto" else "any language"
                self.assertIn(f"no usable subtitles for {self.video}: looked for {looked_for} in {self.temp_dir}", logs)
                self.assertEqual(calls, [])
                self.mocks.llm.assert_not_called()
                self.assertFalse((self.temp_dir / "ep.en.srt").exists())

    def test_target_language_track_is_skipped_for_the_next_track(self):
        self.tracks = [self.track(2, "eng"), self.track(3, "swe")]
        run, calls = self.fake_ffmpeg()
        code, logs = self.run_with_tracks(run)
        self.assertEqual(code, 0, logs)
        self.assertEqual(len(calls), 1)
        self.assertIn(["-map", "0:3"], [calls[0][0][i:i + 2] for i in range(len(calls[0][0]))])
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)

    def test_unreadable_extracted_track_warns_and_tries_the_next_candidate(self):
        self.tracks = [self.track(2, "kor"), self.track(3, "swe")]
        bad = self.fake_ffmpeg(content="1\n00:00:01,000 --> bad \nHej\n")[0]
        ok = self.fake_ffmpeg()[0]
        runs = iter([bad, ok])
        code, logs = self.run_with_tracks(lambda cmd, **kwargs: next(runs)(cmd, **kwargs))
        self.assertEqual(code, 0, logs)
        self.assertIn("WARNING:video_subtitles:Could not extract the \"ko\" subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2) from 'ep.mkv' (", logs)
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)
        self.assertEqual(list(self.temp_files.iterdir()), [])

    def test_os_error_reading_the_extracted_track_warns_and_tries_the_next_candidate(self):
        self.tracks = [self.track(2, "kor"), self.track(3, "swe")]
        real_read = video_subtitles.read_source_subtitles
        reads = iter([OSError("disk gone"), None])

        def read(path):
            error = next(reads)
            if error:
                raise error
            return real_read(path)
        with mock.patch.object(video_subtitles, "read_source_subtitles", side_effect=read):
            code, logs = self.run_with_tracks(self.fake_ffmpeg()[0])
        self.assertEqual(code, 0, logs)
        self.assertIn("Could not extract the \"ko\" subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2) from 'ep.mkv' (", logs)
        self.assertIn("disk gone", logs)
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)
        self.assertEqual(list(self.temp_files.iterdir()), [])

    def test_failed_extraction_warns_tries_the_next_candidate_and_removes_the_temp_file(self):
        self.tracks = [self.track(2, "kor"), self.track(3, "swe")]
        failed, ok = self.fake_ffmpeg(returncode=1)[0], self.fake_ffmpeg()[0]
        runs = iter([failed, ok])
        code, logs = self.run_with_tracks(lambda cmd, **kwargs: next(runs)(cmd, **kwargs))
        self.assertEqual(code, 0, logs)
        self.assertIn(
            "WARNING:video_subtitles:Could not extract the \"ko\" subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2) from 'ep.mkv' (Invalid data); "
            "trying the next candidate.",
            logs,
        )
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)
        self.assertEqual(list(self.temp_files.iterdir()), [])

    def test_extraction_timeout_warns_and_removes_the_temp_file(self):
        self.tracks = [self.track(2, "swe")]
        code, logs = self.run_with_tracks(self.fake_ffmpeg(timeout=True)[0])
        self.assertEqual(code, 1)
        self.assertIn("ffmpeg timed out after", logs)
        self.assertIn('Could not extract the "sv" subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2)', logs)
        self.assertEqual(list(self.temp_files.iterdir()), [])

    def test_missing_ffmpeg_warns_and_removes_the_temp_file(self):
        self.tracks = [self.track(2, "swe")]
        self.write("ep.da.srt", ["Hej med dig", "Mange tak"])

        def missing(cmd, **kwargs):
            raise FileNotFoundError("ffmpeg")
        code, logs = self.run_with_tracks(missing, from_subs="sv,da")
        self.assertEqual(code, 0, logs)
        self.assertIn("ffmpeg could not run", logs)
        self.assertEqual(self.translated_sources(), ["Hej med dig", "Mange tak"])
        self.assertEqual(list(self.temp_files.iterdir()), [])

    def test_track_with_no_text_is_skipped(self):
        self.tracks = [self.track(2, "swe")]
        code, logs = self.run_with_tracks(self.fake_ffmpeg(texts=[])[0])
        self.assertEqual(code, 1)
        self.assertIn("subtitle track #1 (counting subtitle streams from 1; ffprobe stream index 2) has no subtitle text; not used as a source.", logs)
        self.assertEqual(list(self.temp_files.iterdir()), [])

    def test_failed_subtitle_probe_warns_and_tries_the_next_candidate(self):
        self.tracks = RuntimeError("ffprobe timed out after 30 s")
        self.write("ep.sv.srt", SWEDISH_LINES)
        code, logs = self.run_main(["--skip-lang-check"])
        self.assertEqual(code, 0, logs)
        self.assertIn(
            "WARNING:video_subtitles:Could not read the subtitle tracks of 'ep.mkv' (ffprobe timed out after 30 s); "
            "using subtitle files only.",
            logs,
        )
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)

    def test_probe_asks_ffprobe_for_the_codec(self):
        with mock.patch.object(video_subtitles, "_probe_streams", return_value=[]) as probe:
            video_subtitles.probe_subtitle_streams(self.video)
        self.assertEqual(probe.call_args.args[1:3], ("s", "stream=index,codec_name:stream_tags"))

    def make_video_with_track(self, path, codec):
        """A real 1 s video with a 'kor' audio track and one 'swe' subtitle track holding SWEDISH_LINES."""
        srt = self.write("track.srt", SWEDISH_LINES, folder=self.temp_dir / "fixture")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=1",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-i", str(srt),
             "-map", "0:v", "-map", "1:a", "-map", "2:0", "-c:v", "libx264", "-c:a", "aac", "-c:s", codec,
             "-metadata:s:a:0", "language=kor", "-metadata:s:s:0", "language=swe", str(path)],
            check=True,
        )
        shutil.rmtree(srt.parent)

    def assert_real_track_translated(self, video):
        self.tracks = None
        self.temp_files = self.temp_dir / "tmp"
        self.temp_files.mkdir()
        streams = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index:stream_tags",
             "-of", "json", str(video)], capture_output=True, text=True, check=True,
        ).stdout)["streams"]
        self.assertEqual(streams[0]["tags"]["language"], "kor")
        with mock.patch.object(tempfile, "tempdir", str(self.temp_files)):
            code, logs = self.run_main(["--skip-lang-check"], input_path=video)
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.translated_sources(), SWEDISH_LINES)
        self.assertIn(
            "no \"ko\" subtitles; translating from \"sv\" subtitles 'track #1 (counting subtitle streams from 1; ffprobe stream index 2)' "
            "(a translation of a translation can lose meaning)",
            logs,
        )
        source = video_subtitles.read_source_subtitles(self.write("expected.srt", SWEDISH_LINES))
        target = video_subtitles.parse_subtitle_file(video.with_name(f"{video.stem}.en.srt"))
        self.assertEqual(len(target), len(source))
        for got, want in zip(target, source):
            # The MKV muxer may shift every cue by the audio priming delay (about 23 ms)
            self.assertAlmostEqual(got.start, want.start, delta=0.05)
            self.assertAlmostEqual(got.end, want.end, delta=0.05)
        self.assertEqual(list(self.temp_files.iterdir()), [])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and ffprobe are required")
    def test_real_mkv_with_a_swe_srt_track(self):
        self.video.unlink()
        self.make_video_with_track(self.video, "srt")
        self.assert_real_track_translated(self.video)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and ffprobe are required")
    def test_real_mp4_with_a_mov_text_track(self):
        self.video.unlink()
        video = self.temp_dir / "ep.mp4"
        self.make_video_with_track(video, "mov_text")
        self.assert_real_track_translated(video)


if __name__ == "__main__":
    unittest.main()
