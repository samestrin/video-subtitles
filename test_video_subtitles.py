"""
test_video_subtitles.py - Unit and Integration Tests for video_subtitles.py
Uses Python standard library unittest.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import httpx
from types import SimpleNamespace
import unittest
from unittest import mock

import video_subtitles
from video_subtitles import (
    SubtitleCue,
    WordTiming,
    can_fit_in_cue,
    cap_cue_durations,
    detect_repeated_cue_runs,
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
        resp = SimpleNamespace(status_code=200, json=lambda: {"segments": []})
        with mock.patch.object(httpx, "post", return_value=resp) as fake_post:
            self.assertEqual(
                request_remote_inference("http://host:1", self.wav_path, language="fr"),
                {"segments": []},
            )
        url = fake_post.call_args[0][0]
        data = fake_post.call_args[1]["data"]
        self.assertEqual(url, "http://host:1/v1/audio/transcriptions")
        self.assertEqual(data["language"], "fr")
        self.assertEqual(data["timestamp_granularities[]"], ["segment", "word"])
        self.assertIsNone(fake_post.call_args[1]["headers"])

    def test_api_key_is_sent_as_bearer_token(self):
        resp = SimpleNamespace(status_code=200, json=lambda: {})
        with mock.patch.object(httpx, "post", return_value=resp) as fake_post:
            request_remote_inference("http://host:1", self.wav_path, api_key="secret")
        self.assertEqual(fake_post.call_args[1]["headers"], {"Authorization": "Bearer secret"})

        ok = SimpleNamespace(status_code=200)
        with mock.patch.object(httpx, "get", return_value=ok) as fake_get:
            check_remote_api_health("http://host:1", api_key="secret")
        self.assertEqual(fake_get.call_args[1]["headers"], {"Authorization": "Bearer secret"})

    def test_translation_request(self):
        resp = SimpleNamespace(status_code=200, json=lambda: {})
        with mock.patch.object(httpx, "post", return_value=resp) as fake_post:
            request_remote_inference("http://host:1", self.wav_path, task="translate")
        self.assertEqual(fake_post.call_args[0][0], "http://host:1/v1/audio/translations")
        self.assertNotIn("timestamp_granularities[]", fake_post.call_args[1]["data"])

    def test_request_errors(self):
        for error in (
            httpx.ReadTimeout("slow"),
            httpx.ConnectError("down"),
        ):
            with self.subTest(error=type(error).__name__):
                with mock.patch.object(httpx, "post", side_effect=error):
                    with self.assertRaises(RuntimeError):
                        request_remote_inference("http://host:1", self.wav_path)

        resp = SimpleNamespace(status_code=500, text="server error")
        with mock.patch.object(httpx, "post", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "500"):
                request_remote_inference("http://host:1", self.wav_path)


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
        self.assertEqual(main([str(self.temp_dir / "missing.mp4")]), 1)

    def test_no_videos_found(self):
        empty_dir = self.temp_dir / "empty"
        empty_dir.mkdir()
        self.assertEqual(main([str(empty_dir)]), 1)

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
        with mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")), \
                mock.patch.object(
                    video_subtitles, "transcribe_video_file", side_effect=transcribe or self.fake_result
                ) as fake_transcribe, \
                mock.patch.object(video_subtitles, "embed_subtitles_into_container", side_effect=embed) as fake_embed:
            code = main(argv)
        return code, fake_transcribe, fake_embed

    def test_embed_failure_fails_the_file(self):
        code, _, _ = self.run_main(
            [str(self.video), "--embed"], embed=RuntimeError("Failed to embed subtitles")
        )
        self.assertEqual(code, 1)
        self.assertTrue(self.srt.exists(), "Subtitles must be kept when embedding fails")

    def test_existing_outputs_are_skipped(self):
        self.srt.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.video)])
        self.assertEqual(code, 0)
        fake_transcribe.assert_not_called()
        self.assertEqual(self.srt.read_text(encoding="utf-8"), "hand edited")

    def test_overwrite_reprocesses(self):
        self.srt.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.video), "--overwrite"])
        self.assertEqual(code, 0)
        fake_transcribe.assert_called_once()
        self.assertIn("New text", self.srt.read_text(encoding="utf-8"))

    def test_partial_outputs_only_write_missing_files(self):
        self.srt.write_text("hand edited", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.video), "--output-format", "both"])
        self.assertEqual(code, 0)
        fake_transcribe.assert_called_once()
        self.assertTrue((self.temp_dir / "clip.vtt").exists())
        self.assertEqual(self.srt.read_text(encoding="utf-8"), "hand edited")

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

    def test_same_named_videos_are_both_processed(self):
        (self.temp_dir / "clip.mkv").write_text("dummy", encoding="utf-8")
        code, fake_transcribe, _ = self.run_main([str(self.temp_dir)])
        self.assertEqual(code, 0)
        self.assertEqual(fake_transcribe.call_count, 2)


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


if __name__ == "__main__":
    unittest.main()
