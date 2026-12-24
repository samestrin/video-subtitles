"""
test_subtitle_check.py - The --check engine (epic 07 T1, T2): loading, loops and timing checks, holes
where speech or music has no caption, and language drift. No model server and no network call.

Each SRT in fixtures/check/ holds one problem and must yield exactly that finding; good.srt and
fixtures/lang_gate/es_clean.srt must yield none. Most audio checks get fake speech regions and fake
music taggers; the real-clip checks use Silero and cached YAMNet weights. The language check runs
the offline detector.
"""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import unittest
from unittest import mock
import wave

import numpy as np

import video_subtitles
from test_music_spans import cached_model_path
from video_subtitles import (
    CHECK_MAX_CHARS_PER_SECOND,
    CHECK_MAX_CUE_SECONDS,
    EXIT_USAGE,
    CheckAudio,
    SubtitleCue,
    check_loops,
    check_subtitle_cues,
    find_check_subtitle_files,
    main,
    probe_media_duration,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CHECK_FIXTURES = FIXTURES / "check"

FINDING_KEYS = {"id", "check", "severity", "start", "end", "cues", "evidence"}

# fixture -> (check, severity, cue numbers) of its one finding
EXPECTED = {
    "loop.srt": ("repeated_cues", "error", list(range(3, 15))),
    "overlap.srt": ("overlap", "warn", [1, 2]),
    "long_cue.srt": ("long_cue", "warn", [2]),
    "reading_speed.srt": ("reading_speed", "warn", [2]),
    "empty_cue.srt": ("empty_cue", "warn", [2]),
}

# Speech the fake voice detector reports in speech_hole.srt: the third region has no cue
SPEECH_HOLE_SPEECH = [(0.0, 2.5), (3.0, 5.5), (6.5, 10.0), (11.0, 13.5), (14.0, 16.5)]
MUSIC_HOLE_CUE_TIMES = [(0.0, 2.5), (5.0, 9.0), (9.5, 13.5), (22.0, 26.0), (30.0, 32.5)]

# fixture -> (audio, --language, (check, severity, cue numbers, start, end)) of its one finding
AUDIO_EXPECTED = {
    "speech_hole.srt": (
        CheckAudio(duration=17.0, speech_regions=SPEECH_HOLE_SPEECH, music_spans=[]),
        None, ("speech_hole", "warn", [2, 3], 6.5, 10.0),
    ),
    # A song from 5 s to 27 s with no caption from 13.5 s to 22 s
    "music_hole.srt": (
        CheckAudio(duration=33.0, speech_regions=MUSIC_HOLE_CUE_TIMES, music_spans=[(5.0, 27.0)]),
        None, ("music_hole", "warn", [3, 4], 13.5, 22.0),
    ),
    # The language comes from the file name tag (.es)
    "language_drift.es.srt": (
        None, None, ("language_drift", "error", [4, 5, 6, 14, 15, 16, 17, 28, 29, 30], 9.0, 89.5),
    ),
}

NO_AUDIO = "skipped: no audio"
# What a bare subtitle file with no --language skips
BARE_FILE_SKIPS = {
    "past_media_end": "skipped: no media duration",
    "speech_hole": NO_AUDIO,
    "music_hole": NO_AUDIO,
    "language_drift": "skipped: language unknown",
}


def problems(findings):
    return [f for f in findings if f["severity"] in ("error", "warn")]


@contextlib.contextmanager
def no_network():
    """Fails the test on any socket use, model load, health check or model request."""
    def refuse(*args, **kwargs):
        raise AssertionError("--check must not touch the network or a model")

    with mock.patch.object(socket.socket, "connect", refuse), \
            mock.patch.object(socket, "create_connection", refuse), \
            mock.patch.object(socket, "getaddrinfo", refuse), \
            mock.patch.object(video_subtitles, "check_remote_api_health", side_effect=refuse) as health, \
            mock.patch.object(video_subtitles, "check_llm_api", side_effect=refuse) as llm_health, \
            mock.patch.object(video_subtitles, "load_whisper_model", side_effect=refuse) as load, \
            mock.patch.object(video_subtitles, "request_remote_inference", side_effect=refuse) as stt, \
            mock.patch.object(video_subtitles, "request_llm_json", side_effect=refuse) as llm:
        yield [health, llm_health, load, stt, llm]


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


class TestFixtures(unittest.TestCase):
    def test_each_fixture_yields_exactly_its_finding(self):
        for name, (check, severity, cues) in EXPECTED.items():
            with self.subTest(fixture=name):
                report = check_subtitle_cues(video_subtitles.parse_subtitle_file(CHECK_FIXTURES / name))
                self.assertEqual(len(report.findings), 1, report.findings)
                finding = report.findings[0]
                self.assertEqual(set(finding), FINDING_KEYS)
                self.assertEqual((finding["check"], finding["severity"], finding["cues"]), (check, severity, cues))
                self.assertEqual(report.skipped, BARE_FILE_SKIPS)

    def test_each_audio_and_language_fixture_yields_exactly_its_finding(self):
        for name, (audio, language, (check, severity, cues, start, end)) in AUDIO_EXPECTED.items():
            with self.subTest(fixture=name):
                path = CHECK_FIXTURES / name
                language = video_subtitles.check_file_language(path, language, None)
                report = check_subtitle_cues(
                    video_subtitles.parse_subtitle_file(path), audio=audio, language=language, path=path
                )
                self.assertEqual(len(report.findings), 1, report.findings)
                finding = report.findings[0]
                self.assertEqual(set(finding), FINDING_KEYS)
                self.assertEqual(
                    (finding["check"], finding["severity"], finding["cues"], finding["start"], finding["end"]),
                    (check, severity, cues, start, end),
                )

    def test_past_media_end_fixture_with_a_ten_second_video(self):
        cues = video_subtitles.parse_subtitle_file(CHECK_FIXTURES / "past_media_end.srt")
        report = check_subtitle_cues(cues, media_duration=10.0)
        self.assertEqual(len(report.findings), 1)
        finding = report.findings[0]
        self.assertEqual((finding["check"], finding["severity"], finding["cues"]), ("past_media_end", "error", [3]))
        self.assertEqual((finding["start"], finding["end"]), (11.0, 13.0))
        self.assertIn("00:00:10", finding["evidence"])
        self.assertNotIn("past_media_end", report.skipped)

    def test_known_good_files_yield_no_problems(self):
        for path in (CHECK_FIXTURES / "good.srt", FIXTURES / "lang_gate" / "es_clean.srt"):
            with self.subTest(path=path.name):
                cues = video_subtitles.parse_subtitle_file(path)
                self.assertEqual(problems(check_subtitle_cues(cues).findings), [])
                self.assertEqual(problems(check_subtitle_cues(cues, media_duration=cues[-1].end).findings), [])

    def test_known_good_files_with_audio_and_language_yield_none(self):
        for path, language in ((CHECK_FIXTURES / "good.srt", "en"), (FIXTURES / "lang_gate" / "es_clean.srt", "es"),
                               (FIXTURES / "lang_gate" / "es_english_lyrics.srt", "es")):
            with self.subTest(path=path.name):
                cues = video_subtitles.parse_subtitle_file(path)
                # Speech exactly where the cues are, and no music
                audio = CheckAudio(cues[-1].end, [(c.start, c.end) for c in cues], [])
                report = check_subtitle_cues(cues, cues[-1].end, audio=audio, language=language)
                self.assertEqual(report.findings, [])
                self.assertEqual(report.skipped, {})

    def test_every_fixture_is_covered(self):
        self.assertEqual(
            {p.name for p in CHECK_FIXTURES.glob("*.srt")},
            set(EXPECTED) | set(AUDIO_EXPECTED) | {"good.srt", "past_media_end.srt"},
        )

    def test_deterministic(self):
        cues = video_subtitles.parse_subtitle_file(CHECK_FIXTURES / "loop.srt")
        self.assertEqual(check_subtitle_cues(cues).findings, check_subtitle_cues(cues).findings)


class TestChecks(unittest.TestCase):
    def cue(self, index, start, end, *lines):
        return SubtitleCue(index, start, end, list(lines))

    def test_short_loop_is_a_warning_and_a_long_one_an_error(self):
        short = [self.cue(i + 1, i * 2.0, i * 2.0 + 1.5, "Again.") for i in range(3)]
        long = [self.cue(i + 1, i * 2.0, i * 2.0 + 1.5, "Again.") for i in range(video_subtitles.LOOP_GATE_MIN_RUN)]
        self.assertEqual([f["severity"] for f in check_loops(short)], ["warn"])
        self.assertEqual([f["severity"] for f in check_loops(long)], ["error"])
        self.assertEqual(check_loops(short[:2]), [])

    def test_repeated_instrumental_cues_are_not_a_loop(self):
        text = video_subtitles.INSTRUMENTAL_TEXT
        cues = [self.cue(i + 1, i * 5.0, i * 5.0 + 4.0, text) for i in range(4)]
        self.assertEqual(check_loops(cues), [])

    def test_loop_finding_record(self):
        cues = [self.cue(1, 0.0, 1.0, "Hi there.")] + [
            self.cue(i + 2, 2.0 + i, 2.5 + i, "Thank", "you.") for i in range(3)
        ]
        (finding,) = check_loops(cues)
        self.assertEqual(finding, {
            "id": "repeated_cues:2", "check": "repeated_cues", "severity": "warn",
            "start": 2.0, "end": 4.5, "cues": [2, 3, 4],
            "evidence": 'cues 2-4 repeat "Thank you."',
        })

    def test_long_cue_threshold(self):
        at_limit = [self.cue(1, 0.0, CHECK_MAX_CUE_SECONDS, "Fine.")]
        over = [self.cue(1, 0.0, CHECK_MAX_CUE_SECONDS + 0.01, "Too long.")]
        self.assertEqual(check_subtitle_cues(at_limit).findings, [])
        self.assertEqual([f["check"] for f in check_subtitle_cues(over).findings], ["long_cue"])

    def test_reading_speed_counts_newlines_as_spaces(self):
        # 20 characters with the newline read as a space, over 1 s: exactly at the limit
        at_limit = [self.cue(1, 0.0, 1.0, "abcdefghi", "klmnopqrst")]
        self.assertEqual(len("abcdefghi klmnopqrst"), CHECK_MAX_CHARS_PER_SECOND)
        self.assertEqual(check_subtitle_cues(at_limit).findings, [])
        over = [self.cue(1, 0.0, 1.0, "abcdefghij", "klmnopqrst")]
        (finding,) = check_subtitle_cues(over).findings
        self.assertEqual(finding["check"], "reading_speed")
        self.assertIn("21 characters", finding["evidence"])

    def test_reading_speed_skips_zero_duration_and_empty_cues(self):
        cues = [self.cue(1, 1.0, 1.0, "A line nobody can read in no time at all."), self.cue(2, 2.0, 2.1)]
        self.assertEqual([f["check"] for f in check_subtitle_cues(cues).findings], ["empty_cue"])

    def test_whitespace_only_cue_is_empty_not_too_fast(self):
        # The constructor strips lines; one set afterwards (as mark_lyrics does) may still be blank.
        # Its spaces over 0.1 s would read as 50 characters per second if counted as text.
        cue = self.cue(1, 0.0, 0.1)
        cue.lines = ["  ", " \t "]
        self.assertEqual([f["check"] for f in check_subtitle_cues([cue]).findings], ["empty_cue"])

    def test_overlap_with_any_earlier_cue_and_unique_ids(self):
        cues = [self.cue(1, 0.0, 6.0, "A long line."), self.cue(2, 1.0, 2.0, "Two."), self.cue(3, 3.0, 4.0, "Three.")]
        findings = check_subtitle_cues(cues).findings
        self.assertEqual([(f["id"], f["cues"]) for f in findings], [("overlap:2", [1, 2]), ("overlap:3", [1, 3])])

    def test_touching_cues_do_not_overlap(self):
        cues = [self.cue(1, 0.0, 2.0, "One."), self.cue(2, 2.0, 3.0, "Two.")]
        self.assertEqual(check_subtitle_cues(cues).findings, [])

    def test_cue_ending_a_little_past_the_end_is_a_warning(self):
        cues = [self.cue(1, 8.0, 10.8, "The end.")]
        (finding,) = check_subtitle_cues(cues, media_duration=10.0).findings
        self.assertEqual((finding["check"], finding["severity"]), ("past_media_end", "warn"))
        within_slack = [self.cue(1, 8.0, 10.0 + video_subtitles.CHECK_MEDIA_END_SLACK, "The end.")]
        self.assertEqual(check_subtitle_cues(within_slack, media_duration=10.0).findings, [])

    def test_media_skip_reason_is_kept(self):
        report = check_subtitle_cues([], media_skip="skipped: no media duration (could not read the video)")
        self.assertEqual(report.findings, [])
        self.assertEqual(report.skipped["past_media_end"], "skipped: no media duration (could not read the video)")

    def test_findings_are_sorted_by_time(self):
        cues = [
            self.cue(1, 0.0, 9.0, "Long one."),
            self.cue(2, 8.0, 9.5, "Overlaps the long one."),
            self.cue(3, 10.0, 11.0),
        ]
        findings = check_subtitle_cues(cues).findings
        self.assertEqual([f["id"] for f in findings], ["long_cue:1", "overlap:2", "empty_cue:3"])


class TestMediaDuration(unittest.TestCase):
    def test_probe_reads_format_duration(self):
        proc = subprocess.CompletedProcess([], 0, stdout="12.5\n", stderr="")
        with mock.patch.object(video_subtitles.shutil, "which", return_value="/usr/bin/ffprobe"), \
                mock.patch.object(video_subtitles.subprocess, "run", return_value=proc) as run:
            self.assertEqual(probe_media_duration(Path("clip.mp4")), 12.5)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:5], ["/usr/bin/ffprobe", "-v", "error", "-show_entries", "format=duration"])
        self.assertEqual(run.call_args.kwargs["timeout"], video_subtitles.FFPROBE_TIMEOUT)

    def test_probe_failures_give_none(self):
        cases = {
            "no ffprobe": (None, None),
            "bad output": ("/usr/bin/ffprobe", subprocess.CompletedProcess([], 0, stdout="N/A\n", stderr="")),
            "failed": ("/usr/bin/ffprobe", subprocess.CompletedProcess([], 1, stdout="3.0\n", stderr="x")),
            "zero": ("/usr/bin/ffprobe", subprocess.CompletedProcess([], 0, stdout="0\n", stderr="")),
            "timeout": ("/usr/bin/ffprobe", subprocess.TimeoutExpired("ffprobe", 30)),
        }
        for name, (which, result) in cases.items():
            with self.subTest(name), mock.patch.object(video_subtitles.shutil, "which", return_value=which):
                kwargs = {"side_effect": result} if isinstance(result, Exception) else {"return_value": result}
                with mock.patch.object(video_subtitles.subprocess, "run", **kwargs):
                    self.assertIsNone(probe_media_duration(Path("clip.mp4")))

    def test_probe_non_finite_output_is_none(self):
        # ffprobe answers "nan" for some streams and "inf" for live or broken ones; float()
        # parses all of them, so the math.isfinite guard is the only thing keeping them out
        # of the report. This test pins that guard (EST-12535).
        cases = {
            "nan": subprocess.CompletedProcess([], 0, stdout="nan\n", stderr=""),
            "inf": subprocess.CompletedProcess([], 0, stdout="inf\n", stderr=""),
            "-inf": subprocess.CompletedProcess([], 0, stdout="-inf\n", stderr=""),
        }
        for name, proc in cases.items():
            with self.subTest(name), \
                    mock.patch.object(video_subtitles.shutil, "which", return_value="/usr/bin/ffprobe"), \
                    mock.patch.object(video_subtitles.subprocess, "run", return_value=proc):
                self.assertIsNone(probe_media_duration(Path("clip.mp4")))

    def test_falls_back_to_the_extracted_wav(self):
        audio = CheckAudio(duration=8.25)
        with mock.patch.object(video_subtitles, "probe_media_duration", return_value=None):
            self.assertEqual(video_subtitles.check_media_duration(Path("clip.mp4"), audio), (8.25, None))

    def test_ffprobe_comes_first(self):
        with mock.patch.object(video_subtitles, "probe_media_duration", return_value=12.0):
            self.assertEqual(video_subtitles.check_media_duration(Path("clip.mp4"), CheckAudio(8.25)), (12.0, None))

    def test_no_duration_says_why(self):
        with mock.patch.object(video_subtitles, "probe_media_duration", return_value=None), \
                mock.patch.object(video_subtitles, "extract_audio_track", side_effect=RuntimeError("no audio")):
            audio = video_subtitles.read_check_audio(Path("clip.mp4"))
            duration, why = video_subtitles.check_media_duration(Path("clip.mp4"), audio)
        self.assertIsNone(duration)
        self.assertTrue(why.startswith("skipped: no media duration"), why)


class TestSubtitleLookup(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="test_check_lookup_"))
        self.video = self.dir / "Movie.Part.2.mkv"
        self.video.write_bytes(b"dummy")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def touch(self, name, directory=None):
        path = (directory or self.dir) / name
        path.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi.\n", encoding="utf-8")
        return path

    def test_finds_untagged_and_language_tagged_files(self):
        plain = self.touch("Movie.Part.2.srt")
        es = self.touch("Movie.Part.2.es.srt")
        en = self.touch("Movie.Part.2.en.vtt")
        self.touch("Movie.Part.2.notes.srt")  # not a language tag
        self.touch("Movie.Part.srt")  # another video's file
        self.assertEqual(find_check_subtitle_files(self.video), [plain, en, es])

    def test_prefers_srt_over_vtt_unless_a_format_is_given(self):
        srt = self.touch("Movie.Part.2.srt")
        vtt = self.touch("Movie.Part.2.vtt")
        self.assertEqual(find_check_subtitle_files(self.video), [srt])
        self.assertEqual(find_check_subtitle_files(self.video, output_format="vtt"), [vtt])
        self.assertEqual(find_check_subtitle_files(self.video, output_format="both"), [srt, vtt])

    def test_output_dir_and_given_tags(self):
        out = self.dir / "out"
        out.mkdir()
        self.touch("Movie.Part.2.srt")
        custom = self.touch("Movie.Part.2.es-MX.srt", out)
        self.assertEqual(find_check_subtitle_files(self.video, output_dir=out, tags=["es-MX"]), [custom])


class TestCheckMode(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="test_check_mode_"))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_subtitle_file_with_a_problem_exits_1_without_network(self):
        argv = [
            str(CHECK_FIXTURES / "loop.srt"), "--check", "--api-url", "http://stt.invalid:8000",
            "--llm-url", "http://llm.invalid:4000", "--llm-model", "m", "--language", "en",
            "--translate-to", "es", "--max-line-len", "40", "--max-lines", "2", "--min-hole", "1.0",
            "--fill-gaps", "--fill-gaps-url", "http://fill.invalid", "--fill-gaps-model", "large-v3",
        ]
        with no_network() as guards:
            code, out, _ = run_main(argv)
        self.assertEqual(code, 1)
        self.assertIn("repeated_cues", out)
        for guard in guards:
            guard.assert_not_called()

    def test_good_file_exits_0(self):
        with no_network():
            code, out, _ = run_main([str(CHECK_FIXTURES / "good.srt"), "--check"])
        self.assertEqual(code, 0)
        self.assertIn("past_media_end: skipped: no media duration", out)

    def test_json_output(self):
        with no_network():
            code, out, _ = run_main([str(CHECK_FIXTURES / "overlap.srt"), "--check", "--json"])
        self.assertEqual(code, 1)
        data = json.loads(out)
        (file_report,) = data["files"]
        self.assertEqual(file_report["path"], str(CHECK_FIXTURES / "overlap.srt"))
        self.assertEqual([f["check"] for f in file_report["findings"]], ["overlap"])
        self.assertEqual(file_report["skipped"], BARE_FILE_SKIPS)

    def test_vtt_file(self):
        cues = video_subtitles.parse_subtitle_file(CHECK_FIXTURES / "empty_cue.srt")
        path = self.dir / "clip.vtt"
        path.write_text(video_subtitles.render_vtt(cues), encoding="utf-8")
        with no_network():
            code, out, _ = run_main([str(path), "--check", "--json"])
        self.assertEqual(code, 1)
        self.assertEqual([f["check"] for f in json.loads(out)["files"][0]["findings"]], ["empty_cue"])

    def test_video_finds_its_subtitles_and_media_length(self):
        video = self.dir / "clip.mp4"
        video.write_bytes(b"dummy")
        shutil.copy(CHECK_FIXTURES / "past_media_end.srt", self.dir / "clip.srt")
        shutil.copy(CHECK_FIXTURES / "good.srt", self.dir / "clip.en.srt")
        with no_network(), mock.patch.object(video_subtitles, "probe_media_duration", return_value=40.0):
            code, out, _ = run_main([str(video), "--check", "--json"])
        self.assertEqual(code, 0)
        with no_network(), mock.patch.object(video_subtitles, "probe_media_duration", return_value=10.0):
            code, out, _ = run_main([str(video), "--check", "--json"])
        self.assertEqual(code, 1)
        files = json.loads(out)["files"]
        self.assertEqual([Path(f["path"]).name for f in files], ["clip.srt", "clip.en.srt"])
        self.assertEqual([f["check"] for f in files[0]["findings"]], ["past_media_end"])
        # good.srt runs to 31.5 s, so against a 10 s video its cues 4-10 are past the end too
        self.assertEqual({f["check"] for f in files[1]["findings"]}, {"past_media_end"})
        self.assertEqual([f["cues"] for f in files[1]["findings"]], [[n] for n in range(4, 11)])

    def test_against_file_is_checked_too(self):
        with no_network():
            code, out, _ = run_main([
                str(CHECK_FIXTURES / "good.srt"), "--check", "--json", "--against", str(CHECK_FIXTURES / "long_cue.srt"),
            ])
        self.assertEqual(code, 1)
        files = json.loads(out)["files"]
        self.assertEqual([f["check"] for f in files[1]["findings"]], ["long_cue"])

    def test_bad_paths_are_usage_errors(self):
        unsupported = self.dir / "notes.txt"
        unsupported.write_text("hello", encoding="utf-8")
        garbage = self.dir / "garbage.srt"
        garbage.write_text("this is not a subtitle file\n", encoding="utf-8")
        bad_time = self.dir / "bad_time.srt"
        bad_time.write_text("1\n00:00:xx,000 --> 00:00:01,000\nHi.\n", encoding="utf-8")
        binary = self.dir / "binary.srt"
        binary.write_bytes(b"\xff\xfe\xfa\x00\x81")
        lonely = self.dir / "lonely.mp4"
        lonely.write_bytes(b"dummy")
        (self.dir / "no_videos").mkdir()
        shutil.copy(CHECK_FIXTURES / "good.srt", self.dir / "no_videos" / "good.srt")
        cases = {
            "missing": [str(self.dir / "missing.srt"), "--check"],
            "directory without videos": [str(self.dir / "no_videos"), "--check"],
            "unsupported": [str(unsupported), "--check"],
            "garbage": [str(garbage), "--check"],
            "bad timecode": [str(bad_time), "--check"],
            "not utf-8": [str(binary), "--check"],
            "video without subtitles": [str(lonely), "--check"],
            "missing against": [str(CHECK_FIXTURES / "good.srt"), "--check", "--against", str(self.dir / "nope.srt")],
            "video against": [str(CHECK_FIXTURES / "good.srt"), "--check", "--against", str(lonely)],
        }
        for name, argv in cases.items():
            with self.subTest(name), no_network():
                code, out, err = run_main(argv)
                self.assertEqual(code, EXIT_USAGE)
                self.assertEqual(out, "")

    def test_unreadable_file_is_a_usage_error(self):
        path = self.dir / "locked.srt"
        shutil.copy(CHECK_FIXTURES / "good.srt", path)
        with no_network(), mock.patch.object(video_subtitles, "parse_subtitle_file", side_effect=PermissionError("denied")):
            code, _, _ = run_main([str(path), "--check"])
        self.assertEqual(code, EXIT_USAGE)

    def test_unreadable_video_is_a_usage_error(self):
        video = self.dir / "locked.mp4"
        video.write_bytes(b"dummy")
        shutil.copy(CHECK_FIXTURES / "good.srt", self.dir / "locked.srt")
        real_open = Path.open

        def deny_video(path, *args, **kwargs):
            if path == video:
                raise PermissionError(13, "Permission denied", str(path))
            return real_open(path, *args, **kwargs)

        with no_network(), mock.patch.object(Path, "open", deny_video):
            code, out, err = run_main([str(video), "--check"])
        self.assertEqual(code, EXIT_USAGE)
        self.assertEqual(out, "")
        self.assertIn("Cannot read", err)

    def test_empty_subtitle_file_is_clean(self):
        for name, content in (("empty.srt", ""), ("empty.vtt", "WEBVTT\n\n")):
            with self.subTest(name):
                path = self.dir / name
                path.write_text(content, encoding="utf-8")
                with no_network():
                    code, _, _ = run_main([str(path), "--check"])
                self.assertEqual(code, 0)

    def test_generation_only_flags_are_usage_errors(self):
        path = str(CHECK_FIXTURES / "good.srt")
        for extra in (["--embed"], ["--overwrite"], ["--beam-size", "5"], ["--beam", "1"], ["--model", "small"],
                      ["--sub-lang-tag", "en"], ["--repair-only"], ["--skip-hole-repair"], ["--task", "translate"],
                      ["--temperature=0.2"], ["--no-vad"], ["--api-timeout", "10"]):
            with self.subTest(extra=extra), no_network():
                code, _, err = run_main([path, "--check", *extra])
                self.assertEqual(code, 2)
                self.assertIn("--check", err)

    def test_lookup_and_secret_flags_are_allowed(self):
        with no_network():
            code, _, _ = run_main([
                str(CHECK_FIXTURES / "good.srt"), "--check", "--output-dir", str(self.dir), "--output-format", "vtt",
                "--api-key", "k", "--llm-api-key", "k", "-v",
            ])
        self.assertEqual(code, 0)

    def test_check_only_flags_need_check(self):
        code, _, err = run_main([
            str(CHECK_FIXTURES / "good.srt"), "--against", str(CHECK_FIXTURES / "good.srt")
        ])
        self.assertEqual(code, 2)
        self.assertIn("--check", err)

    def test_unknown_translate_to_is_a_usage_error(self):
        code, _, err = run_main([str(CHECK_FIXTURES / "good.srt"), "--check", "--translate-to", "xx"])
        self.assertEqual(code, 2)

    def test_does_not_need_ffmpeg_for_a_subtitle_file(self):
        with no_network(), mock.patch.object(video_subtitles, "ensure_ffmpeg", side_effect=RuntimeError("no ffmpeg")):
            code, _, _ = run_main([str(CHECK_FIXTURES / "good.srt"), "--check"])
        self.assertEqual(code, 0)


class TestCheckFolder(unittest.TestCase):
    """--check DIR: every video batch mode would find, each checked on its own (epic 13 T1)."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="test_check_folder_"))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def video(self, relative, subtitle=None, subtitle_dir=None):
        path = self.dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"dummy")
        if subtitle is not None:
            target = (subtitle_dir or path.parent) / f"{path.stem}.srt"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(CHECK_FIXTURES / subtitle, target)
        return path

    def run_folder(self, argv, unreadable=()):
        real_open = Path.open

        def deny(path, *args, **kwargs):
            if path in unreadable:
                raise PermissionError(13, "Permission denied", str(path))
            return real_open(path, *args, **kwargs)

        with no_network(), mock.patch.object(Path, "open", deny), \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=None):
            return run_main(argv)

    def test_every_video_gets_one_entry_in_sorted_order(self):
        locked = self.video("e01.mp4", "good.srt")
        self.video("e02.mp4")  # no subtitle files
        self.video("e03.mp4", "overlap.srt")
        self.video("e00_subtitled.mp4", "good.srt")  # an --embed output, not a source video
        self.video(".hidden/e04.mp4", "good.srt")  # a hidden folder
        code, out, err = self.run_folder([str(self.dir), "--check", "--json"], unreadable={locked})
        self.assertEqual(code, 1, err)
        data = json.loads(out)
        videos = data["videos"]
        self.assertEqual([Path(v["path"]).name for v in videos], ["e01.mp4", "e02.mp4", "e03.mp4"])
        self.assertIn("Cannot read", videos[0]["error"])
        self.assertEqual(videos[0]["files"], [])
        self.assertIn("No subtitle files", videos[1]["error"])
        self.assertEqual(videos[1]["files"], [])
        # The two videos that cannot be checked come first and do not stop the third
        self.assertIsNone(videos[2]["error"])
        self.assertEqual([Path(f["path"]).name for f in videos[2]["files"]], ["e03.srt"])
        self.assertEqual([f["check"] for f in videos[2]["files"][0]["findings"]], ["overlap"])
        self.assertEqual(videos[2]["summary"], {"error": 0, "warn": 1, "info": 0})
        self.assertEqual(data["files"], videos[2]["files"])
        self.assertEqual(data["summary"], {"error": 0, "warn": 1, "info": 0})

    def test_one_unreadable_video_does_not_stop_the_other_two(self):
        self.video("a.mp4", "good.srt")
        locked = self.video("b.mp4", "good.srt")
        self.video("c.mp4", "overlap.srt")
        code, out, err = self.run_folder([str(self.dir), "--check", "--json"], unreadable={locked})
        self.assertEqual(code, 1, err)
        videos = json.loads(out)["videos"]
        self.assertEqual([Path(v["path"]).name for v in videos], ["a.mp4", "b.mp4", "c.mp4"])
        self.assertEqual([v["error"] is None for v in videos], [True, False, True])
        self.assertEqual([[Path(f["path"]).name for f in v["files"]] for v in videos], [["a.srt"], [], ["c.srt"]])

    def test_text_report_covers_every_video(self):
        locked = self.video("a.mp4", "good.srt")
        self.video("b.mp4")
        self.video("c.mp4", "overlap.srt")
        code, out, err = self.run_folder([str(self.dir), "--check"], unreadable={locked})
        self.assertEqual(code, 1, err)
        self.assertEqual(err, "")
        lines = out.splitlines()
        not_checked = [line for line in lines if ": not checked: " in line]
        self.assertEqual(len(not_checked), 2, out)
        self.assertTrue(not_checked[0].startswith(str(self.dir / "a.mp4")), out)
        self.assertTrue(not_checked[1].startswith(str(self.dir / "b.mp4")), out)
        self.assertIn("c.srt: 1 finding(s) (0 error, 1 warn, 0 info)", out)
        self.assertLess(out.index(str(self.dir / "b.mp4")), out.index("c.srt:"))
        self.assertEqual(lines[-1], "3 video(s): 1 checked, 1 with findings, 2 not checked")

    def test_clean_folder_exits_0(self):
        self.video("a.mp4", "good.srt")
        self.video("sub/b.mp4", "good.srt")
        code, out, err = self.run_folder([str(self.dir), "--check", "--json"])
        self.assertEqual(code, 0, err)
        self.assertEqual([v["error"] for v in json.loads(out)["videos"]], [None, None])

    def test_folder_without_videos_is_no_videos_found(self):
        empty = self.dir / "empty"
        empty.mkdir()
        subs_only = self.dir / "subs_only"
        subs_only.mkdir()
        shutil.copy(CHECK_FIXTURES / "good.srt", subs_only / "good.srt")
        self.video("subs_only/clip_subtitled.mp4")
        for folder in (empty, subs_only):
            with self.subTest(folder=folder.name):
                code, out, err = self.run_folder([str(folder), "--check"])
                self.assertEqual((code, out), (EXIT_USAGE, ""))
                self.assertIn("No compatible video files", err)
                code, out, _ = self.run_folder([str(folder), "--check", "--axi", "--json"])
                self.assertEqual(code, EXIT_USAGE)
                self.assertEqual(json.loads(out)["error"]["code"], "no_videos_found")

    def test_unreadable_folder_is_a_usage_error(self):
        self.video("a.mp4", "good.srt")
        denied = PermissionError(13, "Permission denied", str(self.dir))
        with mock.patch.object(video_subtitles, "discover_video_files", side_effect=denied):
            code, out, err = self.run_folder([str(self.dir), "--check"])
        self.assertEqual((code, out), (EXIT_USAGE, ""))
        self.assertIn("Cannot read", err)

    def locked(self, folder):
        """chmod 000 FOLDER for this test; the cleanup restores it so the temp tree can be removed."""
        if not hasattr(os, "geteuid") or os.geteuid() == 0:
            self.skipTest("needs a non-root POSIX user: root reads any folder")
        folder.chmod(0)
        self.addCleanup(folder.chmod, 0o755)
        return folder

    def test_unreadable_subfolder_is_a_not_checked_entry(self):
        self.video("a.mp4", "good.srt")
        self.video("locked/b.mp4", "good.srt")
        self.video(".hidden/c.mp4")  # a hidden folder is skipped, never reported
        locked = self.locked(self.dir / "locked")
        self.locked(self.dir / ".hidden")
        code, out, err = self.run_folder([str(self.dir), "--check", "--json"])
        self.assertEqual(code, 1, err)
        videos = json.loads(out)["videos"]
        self.assertEqual([v["path"] for v in videos], [str(self.dir / "a.mp4"), str(locked)])
        self.assertIsNone(videos[0]["error"])
        self.assertIn(f"Cannot read folder '{locked}'", videos[1]["error"])
        self.assertEqual(videos[1]["files"], [])
        code, out, err = self.run_folder([str(self.dir), "--check"])
        self.assertEqual(code, 1, err)
        self.assertIn(f"{locked}: not checked: Cannot read folder", out)
        self.assertEqual(out.splitlines()[-1], "2 video(s): 1 checked, 0 with findings, 1 not checked")

    def test_folder_whose_only_videos_are_unreadable_is_not_no_videos_found(self):
        self.video("locked/b.mp4", "good.srt")
        self.locked(self.dir / "locked")
        code, out, err = self.run_folder([str(self.dir), "--check", "--axi", "--json"])
        self.assertEqual(code, 1, err)
        self.assertNotIn("error", json.loads(out))
        self.assertIn("Cannot read folder", json.loads(out)["videos"][0]["error"])

    def test_unreadable_top_folder_is_cannot_read_not_no_videos_found(self):
        self.video("a.mp4", "good.srt")
        self.locked(self.dir)
        code, out, err = self.run_folder([str(self.dir), "--check"])
        self.assertEqual((code, out), (EXIT_USAGE, ""))
        self.assertIn(f"Cannot read '{self.dir}'", err)
        self.assertNotIn("No compatible video files", err)

    def test_toon_report_lists_every_video(self):
        self.video("a.mp4", "good.srt")
        self.video("b.mp4")
        code, out, err = self.run_folder([str(self.dir), "--check", "--axi"])
        self.assertEqual(code, 1, err)
        self.assertIn("videos[2]:", out)
        self.assertIn(f"path: {self.dir / 'b.mp4'}", out)
        self.assertIn("No subtitle files for 'b.mp4'", out)

    def test_against_with_a_folder_is_a_usage_error_before_any_video_is_read(self):
        self.video("a.mp4", "good.srt")
        against = str(CHECK_FIXTURES / "good.srt")
        with mock.patch.object(video_subtitles, "discover_video_files") as discover, \
                mock.patch.object(video_subtitles, "read_check_audio") as read_audio:
            code, out, err = self.run_folder([str(self.dir), "--check", "--against", against])
        self.assertEqual((code, out), (EXIT_USAGE, ""))
        self.assertIn("--against", err)
        discover.assert_not_called()
        read_audio.assert_not_called()

    def test_output_dir_is_mirrored_per_video(self):
        library = self.dir / "library"
        out_dir = self.dir / "subs"
        # Same file name in two seasons: each finds its own subtitles in its mirrored folder
        self.video("library/s01/e01.mp4", "overlap.srt", out_dir / "s01")
        self.video("library/s02/e01.mp4", "good.srt", out_dir / "s02")
        shutil.copy(CHECK_FIXTURES / "loop.srt", out_dir / "e01.srt")  # the unmirrored place, not used
        code, out, err = self.run_folder([str(library), "--check", "--json", "--output-dir", str(out_dir)])
        self.assertEqual(code, 1, err)
        videos = json.loads(out)["videos"]
        self.assertEqual([v["path"] for v in videos], [str(library / "s01" / "e01.mp4"), str(library / "s02" / "e01.mp4")])
        self.assertEqual([v["error"] for v in videos], [None, None])
        self.assertEqual([[f["path"] for f in v["files"]] for v in videos],
                         [[str(out_dir / "s01" / "e01.srt")], [str(out_dir / "s02" / "e01.srt")]])
        self.assertEqual([f["check"] for f in videos[0]["files"][0]["findings"]], ["overlap"])

    def test_unreadable_mirrored_folder_is_one_videos_error(self):
        library = self.dir / "library"
        out_dir = self.dir / "subs"
        self.video("library/s01/e01.mp4", "good.srt", out_dir / "s01")
        self.video("library/s02/e01.mp4", "overlap.srt", out_dir / "s02")
        real_iterdir = Path.iterdir

        def deny(path):
            if path == out_dir / "s01":
                raise PermissionError(13, "Permission denied", str(path))
            return real_iterdir(path)

        with mock.patch.object(Path, "iterdir", deny):
            code, out, err = self.run_folder([str(library), "--check", "--json", "--output-dir", str(out_dir)])
        self.assertEqual(code, 1, err)
        videos = json.loads(out)["videos"]
        self.assertIn("Cannot read", videos[0]["error"])
        self.assertEqual(videos[0]["files"], [])
        self.assertIsNone(videos[1]["error"])
        self.assertEqual([f["path"] for f in videos[1]["files"]], [str(out_dir / "s02" / "e01.srt")])

    def test_unreadable_subtitle_folder_is_exit_2_for_one_video(self):
        video = self.video("clip.mp4", "good.srt")
        denied = PermissionError(13, "Permission denied", str(self.dir))
        with mock.patch.object(Path, "iterdir", side_effect=denied):
            code, out, err = self.run_folder([str(video), "--check"])
        self.assertEqual((code, out), (EXIT_USAGE, ""))
        self.assertIn("Cannot read", err)

    def test_output_dir_for_is_shared_with_batch(self):
        library, out_dir = Path("/lib"), Path("/out")
        video = library / "s01" / "e01.mp4"
        self.assertIsNone(video_subtitles.output_dir_for(video, library, None))
        self.assertEqual(video_subtitles.output_dir_for(video, video, out_dir), out_dir)
        with mock.patch.object(Path, "is_dir", lambda path: path == library):
            self.assertEqual(video_subtitles.output_dir_for(video, library, out_dir), out_dir / "s01")

    def test_single_video_json_has_no_videos_key(self):
        video = self.video("clip.mp4", "good.srt")
        code, out, err = self.run_folder([str(video), "--check", "--json"])
        self.assertEqual(code, 0, err)
        self.assertEqual(set(json.loads(out)), {"version", "summary", "files"})


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
class TestRealVideo(unittest.TestCase):
    def test_cue_past_the_end_of_a_real_one_second_video(self):
        directory = Path(tempfile.mkdtemp(prefix="test_check_real_"))
        self.addCleanup(shutil.rmtree, directory, True)
        video = directory / "clip.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=1",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264", "-c:a", "aac", str(video)],
            check=True,
        )
        self.assertAlmostEqual(probe_media_duration(video), 1.0, delta=0.2)
        (directory / "clip.srt").write_text(
            "1\n00:00:00,000 --> 00:00:00,900\nHi.\n\n2\n00:00:03,000 --> 00:00:04,000\nBye.\n", encoding="utf-8"
        )
        with no_network():
            code, out, _ = run_main([str(video), "--check", "--json"])
        self.assertEqual(code, 1)
        (finding,) = json.loads(out)["files"][0]["findings"]
        self.assertEqual((finding["check"], finding["cues"]), ("past_media_end", [2]))



@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class TestRealClipSpeech(unittest.TestCase):
    def test_speech_is_found_in_the_known_opening_span(self):
        regions = video_subtitles.detect_speech_regions(CHECK_FIXTURES / "speech_then_music.wav")
        opening = [(start, end) for start, end in regions if start < 3.75 and end > 0.0]
        self.assertTrue(opening, regions)
        start, end = opening[0]
        self.assertAlmostEqual(start, 0.0, delta=1.5)
        self.assertAlmostEqual(end, 3.75, delta=1.5)


@unittest.skipUnless(cached_model_path(), "YAMNet weights are not in the local cache (CI downloads none)")
class TestRealClipMusic(unittest.TestCase):
    real_tagger_loader = True

    def test_uncaptioned_music_is_one_hole(self):
        music_spans, skipped = video_subtitles.check_music_spans(CHECK_FIXTURES / "speech_then_music.wav")
        self.assertIsNone(skipped)
        self.assertEqual(len(music_spans), 1)
        start, end = music_spans[0]
        self.assertAlmostEqual(start, 3.75, delta=1.5)
        self.assertAlmostEqual(end, 9.3, delta=1.5)
        self.assertGreaterEqual(end - start, video_subtitles.MUSIC_MIN_SPAN)

        cues = [cue(1, 0.0, 3.75, "LibriVox opening.")]
        findings = video_subtitles.check_music_holes(cues, music_spans)
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding["check"], "music_hole")
        self.assertAlmostEqual(finding["start"], 3.75, delta=1.5)
        self.assertAlmostEqual(finding["end"], 9.3, delta=1.5)
        self.assertGreaterEqual(finding["end"] - finding["start"], video_subtitles.MUSIC_GAP_SECONDS)


SR = 16000


def write_wav(path, seconds, frequency=440.0):
    t = np.arange(int(seconds * SR)) / SR
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.sin(2 * np.pi * frequency * t) * 8000).astype(np.int16).tobytes())


def fake_extract(wav):
    """extract_audio_track that yields the given WAV instead of running ffmpeg."""
    @contextlib.contextmanager
    def extract(video_path, **kwargs):
        yield wav

    return extract


class MusicFrom:
    """Fake tagger: music (score 1) in the seconds from start to end of the audio given to it."""

    def __init__(self, start, end):
        self.start, self.end = start, end

    def __call__(self, audio):
        frames = max(1, int((len(audio) / SR - video_subtitles.MUSIC_FRAME_SECONDS) / video_subtitles.MUSIC_FRAME_HOP) + 1)
        centres = np.arange(frames) * video_subtitles.MUSIC_FRAME_HOP + video_subtitles.MUSIC_FRAME_SECONDS / 2
        return ((centres >= self.start) & (centres < self.end)).astype(np.float32)


def cue(index, start, end, *lines):
    return SubtitleCue(index, start, end, list(lines))


class TestHoleChecks(unittest.TestCase):
    def test_speech_hole_record(self):
        cues = video_subtitles.parse_subtitle_file(CHECK_FIXTURES / "speech_hole.srt")
        findings, holes = video_subtitles.check_speech_holes(cues, SPEECH_HOLE_SPEECH)
        self.assertEqual(findings, [{
            "id": "speech_hole:6.500s", "check": "speech_hole", "severity": "warn", "start": 6.5, "end": 10.0,
            "cues": [2, 3], "evidence": "3.5 s of speech with no caption, between cue 2 and cue 3",
        }])
        self.assertEqual([(h.start, h.end) for h in holes], [(6.5, 10.0)])

    def test_caption_that_ended_early(self):
        cues = [cue(1, 0.0, 2.0, "We were just"), cue(2, 8.0, 9.0, "Later.")]
        (finding,), _ = video_subtitles.check_speech_holes(cues, [(0.0, 5.0), (8.0, 9.0)])
        self.assertEqual((finding["start"], finding["end"], finding["cues"]), (2.0, 5.0, [1, 2]))
        self.assertEqual(finding["evidence"], "cue 1 ends at 00:00:02,000 but the speech goes on for 3.0 s")

    def test_speech_before_the_first_and_after_the_last_cue(self):
        cues = [cue(1, 5.0, 7.0, "Middle.")]
        findings, _ = video_subtitles.check_speech_holes(cues, [(0.0, 3.0), (5.0, 7.0), (40.0, 45.0)])
        self.assertEqual([(f["cues"], f["start"]) for f in findings], [([1], 0.0), ([1], 40.0)])
        self.assertIn("before cue 1", findings[0]["evidence"])
        self.assertIn("after cue 1", findings[1]["evidence"])
        no_cues, _ = video_subtitles.check_speech_holes([], [(0.0, 3.0)])
        self.assertEqual(no_cues[0]["cues"], [])
        self.assertEqual(no_cues[0]["evidence"], "3.0 s of speech with no caption")

    def test_long_stretch_of_speech_is_one_hole_and_min_hole_counts(self):
        # Speech with no cue for 30 s is reported as speech, not as a 'long gap' the voice detector ignores
        cues = [cue(1, 0.0, 2.0, "Start."), cue(2, 40.0, 42.0, "End.")]
        (finding,), _ = video_subtitles.check_speech_holes(cues, [(5.0, 35.0)])
        self.assertEqual((finding["start"], finding["end"]), (5.0, 35.0))
        short = [(2.5, 3.5)]
        self.assertEqual(video_subtitles.check_speech_holes(cues, short)[0], [])
        self.assertEqual(len(video_subtitles.check_speech_holes(cues, short, min_hole=0.5)[0]), 1)

    def test_music_hole_skips_what_a_speech_hole_holds(self):
        cues = [cue(1, 0.0, 2.0, "Intro."), cue(2, 20.0, 22.0, "♪ Last line ♪")]
        findings, holes = video_subtitles.check_speech_holes(cues, [(5.0, 9.0)])
        music = video_subtitles.check_music_holes(cues, [(2.0, 22.0)], holes)
        self.assertEqual([(f["start"], f["end"]) for f in music], [(2.0, 5.0), (9.0, 20.0)])
        self.assertTrue(all(f["check"] == "music_hole" for f in music))
        self.assertIn("of music with no caption", music[0]["evidence"])

    def test_instrumental_cue_captions_its_song(self):
        # The cue hole repair writes for a song with no words covers its first seconds only
        cues = [cue(1, 10.0, 14.0, video_subtitles.INSTRUMENTAL_TEXT)]
        self.assertEqual(video_subtitles.check_music_holes(cues, [(10.0, 60.0)], []), [])
        self.assertEqual(len(video_subtitles.check_music_holes([], [(10.0, 60.0)], [])), 1)

    def test_short_music_gaps_are_not_holes(self):
        cues = [cue(1, 0.0, 5.0, "♪ One ♪"), cue(2, 7.0, 12.0, "♪ Two ♪")]
        self.assertEqual(video_subtitles.check_music_holes(cues, [(0.0, 12.0)], []), [])

    def test_hole_findings_sort_with_the_others(self):
        cues = [cue(1, 0.0, 9.0, "Long one."), cue(2, 20.0, 21.0, "Late.")]
        report = check_subtitle_cues(cues, audio=CheckAudio(21.0, [(0.0, 9.0), (12.0, 16.0), (20.0, 21.0)], []))
        self.assertEqual([f["check"] for f in report.findings], ["long_cue", "speech_hole"])


class TestCheckAudio(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="test_check_audio_"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.wav = self.dir / "audio.wav"
        write_wav(self.wav, 30.0)

    def test_reads_speech_and_music_from_the_video(self):
        with mock.patch.object(video_subtitles, "extract_audio_track", fake_extract(self.wav)), \
                mock.patch.object(video_subtitles, "detect_speech_regions", return_value=[(1.0, 4.0)]) as vad, \
                mock.patch.object(video_subtitles, "load_music_tagger", return_value=MusicFrom(10.0, 25.0)) as load:
            audio = video_subtitles.read_check_audio(Path("clip.mp4"))
        self.assertAlmostEqual(audio.duration, 30.0)
        self.assertEqual(audio.speech_regions, [(1.0, 4.0)])
        self.assertEqual(audio.music_spans, [(10.0, 25.0)])
        self.assertEqual(audio.skipped, {})
        vad.assert_called_once_with(self.wav)
        load.assert_called_once_with(local_files_only=True)

    def test_no_audio_skips_both_audio_checks(self):
        with mock.patch.object(video_subtitles, "extract_audio_track", side_effect=RuntimeError("no audio stream")):
            audio = video_subtitles.read_check_audio(Path("clip.mp4"))
        self.assertIsNone(audio.duration)
        self.assertEqual(set(audio.skipped), {"speech_hole", "music_hole"})
        for reason in audio.skipped.values():
            self.assertTrue(reason.startswith(NO_AUDIO), reason)
            self.assertIn("no audio stream", reason)
        report = check_subtitle_cues([cue(1, 0.0, 1.0, "Hi.")], audio=audio)
        self.assertEqual(report.skipped["speech_hole"], audio.skipped["speech_hole"])

    def test_no_audio_without_a_video(self):
        report = check_subtitle_cues([cue(1, 0.0, 1.0, "Hi.")])
        self.assertEqual((report.skipped["speech_hole"], report.skipped["music_hole"]), (NO_AUDIO, NO_AUDIO))

    def test_music_model_not_downloaded(self):
        missing = video_subtitles.MusicTaggerNotDownloaded("not in the cache")
        with mock.patch.object(video_subtitles, "extract_audio_track", fake_extract(self.wav)), \
                mock.patch.object(video_subtitles, "detect_speech_regions", return_value=[]), \
                mock.patch.object(video_subtitles, "load_music_tagger", side_effect=missing):
            audio = video_subtitles.read_check_audio(Path("clip.mp4"))
        self.assertEqual(audio.skipped, {"music_hole": "skipped: music model not downloaded"})
        self.assertEqual(audio.speech_regions, [])
        report = check_subtitle_cues([cue(1, 0.0, 1.0, "Hi.")], audio=audio)
        self.assertNotIn("speech_hole", report.skipped)
        self.assertEqual(report.skipped["music_hole"], "skipped: music model not downloaded")

    def test_music_detection_failing_mid_file_skips_the_music_check_only(self):
        class Broken:
            def __call__(self, audio):
                raise RuntimeError("tagger broke")

        with mock.patch.object(video_subtitles, "extract_audio_track", fake_extract(self.wav)), \
                mock.patch.object(video_subtitles, "detect_speech_regions", return_value=[(1.0, 4.0)]), \
                mock.patch.object(video_subtitles, "load_music_tagger", return_value=Broken()):
            audio = video_subtitles.read_check_audio(Path("clip.mp4"))
        self.assertEqual(audio.skipped, {"music_hole": "skipped: music detection failed (tagger broke)"})
        self.assertIsNone(audio.music_spans)
        report = check_subtitle_cues([cue(1, 0.0, 1.0, "Hi.")], audio=audio)
        self.assertEqual([f["check"] for f in report.findings], ["speech_hole"])
        self.assertEqual(report.skipped["music_hole"], "skipped: music detection failed (tagger broke)")

    def test_detector_failures_skip_their_check_only(self):
        with mock.patch.object(video_subtitles, "extract_audio_track", fake_extract(self.wav)), \
                mock.patch.object(video_subtitles, "detect_speech_regions", side_effect=RuntimeError("vad broke")), \
                mock.patch.object(video_subtitles, "load_music_tagger", side_effect=RuntimeError("bad checksum")):
            audio = video_subtitles.read_check_audio(Path("clip.mp4"))
        self.assertAlmostEqual(audio.duration, 30.0)
        self.assertIn("vad broke", audio.skipped["speech_hole"])
        self.assertIn("bad checksum", audio.skipped["music_hole"])
        self.assertTrue(all(r.startswith("skipped: ") for r in audio.skipped.values()))


class TestMusicModelCache(unittest.TestCase):
    """The check loads YAMNet from the local cache only, with the network refused, and keeps the hash check."""

    # conftest.py replaces load_music_tagger in every other test
    real_tagger_loader = True

    def setUp(self):
        from huggingface_hub import constants

        self.cache = Path(tempfile.mkdtemp(prefix="test_check_hf_cache_"))
        self.addCleanup(shutil.rmtree, self.cache, True)
        patcher = mock.patch.object(constants, "HF_HUB_CACHE", str(self.cache))
        patcher.start()
        self.addCleanup(patcher.stop)
        video_subtitles._MUSIC_TAGGERS.clear()
        self.addCleanup(video_subtitles._MUSIC_TAGGERS.clear)

    def cache_model(self, content):
        snapshot = (self.cache / "models--zeropointnine--yamnet-onnx" / "snapshots"
                    / video_subtitles.MUSIC_TAGGER_REVISION)
        snapshot.mkdir(parents=True)
        (snapshot / video_subtitles.MUSIC_TAGGER_FILE).write_bytes(content)
        return snapshot / video_subtitles.MUSIC_TAGGER_FILE

    def test_cache_miss_skips_and_never_downloads(self):
        import huggingface_hub

        spy = mock.patch("huggingface_hub.hf_hub_download", wraps=huggingface_hub.hf_hub_download)
        with no_network(), spy as download:
            with self.assertRaises(video_subtitles.MusicTaggerNotDownloaded):
                video_subtitles.load_music_tagger(local_files_only=True)
            self.assertEqual(video_subtitles.check_music_spans(Path("audio.wav")),
                             (None, "skipped: music model not downloaded"))
        self.assertTrue(download.call_args_list)
        for call in download.call_args_list:
            self.assertIs(call.kwargs["local_files_only"], True)
        self.assertEqual(list(self.cache.rglob("*.onnx")), [])

    def test_cache_hit_loads_the_checked_file(self):
        path = self.cache_model(b"weights")
        digest = hashlib.sha256(b"weights").hexdigest()
        wav = self.cache / "audio.wav"
        write_wav(wav, 20.0)
        with no_network(), mock.patch.object(video_subtitles, "MUSIC_TAGGER_SHA256", digest), \
                mock.patch.object(video_subtitles, "YamnetTagger", side_effect=lambda p: MusicFrom(2.0, 12.0)) as make:
            spans, skip = video_subtitles.check_music_spans(wav)
        self.assertEqual((spans, skip), ([(2.0, 12.0)], None))
        self.assertEqual(Path(make.call_args.args[0]).resolve(), path.resolve())

    def test_generation_cache_miss_keeps_the_download_error(self):
        # Generation (local_files_only=False) may download; a failure there is not "not downloaded"
        from huggingface_hub.utils import LocalEntryNotFoundError

        with no_network(), mock.patch("huggingface_hub.hf_hub_download",
                                      side_effect=LocalEntryNotFoundError("offline")) as download:
            with self.assertRaises(LocalEntryNotFoundError) as err:
                video_subtitles.load_music_tagger()
        self.assertNotIsInstance(err.exception, video_subtitles.MusicTaggerNotDownloaded)
        self.assertIs(download.call_args.kwargs["local_files_only"], False)

    def test_cache_hit_with_a_wrong_hash_is_refused(self):
        self.cache_model(b"tampered")
        with no_network(), mock.patch.object(video_subtitles, "YamnetTagger") as make:
            spans, skip = video_subtitles.check_music_spans(Path("audio.wav"))
        self.assertIsNone(spans)
        self.assertTrue(skip.startswith("skipped: music model could not run"), skip)
        self.assertIn("checksum", skip)
        make.assert_not_called()


class TestLanguageCheck(unittest.TestCase):
    def test_file_language(self):
        lang = video_subtitles.check_file_language
        cases = [
            # (file, --language, --translate-to, is the --against file) -> language
            (("clip.srt", "es", None, False), "es"),
            (("clip.srt", None, None, False), None),
            (("clip.en.srt", None, None, False), "en"),
            # A file tagged with a language that is neither --language nor --translate-to is in its tag's language
            (("clip.en.srt", "es", None, False), "en"),
            (("clip.en.srt", "es", "fr", False), "en"),
            (("clip.srt", "es", "en", False), "es"),
            (("clip.2024.fr.vtt", None, None, False), "fr"),
            (("clip.xx.srt", None, None, False), None),
            (("clip.fr.srt", "es", "fr", False), "fr"),
            (("clip.es.srt", "es", "fr", False), "es"),
            (("clip.srt", "es", "fr", False), "es"),
            (("translated.srt", "es", "fr", True), "fr"),
            (("translated.de.srt", "es", None, True), "de"),
            (("translated.srt", "es", None, True), None),
            (("clip.EN.srt", None, None, False), "en"),
        ]
        for (name, source, target, against), expected in cases:
            with self.subTest(name=name, source=source, target=target, against=against):
                self.assertEqual(lang(Path(name), source, target, translated=against), expected)

    def test_language_drift_record(self):
        cues = video_subtitles.parse_subtitle_file(CHECK_FIXTURES / "language_drift.es.srt")
        findings, skip = video_subtitles.check_language(cues, "es")
        self.assertIsNone(skip)
        (finding,) = findings
        self.assertEqual(finding["id"], "language_drift:4")
        self.assertIn("9 of 30 scored cues (30%, limit 10%) are in English (9)", finding["evidence"])
        self.assertIn("Cues 4-6, 14-17, 28-30", finding["evidence"])
        self.assertIn("not Spanish.", finding["evidence"])

    def test_drift_evidence_names_the_language_given(self):
        # The detector reads Norwegian as Bokmål ('nb'); the evidence names the language the user gave
        cues = [cue(i + 1, i * 3.0, i * 3.0 + 2.5, "I really do not know what you are doing here today.")
                for i in range(5)]
        (finding,), _ = video_subtitles.check_language(cues, "no")
        self.assertIn("not Norwegian.", finding["evidence"])

    def test_drift_under_the_limit_is_info(self):
        cues = video_subtitles.parse_subtitle_file(FIXTURES / "lang_gate" / "es_short_english_song.srt")
        (finding,), _ = video_subtitles.check_language(cues, "es")
        self.assertEqual((finding["check"], finding["severity"], finding["cues"]), ("language_drift", "info", [16, 17]))

    def test_unknown_language_skips_only_the_language_check(self):
        cues = video_subtitles.parse_subtitle_file(CHECK_FIXTURES / "loop.srt")
        for language, why in ((None, "skipped: language unknown"),
                              ("xx", "skipped: language unknown ('xx' is not a language code)")):
            with self.subTest(language=language):
                report = check_subtitle_cues(cues, language=language)
                self.assertEqual(report.skipped["language_drift"], why)
                self.assertEqual([f["check"] for f in report.findings], ["repeated_cues"])

    def test_language_the_detector_does_not_know(self):
        self.assertNotIn("haw", video_subtitles._detector_languages())
        cues = video_subtitles.parse_subtitle_file(CHECK_FIXTURES / "good.srt")
        self.assertEqual(video_subtitles.check_language(cues, "haw"),
                         ([], "skipped: the language detector cannot check 'haw'"))


class TestCheckModeAudioAndLanguage(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="test_check_mode_audio_"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.video = self.dir / "clip.mp4"
        self.video.write_bytes(b"dummy")
        self.wav = self.dir / "audio.wav"
        write_wav(self.wav, 33.0)

    def run_video(self, argv, speech, tagger, duration=33.0):
        with no_network() as guards, \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=duration), \
                mock.patch.object(video_subtitles, "extract_audio_track", fake_extract(self.wav)), \
                mock.patch.object(video_subtitles, "detect_speech_regions", return_value=speech), \
                mock.patch.object(video_subtitles, "load_music_tagger", return_value=tagger):
            result = run_main([str(self.video), "--check", "--json", *argv])
        for guard in guards:
            guard.assert_not_called()
        return result

    def test_video_audio_checks_find_speech_and_music_holes(self):
        cases = (("speech_hole.srt", SPEECH_HOLE_SPEECH, MusicFrom(0.0, 0.0)),
                 ("music_hole.srt", MUSIC_HOLE_CUE_TIMES, MusicFrom(5.0, 27.0)))
        for name, speech, tagger in cases:
            with self.subTest(fixture=name):
                shutil.copy(CHECK_FIXTURES / name, self.dir / "clip.srt")
                code, out, _ = self.run_video([], speech, tagger)
                self.assertEqual(code, 1)
                (report,) = json.loads(out)["files"]
                check, severity, cues, start, end = AUDIO_EXPECTED[name][2]
                self.assertEqual([(f["check"], f["severity"], f["cues"], f["start"], f["end"]) for f in report["findings"]],
                                 [(check, severity, cues, start, end)])
                self.assertEqual(report["skipped"], {"language_drift": "skipped: language unknown"})

    def test_min_hole_is_used(self):
        shutil.copy(CHECK_FIXTURES / "speech_hole.srt", self.dir / "clip.srt")
        code, out, _ = self.run_video(["--min-hole", "4"], SPEECH_HOLE_SPEECH, MusicFrom(0, 0))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["files"][0]["findings"], [])

    def test_language_flags_and_against(self):
        shutil.copy(CHECK_FIXTURES / "good.srt", self.dir / "clip.srt")
        shutil.copy(CHECK_FIXTURES / "language_drift.es.srt", self.dir / "clip.fr.srt")
        code, out, _ = self.run_video(["--language", "english", "--translate-to", "es"], [], MusicFrom(0, 0), 95.0)
        self.assertEqual(code, 1)
        files = {Path(f["path"]).name: f for f in json.loads(out)["files"]}
        # clip.fr.srt is neither role, so it is read as French (its tag): the Spanish in it is drift
        self.assertEqual([f["check"] for f in files["clip.fr.srt"]["findings"]], ["language_drift"])
        self.assertEqual(files["clip.srt"]["findings"], [])
        against = self.dir / "translated.srt"
        shutil.copy(FIXTURES / "lang_gate" / "es_clean.srt", against)
        with no_network():
            code, out, _ = run_main([str(CHECK_FIXTURES / "good.srt"), "--check", "--json", "--language", "en",
                                     "--translate-to", "es", "--against", str(against)])
        # The two unrelated fixtures do not line up, so the cue-by-cue translation report (review follow-up) has
        # findings; the files' own checks have none, and the --against file is checked as Spanish
        self.assertEqual(code, 1, out)
        own, translated, pair = json.loads(out)["files"]
        self.assertEqual((own["findings"], translated["findings"]), ([], []))
        self.assertNotIn("language_drift", translated["skipped"])
        self.assertTrue(pair["findings"])
        self.assertNotIn("language_drift", {f["check"] for f in pair["findings"]})

    def test_bare_file_text_report_says_no_audio(self):
        with no_network():
            code, out, _ = run_main([str(CHECK_FIXTURES / "good.srt"), "--check"])
        self.assertEqual(code, 0)
        self.assertIn("speech_hole: skipped: no audio", out)
        self.assertIn("music_hole: skipped: no audio", out)

    def test_video_with_no_audio(self):
        shutil.copy(CHECK_FIXTURES / "good.srt", self.dir / "clip.srt")
        with no_network(), mock.patch.object(video_subtitles, "probe_media_duration", return_value=40.0), \
                mock.patch.object(video_subtitles, "extract_audio_track", side_effect=RuntimeError("no audio stream")):
            code, out, _ = run_main([str(self.video), "--check", "--json"])
        self.assertEqual(code, 0)
        skipped = json.loads(out)["files"][0]["skipped"]
        self.assertTrue(skipped["speech_hole"].startswith(NO_AUDIO))
        self.assertTrue(skipped["music_hole"].startswith(NO_AUDIO))
        self.assertNotIn("past_media_end", skipped)


class TestCheckModeOffline(unittest.TestCase):
    """The real voice detector, music-model lookup and language detector, with every network path refused."""

    real_tagger_loader = True

    def test_no_network_call(self):
        from huggingface_hub import constants

        directory = Path(tempfile.mkdtemp(prefix="test_check_offline_"))
        self.addCleanup(shutil.rmtree, directory, True)
        video_subtitles._MUSIC_TAGGERS.clear()
        self.addCleanup(video_subtitles._MUSIC_TAGGERS.clear)
        video = directory / "clip.mp4"
        video.write_bytes(b"dummy")
        shutil.copy(CHECK_FIXTURES / "language_drift.es.srt", directory / "clip.es.srt")
        wav = directory / "audio.wav"
        write_wav(wav, 95.0)
        with no_network() as guards, mock.patch.object(constants, "HF_HUB_CACHE", str(directory / "hf")), \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=95.0), \
                mock.patch.object(video_subtitles, "extract_audio_track", fake_extract(wav)):
            code, out, _ = run_main([str(video), "--check", "--json"])
        for guard in guards:
            guard.assert_not_called()
        self.assertEqual(code, 1)
        (report,) = json.loads(out)["files"]
        self.assertEqual([f["check"] for f in report["findings"]], ["language_drift"])
        self.assertEqual(report["skipped"], {"music_hole": "skipped: music model not downloaded"})


if __name__ == "__main__":
    unittest.main()
