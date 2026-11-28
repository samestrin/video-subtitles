"""
test_subtitle_check.py - The --check engine (epic 07 T1): loading, loops and timing checks, no model or network call.

Each SRT in fixtures/check/ holds one problem and must yield exactly that finding; good.srt and
fixtures/lang_gate/es_clean.srt must yield no error or warn finding.
"""

import contextlib
import io
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import unittest
from unittest import mock

import video_subtitles
from video_subtitles import (
    CHECK_MAX_CHARS_PER_SECOND,
    CHECK_MAX_CUE_SECONDS,
    EXIT_USAGE,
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
                self.assertEqual(report.skipped, {"past_media_end": "skipped: no media duration"})

    def test_past_media_end_fixture_with_a_ten_second_video(self):
        cues = video_subtitles.parse_subtitle_file(CHECK_FIXTURES / "past_media_end.srt")
        report = check_subtitle_cues(cues, media_duration=10.0)
        self.assertEqual(len(report.findings), 1)
        finding = report.findings[0]
        self.assertEqual((finding["check"], finding["severity"], finding["cues"]), ("past_media_end", "error", [3]))
        self.assertEqual((finding["start"], finding["end"]), (11.0, 13.0))
        self.assertIn("00:00:10", finding["evidence"])
        self.assertEqual(report.skipped, {})

    def test_known_good_files_yield_no_problems(self):
        for path in (CHECK_FIXTURES / "good.srt", FIXTURES / "lang_gate" / "es_clean.srt"):
            with self.subTest(path=path.name):
                cues = video_subtitles.parse_subtitle_file(path)
                self.assertEqual(problems(check_subtitle_cues(cues).findings), [])
                self.assertEqual(problems(check_subtitle_cues(cues, media_duration=cues[-1].end).findings), [])

    def test_every_fixture_is_covered(self):
        self.assertEqual(
            {p.name for p in CHECK_FIXTURES.glob("*.srt")},
            set(EXPECTED) | {"good.srt", "past_media_end.srt"},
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

    def test_falls_back_to_the_extracted_wav(self):
        @contextlib.contextmanager
        def fake_extract(video_path, **kwargs):
            yield Path("audio.wav")

        with mock.patch.object(video_subtitles, "probe_media_duration", return_value=None), \
                mock.patch.object(video_subtitles, "extract_audio_track", fake_extract), \
                mock.patch.object(video_subtitles, "_wav_duration", return_value=8.25):
            self.assertEqual(video_subtitles.check_media_duration(Path("clip.mp4")), (8.25, None))

    def test_no_duration_says_why(self):
        with mock.patch.object(video_subtitles, "probe_media_duration", return_value=None), \
                mock.patch.object(video_subtitles, "extract_audio_track", side_effect=RuntimeError("no audio")):
            duration, why = video_subtitles.check_media_duration(Path("clip.mp4"))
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
        self.assertEqual(file_report["skipped"], {"past_media_end": "skipped: no media duration"})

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
        cases = {
            "missing": [str(self.dir / "missing.srt"), "--check"],
            "directory": [str(self.dir), "--check"],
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
        for extra in (["--json"], ["--against", str(CHECK_FIXTURES / "good.srt")]):
            with self.subTest(extra=extra):
                code, _, err = run_main([str(CHECK_FIXTURES / "good.srt"), *extra])
                self.assertEqual(code, 2)
                self.assertIn("--check", err)

    def test_unknown_translate_to_is_a_usage_error(self):
        code, _, err = run_main([str(CHECK_FIXTURES / "good.srt"), "--check", "--translate-to", "xx"])
        self.assertEqual(code, 2)

    def test_does_not_need_ffmpeg_for_a_subtitle_file(self):
        with no_network(), mock.patch.object(video_subtitles, "ensure_ffmpeg", side_effect=RuntimeError("no ffmpeg")):
            code, _, _ = run_main([str(CHECK_FIXTURES / "good.srt"), "--check"])
        self.assertEqual(code, 0)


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


if __name__ == "__main__":
    unittest.main()
