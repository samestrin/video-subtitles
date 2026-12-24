"""
test_check_report.py - The --check report and exit codes (epic 07 T5): snapshot tests for the
text report (summary line with counts by severity, findings grouped by check with time ranges
and the suggestions), the stable --json schema (version 1), and the exit codes: 0 clean
(info-only counts as clean), 1 with an error or warn finding, 2 on usage errors and bad PATH.

The snapshots run in a temp dir with relative paths, so they hold on any machine. No model
server and no network call.
"""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import video_subtitles
from video_subtitles import CheckAudio, EXIT_USAGE
from test_subtitle_check import CHECK_FIXTURES, FINDING_KEYS, FIXTURES, no_network, run_main

PAIRS = CHECK_FIXTURES / "translation"

SKIPPED_BARE = (
    "  past_media_end: skipped: no media duration\n"
    "  speech_hole: skipped: no audio\n"
    "  music_hole: skipped: no audio\n"
)

GOOD_REPORT = (
    "good.srt: 0 finding(s) (0 error, 0 warn, 0 info)\n"
    + SKIPPED_BARE
    + "  language_drift: skipped: language unknown\n"
)

OVERLAP_REPORT = (
    "overlap.srt: 1 finding(s) (0 error, 1 warn, 0 info)\n"
    "  overlap (1):\n"
    "    [warn] overlap 00:00:01,000 --> 00:00:05,500: cue 2 starts at 00:00:03,000, 1.000 s before cue 1 ends\n"
    + SKIPPED_BARE
    + "  language_drift: skipped: language unknown\n"
)

LOOP_IT_REPORT = (
    "loop.srt: 1 finding(s) (1 error, 0 warn, 0 info)\n"
    "  repeated_cues (1):\n"
    '    [error] repeated_cues 00:00:06,000 --> 00:00:29,800: cues 3-14 repeat "Thank you for watching."\n'
    "    try (template; alternative engine (Parakeet)): python video_subtitles.py '<your-video-file>' --api-url '<your-parakeet-url>' --language it --overwrite\n"
    "    try (template): python video_subtitles.py '<your-video-file>' --beam-size 1 --language it --overwrite --temperature 0.2\n"
    "  past_media_end: skipped: no media duration\n"
    "  speech_hole: skipped: no audio\n"
    "  music_hole: skipped: no audio\n"
)

PAIR_REPORT = (
    "source.es.srt: 0 finding(s) (0 error, 0 warn, 0 info)\n"
    "  past_media_end: skipped: no media duration\n"
    "  speech_hole: skipped: no audio\n"
    "  music_hole: skipped: no audio\n"
    "filler.en.srt: 0 finding(s) (0 error, 0 warn, 0 info)\n"
    "  past_media_end: skipped: no media duration\n"
    "  speech_hole: skipped: no audio\n"
    "  music_hole: skipped: no audio\n"
    "filler.en.srt (translation of source.es.srt): 1 finding(s) (0 error, 1 warn, 0 info)\n"
    "  filler (1):\n"
    '    [warn] filler 00:00:03,500 --> 00:00:20,500: 3 cues with different source lines all read "I don\'t understand."\n'
    "    try (template): python video_subtitles.py '<your-video-file>' --llm-model '<another-llm-model>' --overwrite --translate-to en\n"
    "    try (template): python video_subtitles.py '<your-video-file>' --llm-model '<another-llm-model>' --llm-url '<another-llm-url>' --overwrite --translate-to en\n"
)

# The translated file's own drift finding for cue 6 is left to the pair's wrong_language finding
WRONG_LANGUAGE_PAIR_REPORT = (
    "source.es.srt: 0 finding(s) (0 error, 0 warn, 0 info)\n"
    "  past_media_end: skipped: no media duration\n"
    "  speech_hole: skipped: no audio\n"
    "  music_hole: skipped: no audio\n"
    "wrong_language.en.srt: 0 finding(s) (0 error, 0 warn, 0 info)\n"
    "  past_media_end: skipped: no media duration\n"
    "  speech_hole: skipped: no audio\n"
    "  music_hole: skipped: no audio\n"
    "wrong_language.en.srt (translation of source.es.srt): 1 finding(s) (1 error, 0 warn, 0 info)\n"
    "  wrong_language (1):\n"
    '    [error] wrong_language 00:00:17,500 --> 00:00:20,500: cue 6 is not in English: "Mi ha detto che non voleva tornare mai più."\n'
    "    try (template): python video_subtitles.py '<your-video-file>' --language es --llm-model '<another-llm-model>' --overwrite --translate-to en\n"
    "    try (template): python video_subtitles.py '<your-video-file>' --language es --llm-model '<another-llm-model>' --llm-url '<another-llm-url>' --overwrite --translate-to en\n"
)

VIDEO_OVERLAP_REPORT = (
    "clip.srt: 1 finding(s) (0 error, 1 warn, 0 info)\n"
    "  overlap (1):\n"
    "    [warn] overlap 00:00:01,000 --> 00:00:05,500: cue 2 starts at 00:00:03,000, 1.000 s before cue 1 ends\n"
    "  speech_hole: skipped: no audio\n"
    "  music_hole: skipped: no audio\n"
    "  language_drift: skipped: language unknown\n"
)

# A video with only the translated file beside it: the pair is reported, skipped, under its own header
VIDEO_SKIPPED_PAIR_REPORT = (
    "clip.en.srt: 0 finding(s) (0 error, 0 warn, 0 info)\n"
    "  speech_hole: skipped: no audio\n"
    "  music_hole: skipped: no audio\n"
    "clip.en.srt (translation of an unknown source): 0 finding(s) (0 error, 0 warn, 0 info)\n"
    "  translation: skipped: no source file 'clip.es' next to 'clip.en.srt'\n"
)

# Suggested commands use the current invocation name at both development and installed runtimes.
PROG = video_subtitles.build_parser().prog
OVERLAP_REPORT = OVERLAP_REPORT.replace("python video_subtitles.py", PROG)
LOOP_IT_REPORT = LOOP_IT_REPORT.replace("python video_subtitles.py", PROG)
PAIR_REPORT = PAIR_REPORT.replace("python video_subtitles.py", PROG)
WRONG_LANGUAGE_PAIR_REPORT = WRONG_LANGUAGE_PAIR_REPORT.replace("python video_subtitles.py", PROG)
VIDEO_OVERLAP_REPORT = VIDEO_OVERLAP_REPORT.replace("python video_subtitles.py", PROG)


class ReportCase(unittest.TestCase):
    """Runs --check in a temp dir on copied fixtures, so report paths are plain file names."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="test_check_report_"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.old_cwd = os.getcwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, self.old_cwd)

    def copy(self, source, name=None):
        shutil.copy(source, self.dir / (name or Path(source).name))

    def run_check(self, argv):
        with no_network() as guards:
            code, out, err = run_main(argv)
        for guard in guards:
            guard.assert_not_called()
        return code, out, err


class TestTextReportSnapshots(ReportCase):
    def test_clean_file(self):
        self.copy(CHECK_FIXTURES / "good.srt")
        code, out, err = self.run_check(["good.srt", "--check"])
        self.assertEqual((code, out, err), (0, GOOD_REPORT, ""))

    def test_warn_finding_without_a_setting_fix_has_no_suggestions(self):
        self.copy(CHECK_FIXTURES / "overlap.srt")
        code, out, err = self.run_check(["overlap.srt", "--check"])
        self.assertEqual((code, out, err), (1, OVERLAP_REPORT, ""))

    def test_error_finding_italian_loop_suggests_parakeet_first(self):
        self.copy(CHECK_FIXTURES / "loop.srt")
        code, out, err = self.run_check(["loop.srt", "--check", "--language", "it"])
        self.assertEqual((code, out, err), (1, LOOP_IT_REPORT, ""))

    def test_translation_pair(self):
        self.copy(PAIRS / "source.es.srt")
        self.copy(PAIRS / "filler.en.srt")
        code, out, err = self.run_check(["source.es.srt", "--check", "--against", "filler.en.srt"])
        self.assertEqual((code, out, err), (1, PAIR_REPORT, ""))

    def test_translated_file_drift_is_not_reported_twice(self):
        self.copy(PAIRS / "source.es.srt")
        self.copy(PAIRS / "wrong_language.en.srt")
        code, out, err = self.run_check([
            "source.es.srt", "--check", "--against", "wrong_language.en.srt", "--language", "es", "--translate-to", "en",
        ])
        self.assertEqual((code, out, err), (1, WRONG_LANGUAGE_PAIR_REPORT, ""))

    def test_translated_file_drift_never_suggests_the_target_as_language(self):
        # No source file next to the video: the pair is skipped, so the translated file keeps its
        # drift finding, and the retry is the translation's, not a transcription in English
        self.copy(PAIRS / "wrong_language.en.srt", "clip.en.srt")
        (self.dir / "clip.mp4").write_bytes(b"dummy")
        audio = CheckAudio(skipped={"speech_hole": "skipped: no audio", "music_hole": "skipped: no audio"})
        with mock.patch.object(video_subtitles, "read_check_audio", return_value=audio), \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=40.0):
            code, out, err = self.run_check(["clip.mp4", "--check", "--json", "--language", "es", "--translate-to", "en"])
        self.assertEqual(code, 0, err)
        own = json.loads(out)["files"][0]
        self.assertEqual(own["path"], "clip.en.srt")
        (finding,) = own["findings"]
        self.assertEqual(finding["check"], "language_drift")
        commands = [record["command"] for record in own["suggestions"][finding["id"]]]
        self.assertEqual(commands, [
            f"{PROG} clip.mp4 --language es --llm-model '<another-llm-model>' --overwrite --translate-to en",
            f"{PROG} clip.mp4 --language es --llm-model '<another-llm-model>' "
            "--llm-url '<another-llm-url>' --overwrite --translate-to en",
        ])

    def test_video_with_no_source_file_reports_the_skipped_pair(self):
        self.copy(PAIRS / "filler.en.srt", "clip.en.srt")
        (self.dir / "clip.mp4").write_bytes(b"dummy")
        audio = CheckAudio(skipped={"speech_hole": "skipped: no audio", "music_hole": "skipped: no audio"})
        with mock.patch.object(video_subtitles, "read_check_audio", return_value=audio), \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=40.0):
            code, out, err = self.run_check(["clip.mp4", "--check", "--language", "es", "--translate-to", "en"])
        self.assertEqual((code, out, err), (0, VIDEO_SKIPPED_PAIR_REPORT, ""))

    def test_video_run_without_a_setting_fix_has_no_runnable_commands(self):
        self.copy(CHECK_FIXTURES / "overlap.srt", "clip.srt")
        (self.dir / "clip.mp4").write_bytes(b"dummy")
        audio = CheckAudio(skipped={"speech_hole": "skipped: no audio", "music_hole": "skipped: no audio"})
        with mock.patch.object(video_subtitles, "read_check_audio", return_value=audio), \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=40.0):
            code, out, err = self.run_check(["clip.mp4", "--check"])
        self.assertEqual((code, out, err), (1, VIDEO_OVERLAP_REPORT, ""))


class TestJsonSchema(ReportCase):
    def schema_check(self, data, expected_summary):
        self.assertEqual(set(data), {"version", "summary", "files"})
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["summary"], expected_summary)
        self.assertEqual(set(data["summary"]), {"error", "warn", "info"})
        for file_report in data["files"]:
            self.assertEqual(set(file_report) - {"source"}, {"path", "findings", "skipped", "suggestions"})
            self.assertIsInstance(file_report["path"], str)
            self.assertIsInstance(file_report["skipped"], dict)
            ids = set()
            for finding in file_report["findings"]:
                self.assertEqual(set(finding), FINDING_KEYS)
                self.assertIn(finding["severity"], ("error", "warn", "info"))
                self.assertIsInstance(finding["start"], float)
                self.assertIsInstance(finding["end"], float)
                self.assertIsInstance(finding["cues"], list)
                ids.add(finding["id"])
            self.assertEqual(set(file_report["suggestions"]), ids)
            for commands in file_report["suggestions"].values():
                self.assertIsInstance(commands, list)
                for record in commands:
                    self.assertEqual(set(record), {"command", "template", "label"})
                    self.assertIsInstance(record["command"], str)
                    self.assertIsInstance(record["template"], bool)
                    self.assertTrue(record["label"] is None or isinstance(record["label"], str))

    def test_schema_with_findings_and_empty_suggestions(self):
        self.copy(CHECK_FIXTURES / "overlap.srt")
        code, out, _ = self.run_check(["overlap.srt", "--check", "--json"])
        self.assertEqual(code, 1)
        data = json.loads(out)
        self.schema_check(data, {"error": 0, "warn": 1, "info": 0})
        (file_report,) = data["files"]
        self.assertNotIn("source", file_report)
        self.assertEqual(file_report["path"], "overlap.srt")
        self.assertEqual(file_report["suggestions"]["overlap:2"], [])

    def test_schema_clean_file(self):
        self.copy(CHECK_FIXTURES / "good.srt")
        code, out, _ = self.run_check(["good.srt", "--check", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.schema_check(data, {"error": 0, "warn": 0, "info": 0})
        self.assertEqual(data["files"][0]["findings"], [])
        self.assertEqual(data["files"][0]["suggestions"], {})

    def test_schema_pair_names_the_source_and_totals_the_summary(self):
        self.copy(PAIRS / "source.es.srt")
        self.copy(PAIRS / "filler.en.srt")
        code, out, _ = self.run_check(["source.es.srt", "--check", "--against", "filler.en.srt", "--json"])
        self.assertEqual(code, 1)
        data = json.loads(out)
        self.schema_check(data, {"error": 0, "warn": 1, "info": 0})
        pair = data["files"][-1]
        self.assertEqual(pair["source"], "source.es.srt")
        self.assertEqual(pair["path"], "filler.en.srt")
        self.assertEqual([f["check"] for f in pair["findings"]], ["filler"])

    def test_output_is_stable_across_runs(self):
        self.copy(CHECK_FIXTURES / "loop.srt")
        _, first, _ = self.run_check(["loop.srt", "--check", "--json", "--language", "it"])
        _, second, _ = self.run_check(["loop.srt", "--check", "--json", "--language", "it"])
        self.assertEqual(first, second)


class TestSecretsStayOut(ReportCase):
    """A key supplied with --check never reaches the report; the commands carry a placeholder."""

    ARGV = ["loop.srt", "--check", "--api-key", "SUPERSECRET123", "--llm-api-key", "OTHERKEY456"]

    def test_text_report_never_prints_the_keys(self):
        self.copy(CHECK_FIXTURES / "loop.srt")
        code, out, err = self.run_check(self.ARGV)
        self.assertEqual(code, 1)
        self.assertIn("try (template):", out)
        for secret in ("SUPERSECRET123", "OTHERKEY456"):
            self.assertNotIn(secret, out + err)
        self.assertIn("--api-key '<your-api-key>'", out)
        self.assertIn("--llm-api-key '<your-llm-api-key>'", out)

    def test_json_report_never_prints_the_keys(self):
        self.copy(CHECK_FIXTURES / "loop.srt")
        code, out, err = self.run_check([*self.ARGV, "--json"])
        self.assertEqual(code, 1)
        for secret in ("SUPERSECRET123", "OTHERKEY456"):
            self.assertNotIn(secret, out + err)
        (file_report,) = json.loads(out)["files"]
        commands = [r for records in file_report["suggestions"].values() for r in records]
        self.assertTrue(commands)
        for record in commands:
            self.assertIn("--api-key '<your-api-key>'", record["command"])
            self.assertTrue(record["template"])


class TestExitCodes(ReportCase):
    def test_clean_is_0(self):
        self.copy(CHECK_FIXTURES / "good.srt")
        for extra in ([], ["--json"]):
            with self.subTest(extra=extra):
                code, _, _ = self.run_check(["good.srt", "--check", *extra])
                self.assertEqual(code, 0)

    def test_info_only_is_clean(self):
        self.copy(FIXTURES / "lang_gate" / "es_short_english_song.srt", "song.es.srt")
        code, out, _ = self.run_check(["song.es.srt", "--check", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["summary"], {"error": 0, "warn": 0, "info": 1})
        (finding,) = data["files"][0]["findings"]
        self.assertEqual((finding["check"], finding["severity"]), ("language_drift", "info"))
        self.assertTrue(data["files"][0]["suggestions"][finding["id"]])

    def test_warn_or_error_is_1(self):
        for name in ("overlap.srt", "loop.srt"):
            with self.subTest(fixture=name):
                self.copy(CHECK_FIXTURES / name)
                for extra in ([], ["--json"]):
                    code, _, _ = self.run_check([name, "--check", *extra])
                    self.assertEqual(code, 1)

    def test_usage_errors_are_2(self):
        self.copy(CHECK_FIXTURES / "good.srt")
        cases = {
            "missing path": ["missing.srt", "--check"],
            "directory without videos": [".", "--check"],
            "generation flag": ["good.srt", "--check", "--overwrite"],
        }
        for name, argv in cases.items():
            with self.subTest(name=name):
                code, out, err = self.run_check(argv)
                self.assertEqual(code, EXIT_USAGE)
                self.assertEqual(out, "")
                self.assertTrue(err)


# Today's single-video report (clip.mp4 with clip.srt = overlap.srt), byte for byte, from before
# --check took a folder (epic 13 T2): the folder report must not change it
VIDEO_OVERLAP_JSON = """{
  "version": 1,
  "summary": {
    "error": 0,
    "warn": 1,
    "info": 0
  },
  "files": [
    {
      "path": "clip.srt",
      "findings": [
        {
          "id": "overlap:2",
          "check": "overlap",
          "severity": "warn",
          "start": 1.0,
          "end": 5.5,
          "cues": [
            1,
            2
          ],
          "evidence": "cue 2 starts at 00:00:03,000, 1.000 s before cue 1 ends"
        }
      ],
      "skipped": {
        "speech_hole": "skipped: no audio",
        "music_hole": "skipped: no audio",
        "language_drift": "skipped: language unknown"
      },
      "suggestions": {
        "overlap:2": []
      }
    }
  ]
}
"""

VIDEO_OVERLAP_TOON = """version: 1
summary:
  error: 0
  warn: 1
  info: 0
files[1]:
  - path: clip.srt
    findings[1]:
      - id: "overlap:2"
        check: overlap
        severity: warn
        start: 1.0
        end: 5.5
        cues[2]: 1,2
        evidence: "cue 2 starts at 00:00:03,000, 1.000 s before cue 1 ends"
    skipped:
      speech_hole: "skipped: no audio"
      music_hole: "skipped: no audio"
      language_drift: "skipped: language unknown"
    suggestions:
      overlap: []
"""

NO_AUDIO = CheckAudio(skipped={"speech_hole": "skipped: no audio", "music_hole": "skipped: no audio"})

# The three-video folder of epic 13 T1: a.mp4 cannot be read, b.mp4 has no subtitle files and
# c.mp4 has an overlap
FOLDER_REPORT = (
    "a.mp4: not checked: Cannot read 'a.srt': [Errno 13] Permission denied: 'a.srt'\n"
    "b.mp4: not checked: No subtitle files for 'b.mp4' in '.'.\n"
    "c.mp4: 1 finding(s) (0 error, 1 warn, 0 info)\n"
    + "".join("  " + line + "\n" for line in VIDEO_OVERLAP_REPORT.replace("clip.srt", "c.srt").splitlines())
    + "3 video(s): 1 checked, 1 with findings, 2 not checked\n"
)


class TestSingleVideoUnchanged(ReportCase):
    """A single video's report, text, JSON and TOON, is byte-identical to the one before folders."""

    def run_video(self, extra):
        self.copy(CHECK_FIXTURES / "overlap.srt", "clip.srt")
        (self.dir / "clip.mp4").write_bytes(b"dummy")
        with mock.patch.object(video_subtitles, "read_check_audio", return_value=NO_AUDIO), \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=40.0):
            return self.run_check(["clip.mp4", "--check", *extra])

    def test_text(self):
        self.assertEqual(self.run_video([]), (1, VIDEO_OVERLAP_REPORT, ""))

    def test_json(self):
        self.assertEqual(self.run_video(["--json"]), (1, VIDEO_OVERLAP_JSON, ""))
        self.assertEqual(self.run_video(["--axi", "--json"]), (1, VIDEO_OVERLAP_JSON, ""))

    def test_toon(self):
        self.assertEqual(self.run_video(["--axi"]), (1, VIDEO_OVERLAP_TOON, ""))


def documented_folder_report():
    """The folder report example in docs/check-report.md: the JSON block with a videos key."""
    text = (Path(video_subtitles.__file__).resolve().parent / "docs" / "check-report.md").read_text(encoding="utf-8")
    blocks = [json.loads(block) for block in text.split("```json\n")[1:] for block in [block.split("```")[0]]]
    (folder,) = [block for block in blocks if "videos" in block]
    return text, folder


class TestFolderReport(ReportCase):
    """--check DIR: the report grouped per video with a totals footer, and its exit code (epic 13 T2)."""

    def video(self, name, subtitle=None):
        (self.dir / name).write_bytes(b"dummy")
        if subtitle is not None:
            self.copy(CHECK_FIXTURES / subtitle, Path(name).stem + ".srt")

    def run_folder(self, extra, unreadable=(), duration=40.0):
        real_open = Path.open

        def deny(path, *args, **kwargs):
            if path in unreadable:
                raise PermissionError(13, "Permission denied", str(path))
            return real_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", deny), \
                mock.patch.object(video_subtitles, "read_check_audio", return_value=NO_AUDIO), \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=duration):
            return self.run_check([".", "--check", *extra])

    def three_videos(self, extra):
        self.video("a.mp4", "good.srt")
        self.video("b.mp4")
        self.video("c.mp4", "overlap.srt")
        return self.run_folder(extra, unreadable={Path("a.srt")})

    def test_text_report_groups_per_video_with_a_totals_footer(self):
        self.assertEqual(self.three_videos([]), (1, FOLDER_REPORT, ""))

    def test_footer_counts(self):
        cases = {
            "all clean": ({"a.mp4": "good.srt", "b.mp4": "good.srt"}, 0,
                          "2 video(s): 2 checked, 0 with findings, 0 not checked"),
            "one with findings": ({"a.mp4": "good.srt", "b.mp4": "overlap.srt"}, 1,
                                  "2 video(s): 2 checked, 1 with findings, 0 not checked"),
            "one not checked": ({"a.mp4": "good.srt", "b.mp4": None}, 1,
                                "2 video(s): 1 checked, 0 with findings, 1 not checked"),
        }
        for name, (videos, expected_code, footer) in cases.items():
            with self.subTest(name=name):
                for path in self.dir.iterdir():
                    path.unlink()
                for video, subtitle in videos.items():
                    self.video(video, subtitle)
                code, out, err = self.run_folder([])
                self.assertEqual((code, err), (expected_code, ""))
                self.assertEqual(out.splitlines()[-1], footer)

    def test_info_only_video_is_clean_and_has_no_findings_in_the_footer(self):
        self.video("a.mp4")
        self.copy(FIXTURES / "lang_gate" / "es_short_english_song.srt", "a.es.srt")
        code, out, err = self.run_folder([], duration=120.0)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("a.mp4: 1 finding(s) (0 error, 0 warn, 1 info)\n", out)
        self.assertEqual(out.splitlines()[-1], "1 video(s): 1 checked, 0 with findings, 0 not checked")

    def test_folder_json_matches_the_documented_shape(self):
        code, out, err = self.three_videos(["--json"])
        self.assertEqual((code, err), (1, ""))
        data = json.loads(out)
        text, documented = documented_folder_report()
        self.assertEqual(list(data), list(documented))
        self.assertEqual(set(data["summary"]), set(documented["summary"]))
        documented_video_keys = {tuple(video) for video in documented["videos"]}
        self.assertEqual(len(documented_video_keys), 1)
        self.assertEqual([tuple(video) for video in data["videos"]], [*documented_video_keys] * 3)
        self.assertEqual({type(video["error"]) for video in documented["videos"]}, {str, type(None)})
        file_keys = {key for file in documented["files"] for key in file}
        for video in data["videos"]:
            self.assertTrue(video["error"] is None or isinstance(video["error"], str))
            self.assertEqual(set(video["summary"]), set(documented["summary"]))
            for file in video["files"]:
                self.assertLessEqual(set(file), file_keys)
        # files is every file report of every video, in video order; summary totals them
        self.assertEqual(data["files"], [file for video in data["videos"] for file in video["files"]])
        for severity in data["summary"]:
            self.assertEqual(data["summary"][severity], sum(v["summary"][severity] for v in data["videos"]))
        for field in ("videos", "videos[].path", "videos[].error", "videos[].summary", "videos[].files"):
            self.assertIn(f"| `{field}` |", text)

    def test_folder_toon_projects_every_videos_files(self):
        code, out, err = self.three_videos(["--axi"])
        self.assertEqual((code, err), (1, ""))
        self.assertIn("videos[3]:", out)
        # The checked video's file is projected like the top-level files: suggestions by check type
        lines = out.splitlines()
        self.assertEqual(lines.count("      overlap: []"), 1)  # top-level files entry
        self.assertEqual(lines.count("          overlap: []"), 1)  # videos[].files entry
        self.assertNotIn('"overlap:2": []', out)

    def test_retry_commands_write_to_the_videos_mirrored_output_folder(self):
        # library --check --output-dir subs reads subs/s01/e01.srt, so its retry must write there too
        (self.dir / "library" / "s01").mkdir(parents=True)
        (self.dir / "library" / "s01" / "e01.mp4").write_bytes(b"dummy")
        (self.dir / "subs" / "s01").mkdir(parents=True)
        shutil.copy(CHECK_FIXTURES / "loop.srt", self.dir / "subs" / "s01" / "e01.srt")
        with mock.patch.object(video_subtitles, "read_check_audio", return_value=NO_AUDIO), \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=40.0):
            code, out, err = self.run_check(
                ["library", "--check", "--output-dir", "subs", "--language", "it", "--json"]
            )
        self.assertEqual((code, err), (1, ""))
        [video] = json.loads(out)["videos"]
        self.assertEqual(video["files"][0]["path"], os.path.join("subs", "s01", "e01.srt"))
        commands = [r["command"] for records in video["files"][0]["suggestions"].values() for r in records]
        self.assertTrue(commands)
        for command in commands:
            self.assertIn(f"--output-dir {os.path.join('subs', 's01')} ", command)
            self.assertIn(os.path.join("library", "s01", "e01.mp4"), command)

    def test_exit_codes(self):
        self.video("a.mp4", "good.srt")
        self.assertEqual(self.run_folder([])[0], 0)
        self.video("b.mp4")
        self.assertEqual(self.run_folder([])[0], 1)
        self.assertEqual(self.run_folder(["--overwrite"])[0], EXIT_USAGE)


if __name__ == "__main__":
    unittest.main()