"""Behavior regressions for the review findings before the next release."""

import contextlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
import wave

import video_subtitles
from video_subtitles import SubtitleCue

from test_axi import parse_error_toon, run_cli


class ReviewCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / "clip.mp4"
        self.video.write_bytes(b"video")

    def generate(self, extra=None, video=None, axi=True, **patches):
        values = {
            "ensure_ffmpeg": None,
            "embedded_tracks_in_language": [],
            "load_whisper_model": (None, "cpu", "int8"),
        }
        values.update(patches)
        with contextlib.ExitStack() as stack:
            mocks = {}
            for name, value in values.items():
                kwargs = {"return_value": value} if not isinstance(value, BaseException) else {"side_effect": value}
                mocks[name] = stack.enter_context(mock.patch.object(video_subtitles, name, **kwargs))
            if "transcribe_video_file" not in mocks:
                result = video_subtitles.TranscriptionResult(
                    video or self.video, "en", 0.99, 2.0, [SubtitleCue(1, 0.0, 1.0, ["Hello"])]
                )
                mocks["transcribe_video_file"] = stack.enter_context(
                    mock.patch.object(video_subtitles, "transcribe_video_file", return_value=result)
                )
            code, out, err = run_cli(
                [str(video or self.video), *(["--axi"] if axi else []), *(extra or [])], terminal=True
            )
        return code, out, err, mocks


class TestGenerationRegressions(ReviewCase):
    def test_reused_source_is_never_rewritten_without_overwrite(self):
        source = self.root / "clip.en.srt"
        source.write_text("1\n00:00:00,000 --> 00:00:00,010\nHello\n", encoding="utf-8")
        before = source.read_bytes()
        with mock.patch.object(video_subtitles, "check_llm_api", return_value=True), \
                mock.patch.object(video_subtitles, "repair_caption_holes", side_effect=AssertionError("reused cues repaired")), \
                mock.patch.object(video_subtitles, "translate_cues", side_effect=RuntimeError("translation failed")) as translate:
            code, out, err, mocks = self.generate([
                "--language", "en", "--translate-to", "fr", "--llm-url", "http://llm", "--llm-model", "translator"
            ])
        self.assertNotEqual(code, 0)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(translate.call_args.args[0][0].end, 0.01)
        mocks["transcribe_video_file"].assert_not_called()

    def test_finished_video_refuses_before_engine_and_llm_setup(self):
        (self.root / "clip.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nDone\n", encoding="utf-8")
        code, out, err, mocks = self.generate(["--json"], load_whisper_model=AssertionError("model loaded"))
        self.assertEqual(code, 3)
        self.assertEqual(json.loads(out)["error"]["code"], "subtitles_exist")
        mocks["load_whisper_model"].assert_not_called()
        mocks["transcribe_video_file"].assert_not_called()

    def test_finished_video_refuses_before_remote_health_check(self):
        (self.root / "clip.srt").write_text("done", encoding="utf-8")
        with mock.patch.object(video_subtitles, "check_remote_api_health") as health:
            code, out, err, mocks = self.generate(["--api-url", "http://whisper"])
        self.assertEqual(code, 3)
        health.assert_not_called()

    def test_finished_embedded_track_refuses_before_engine_setup(self):
        code, out, err, mocks = self.generate(
            ["--language", "en"], embedded_tracks_in_language=[(2, 3)],
            load_whisper_model=AssertionError("model loaded"),
        )
        self.assertEqual(code, 3)
        self.assertIn("embedded track #2 (counting subtitle streams from 1; ffprobe stream index 3)", out)
        mocks["load_whisper_model"].assert_not_called()
        mocks["transcribe_video_file"].assert_not_called()

    def test_embed_records_only_returned_paths(self):
        with mock.patch.object(video_subtitles, "embed_subtitles_into_container", return_value=None):
            code, out, err, _ = self.generate(["--embed"])
        self.assertEqual(code, 0, err)
        paths = [line["path"] for line in self._toon_rows(out)]
        self.assertNotIn("None", paths)
        self.assertEqual(paths, [str(self.root / "clip.srt")])

    def test_embed_min_prints_only_actual_paths(self):
        with mock.patch.object(video_subtitles, "embed_subtitles_into_container", return_value=None):
            code, out, err, _ = self.generate(["--embed", "--min"])
        self.assertEqual(out.splitlines(), [str(self.root / "clip.srt")])

    def test_min_noop_has_definitive_empty_state(self):
        (self.root / "clip.srt").write_text("done", encoding="utf-8")
        (self.root / "clip_subtitled.mp4").write_bytes(b"done")
        code, out, err, mocks = self.generate(["--embed", "--min"], embedded_tracks_in_language=[(2, 3)])
        self.assertEqual(code, 0)
        self.assertTrue(out.strip())
        self.assertIn("No output files", out)
        mocks["load_whisper_model"].assert_not_called()
        mocks["embedded_tracks_in_language"].assert_not_called()

    def test_axi_suppresses_dependency_info_logs(self):
        root = logging.getLogger()
        old_level = root.level
        self.addCleanup(root.setLevel, old_level)
        root.setLevel(logging.INFO)
        (self.root / "clip.srt").write_text("done", encoding="utf-8")
        code, out, err, _ = self.generate()
        self.assertEqual(root.level, logging.WARNING)
        for handler in root.handlers:
            self.assertGreaterEqual(handler.level, logging.WARNING)

    def test_model_load_error_does_not_leak_upstream_text(self):
        code, out, err, _ = self.generate(load_whisper_model=RuntimeError("secret huggingface response"))
        self.assertEqual(code, 1)
        self.assertNotIn("secret huggingface response", out + err)
        self.assertIn("model_load_failed", out)

    def test_model_load_error_names_its_cause_in_human_mode(self):
        with mock.patch.dict(os.environ, {video_subtitles.OUTPUT_ENV: "human"}), \
                self.assertLogs("video_subtitles", level="ERROR") as logs:
            code, out, err, _ = self.generate(axi=False, load_whisper_model=ValueError("Invalid model size 'tiny.x'"))
        self.assertEqual(code, 1)
        errors = [r for r in logs.records if r.levelno >= logging.ERROR]
        self.assertEqual(
            [r.getMessage() for r in errors], ["Failed to load the Whisper model: Invalid model size 'tiny.x'"]
        )
        self.assertFalse(errors[0].exc_info)

    def test_verbose_logs_the_model_load_cause_with_traceback_in_every_mode(self):
        for output, axi in (("human", False), ("axi", True)):
            with self.subTest(output=output), \
                    mock.patch.dict(os.environ, {video_subtitles.OUTPUT_ENV: output}), \
                    self.assertLogs("video_subtitles", level="ERROR") as logs:
                code, out, err, _ = self.generate(
                    ["--verbose"], axi=axi, load_whisper_model=OSError("No space left on device")
                )
            self.assertEqual(code, 1)
            causes = [r for r in logs.records if "No space left on device" in r.getMessage()]
            self.assertEqual(len(causes), 1, [r.getMessage() for r in logs.records])
            self.assertIsInstance(causes[0].exc_info[1], OSError)
            if axi:
                error = parse_error_toon(out)
                self.assertEqual(error["code"], "model_load_failed")
                self.assertEqual(error["message"], "Failed to load the Whisper model.")

    def test_processing_error_does_not_leak_os_path_details(self):
        code, out, err, _ = self.generate(transcribe_video_file=PermissionError(13, "denied", "/private/file.tmp"))
        self.assertEqual(code, 1)
        self.assertNotIn("/private/file.tmp", out + err)
        self.assertNotIn("Errno 13", out + err)

    def test_ignored_engines_file_is_a_warning(self):
        config = self.root / "engines.yaml"
        config.write_text("default: whisper\n", encoding="utf-8")
        with self.assertLogs(level="WARNING") as logs:
            with mock.patch.object(video_subtitles, "check_remote_api_health", return_value=True):
                code, out, err, _ = self.generate(["--model", "small", "--engines-file", str(config)])
        self.assertEqual(code, 0, out + err)
        self.assertTrue(any("Ignoring" in line for line in logs.output))

    def test_translate_task_engines_warning_reaches_axi_stderr(self):
        with self.assertLogs(level="WARNING") as logs:
            code, out, err, _ = self.generate(["--task", "translate", "--language", "en"])
        self.assertEqual(code, 0, out + err)
        self.assertTrue(any("Ignoring" in line for line in logs.output))

    def test_human_summary_counts_refused_videos_in_the_requested_total(self):
        other = self.root / "other.mp4"
        other.write_bytes(b"video")
        (self.root / "clip.srt").write_text("done", encoding="utf-8")
        (self.root / "other.srt").write_text("done", encoding="utf-8")
        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "embedded_tracks_in_language", return_value=[]), \
                mock.patch.object(video_subtitles, "load_whisper_model") as load, \
                self.assertLogs(video_subtitles.logger, level="INFO") as logs:
            code, out, err = run_cli([str(self.root)], terminal=True)
        self.assertEqual(code, 3)
        self.assertIn("Successfully processed 0/2 file(s), refused 2", "\n".join(logs.output))
        load.assert_not_called()

    def test_same_stem_batch_collision_is_usage_error(self):
        (self.root / "clip.mkv").write_bytes(b"video")
        code, out, err, mocks = self.generate(video=self.root)
        self.assertEqual(code, 2, out + err)
        self.assertIn("output_collision", out)
        mocks["load_whisper_model"].assert_not_called()

    @staticmethod
    def _toon_rows(text):
        rows = []
        for line in text.splitlines():
            if line.startswith("  /"):
                cells = next(__import__("csv").reader([line.strip()]))
                rows.append(dict(zip(("path", "language", "cues", "duration", "engine"), cells)))
        return rows


class TestCliRegressions(ReviewCase):
    def test_version_fast_paths(self):
        with mock.patch("importlib.metadata.version", return_value="9.8.7") as version:
            for flag in ("--version", "-V"):
                code, out, err = run_cli([flag], terminal=True)
                self.assertEqual((code, err), (0, ""))
                self.assertIn("9.8.7", out)
        version.assert_called_with("video-subtitles")

    def test_no_arguments_is_a_read_only_home_view(self):
        with mock.patch.object(video_subtitles, "_stdout_is_terminal", return_value=False):
            code, out, err = run_cli([], terminal=False)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("bin:", out)
        self.assertIn("description:", out)
        self.assertIn("next_commands", out)

    def test_home_view_honors_human_mode(self):
        with mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_OUTPUT": "human"}):
            code, out, err = run_cli([], terminal=False)
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn("next_commands", out)
        self.assertIn("Next:\n", out)
        self.assertIn("--check", out)

    def test_home_view_bin_is_absolute_and_commands_are_runnable_as_printed(self):
        with mock.patch.object(video_subtitles, "_stdout_is_terminal", return_value=False):
            code, out, err = run_cli([], terminal=False)
        bin_line = next(line for line in out.splitlines() if line.startswith("bin: "))
        bin_path = bin_line[len("bin: "):]
        self.assertTrue(bin_path.startswith(("/", "~")), bin_path)
        self.assertNotIn("sys.argv", out)

    def test_nonempty_invocation_without_input_is_a_usage_error(self):
        for argv in (["--check"], ["--overwrite"], ["--embed"]):
            with self.subTest(argv=argv):
                code, out, err = run_cli(argv, terminal=False)
                self.assertEqual(code, 2)
                self.assertIn("input", out + err)

    def test_version_after_an_input_does_not_transcribe(self):
        with mock.patch.object(video_subtitles, "load_whisper_model") as load, \
                mock.patch("importlib.metadata.version", return_value="9.8.7"):
            code, out, err = run_cli([str(self.video), "--version"], terminal=True)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("9.8.7", out)
        load.assert_not_called()

    def test_unknown_option_suggests_closest_flag(self):
        for argv in (["--overwrit"], ["--axi", "--overwrit"]):
            code, out, err = run_cli(argv, terminal="--axi" not in argv)
            self.assertEqual(code, 2)
            self.assertIn("--overwrite", out + err)

    def test_unmatched_quote_in_unknown_option_is_a_structured_error(self):
        code, out, err = run_cli(["--axi", "--bad'"], terminal=True)
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", out)
        self.assertNotIn("Traceback", out + err)

    def test_program_name_comes_from_invocation(self):
        with mock.patch.object(__import__("sys"), "argv", ["/opt/bin/video-subtitles"]):
            parser = video_subtitles.build_parser()
        self.assertEqual(parser.prog, "video-subtitles")
        code, out, err = run_cli([str(self.video), "--help"], terminal=True)
        self.assertNotIn("video_subtitles.py", out)

    def test_check_suggestions_use_console_script_and_exclude_axi(self):
        subtitle = self.root / "clip.srt"
        subtitle.write_text("1\n00:00:00,000 --> 00:00:01,000\nSame\n2\n00:00:01,000 --> 00:00:02,000\nSame\n3\n00:00:02,000 --> 00:00:03,000\nSame\n", encoding="utf-8")
        code, out, err = run_cli([str(subtitle), "--check", "--axi", "--json"], terminal=True)
        self.assertEqual(code, 1)
        data = json.loads(out)
        commands = [s["command"] for f in data["files"] for finding in f["findings"] for s in f["suggestions"].get(finding["id"], [])]
        self.assertTrue(commands)
        self.assertTrue(all(not c.startswith("python ") for c in commands), commands)
        self.assertTrue(all("--axi" not in c for c in commands), commands)

    def test_source_check_suggestions_keep_the_interpreter_prefix(self):
        args = video_subtitles.build_parser().parse_args([])
        with mock.patch.object(__import__("sys"), "argv", ["video_subtitles.py"]), \
                mock.patch.object(__import__("sys"), "executable", "/opt/python/bin/python"):
            record = video_subtitles.retry_command({"beam_size": 1}, args, set(), self.video)
        self.assertEqual(
            record["command"],
            f"python video_subtitles.py {self.video} --beam-size 1 --overwrite",
        )

    def test_unreadable_directory_reports_permission_error(self):
        with mock.patch.object(video_subtitles, "discover_video_files", side_effect=PermissionError("Permission denied")):
            code, out, err, _ = self.generate(video=self.root)
        self.assertEqual(code, 2)
        self.assertIn("input_unreadable", out)

    def test_check_show_engines_is_refused(self):
        code, out, err = run_cli([str(self.video), "--check", "--show-engines", "--axi"], terminal=True)
        self.assertEqual(code, 2)
        self.assertIn("cannot be combined", out)

    def test_api_timeout_default_appears_once(self):
        code, out, err = run_cli(["--help"], terminal=True)
        self.assertEqual(out.count("default: 600.0"), 1)

    def test_missing_input_and_empty_directory_are_usage_errors(self):
        empty = self.root / "empty"
        empty.mkdir()
        for target in (self.root / "missing.mp4", empty):
            code, out, err, _ = self.generate(video=target)
            self.assertEqual(code, 2, target)

    def test_empty_arrays_decode_with_official_toon_cli(self):
        encoded = video_subtitles.encode_toon({"files": [], "summary": {"videos": 0}})
        npx = shutil.which("npx")
        if not npx:
            self.skipTest("official TOON CLI requires npx")
        result = subprocess.run(
            [npx, "--yes", "@toon-format/cli@4.4.0", "--decode", "--strict"],
            input=encoded, capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"files": [], "summary": {"videos": 0}})


class TestCheckOfflineToggle(ReviewCase):
    # conftest.py replaces load_music_tagger in every other test
    real_tagger_loader = True

    def test_check_does_not_toggle_huggingface_offline_mode(self):
        from huggingface_hub.utils import LocalEntryNotFoundError

        (self.root / "clip.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        wav = self.root / "audio.wav"
        with wave.open(str(wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\0\0" * 16000)
        observed = []

        def cache_lookup(*args, **kwargs):
            observed.append((os.environ.get("HF_HUB_OFFLINE"), kwargs["local_files_only"]))
            raise LocalEntryNotFoundError("not in the cache")

        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.dict(video_subtitles._MUSIC_TAGGERS, clear=True), \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=1.0), \
                mock.patch.object(video_subtitles, "extract_audio_track", return_value=contextlib.nullcontext(wav)), \
                mock.patch.object(video_subtitles, "detect_speech_regions", return_value=[]), \
                mock.patch("huggingface_hub.hf_hub_download", side_effect=cache_lookup):
            os.environ.pop("HF_HUB_OFFLINE", None)
            code, out, err = run_cli([str(self.video), "--check", "--json"], terminal=True)
            self.assertNotIn("HF_HUB_OFFLINE", os.environ)
        self.assertEqual(code, 0, out + err)
        # Read at the model-cache lookup: a toggle restored before run_check returns is seen too
        self.assertEqual(observed, [(None, True)])


if __name__ == "__main__":
    unittest.main()
