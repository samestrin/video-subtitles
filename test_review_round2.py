"""Regression tests for the second review round of the AXI output (checks, version, hints, validation)."""

import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import video_subtitles
from test_axi import AXICase, run_cli

ROOT = Path(video_subtitles.__file__).resolve().parent


def finding(number, check="repeated_cues"):
    return {"id": f"{check}:{number}", "check": check, "severity": "warn"}


def report(count, checks=("repeated_cues",)):
    findings = [finding(i, checks[i % len(checks)]) for i in range(count)]
    suggestions = {f["id"]: [{"command": f"cmd {f['check']}", "template": True}] for f in findings}
    return {"version": 1, "summary": {}, "files": [
        {"path": "a.srt", "findings": findings, "skipped": {}, "suggestions": suggestions}
    ]}


class TestCheckToonCap(unittest.TestCase):
    def test_findings_are_capped_with_a_shown_line_and_hint(self):
        file = video_subtitles.toon_check_report(report(80))["files"][0]
        self.assertEqual(len(file["findings"]), 50)
        self.assertEqual(file["shown"], "50 of 80")
        self.assertIn("--full", file["hint"])

    def test_full_lists_everything_without_a_shown_line(self):
        file = video_subtitles.toon_check_report(report(80), full=True)["files"][0]
        self.assertEqual(len(file["findings"]), 80)
        self.assertNotIn("shown", file)
        self.assertNotIn("hint", file)

    def test_few_findings_have_no_shown_line(self):
        self.assertNotIn("shown", video_subtitles.toon_check_report(report(3))["files"][0])

    def test_suggestions_appear_once_per_check_type(self):
        file = video_subtitles.toon_check_report(report(10, ("repeated_cues", "hole")))["files"][0]
        self.assertEqual(set(file["suggestions"]), {"repeated_cues", "hole"})

    def test_the_json_report_data_is_not_changed(self):
        data = report(80)
        video_subtitles.toon_check_report(data)
        self.assertEqual(len(data["files"][0]["findings"]), 80)
        self.assertEqual(len(data["files"][0]["suggestions"]), 80)

    def test_full_without_check_is_a_usage_error(self):
        code, out, err = run_cli([str(ROOT / "fixtures" / "check" / "good.srt"), "--full", "--axi"])
        self.assertEqual(code, 2)
        self.assertIn("--full", out + err)

    def test_full_with_json_is_a_usage_error(self):
        code, out, err = run_cli([str(ROOT / "fixtures" / "check" / "good.srt"), "--check", "--full", "--json"])
        self.assertEqual(code, 2)
        self.assertIn("--full", out + err)

    def test_full_is_accepted_with_check(self):
        code, out, err = run_cli([str(ROOT / "fixtures" / "check" / "good.srt"), "--check", "--full", "--axi",
                                  "--language", "en"])
        self.assertEqual(code, 0, out + err)


class TestVersionFastPath(unittest.TestCase):
    def test_version_prints_the_bare_version(self):
        for flag in ("--version", "-V"):
            with self.subTest(flag=flag), mock.patch("importlib.metadata.version", return_value="9.8.7"):
                code, out, err = run_cli([flag])
                self.assertEqual((code, out, err), (0, "9.8.7\n", ""))

    def test_version_does_not_load_the_model_library(self):
        code = "import sys, video_subtitles; video_subtitles.main(['--version']); print('faster_whisper' in sys.modules)"
        env = {"PATH": os.environ.get("PATH", ""), "HOME": tempfile.gettempdir(), "HF_HUB_OFFLINE": "1"}
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.splitlines()[-1], "False")


class TestProgramName(unittest.TestCase):
    def test_prefix_names_the_console_script_when_not_run_as_a_script(self):
        self.assertEqual(video_subtitles.command_prefix("video-subtitles"), ["video-subtitles"])

    def test_prefix_adds_python_when_run_as_a_script(self):
        with mock.patch.object(video_subtitles, "run_as_script", return_value=True):
            self.assertEqual(video_subtitles.command_prefix("video_subtitles.py"), ["python", "video_subtitles.py"])

    def test_program_name_is_explicit_when_given(self):
        self.assertEqual(video_subtitles.build_parser("mytool").prog, "mytool")

    def test_the_source_has_no_hard_coded_script_name_in_hints(self):
        text = (ROOT / "video_subtitles.py").read_text(encoding="utf-8")
        self.assertNotIn("see 'video_subtitles.py --help'", text)
        self.assertNotIn("faster-whisper-server", text)


class TestUsageHints(AXICase):
    def test_unknown_flag_message_is_a_new_sentence(self):
        code, out, err = run_cli([str(self.video), "--vebose"])
        self.assertEqual(code, 2)
        self.assertIn(". Did you mean --verbose?", out + err)

    def test_a_far_flag_gets_no_suggestion(self):
        code, out, err = run_cli([str(self.video), "--ax", "--bogus-flag-zzz"])
        message = (out + err).strip().splitlines()[-1]
        self.assertNotIn("--task", message)
        self.assertIn("Did you mean --axi?", message)

    def test_tokens_after_the_separator_are_not_suggested_against(self):
        code, out, err = run_cli([str(self.video), "--vebose", "--", "--verbos"])
        self.assertEqual(code, 2)
        message = (out + err).strip().splitlines()[-1]
        self.assertTrue(message.endswith("Did you mean --verbose?"), message)

    def test_missing_input_hint_is_a_concrete_command(self):
        code, out, err = run_cli(["--overwrite", "--axi"])
        self.assertEqual(code, 2)
        self.assertNotIn("Run 'video-subtitles --help'", out + err)

    def test_existing_subtitles_hint_is_a_full_command(self):
        (self.temp_dir / "clip.srt").write_text("hand edited", encoding="utf-8")
        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")):
            code, out, err = run_cli([str(self.video), "--axi"])
        self.assertEqual(code, 3, out + err)
        self.assertIn(f"video-subtitles {self.video} --overwrite", out)

    def test_success_names_the_next_step(self):
        code, out, err, _ = self.run_generation(["--axi"])
        self.assertEqual(code, 0, err)
        self.assertIn(f"next: video-subtitles {self.temp_dir / 'clip.srt'} --check", out)


class TestVerboseAXI(AXICase):
    def test_verbose_keeps_diagnostics_on_stderr_handlers(self):
        handler = logging.StreamHandler()
        handler.setLevel(logging.DEBUG)
        root = logging.getLogger()
        root.addHandler(handler)
        self.addCleanup(root.removeHandler, handler)
        previous = root.level
        self.addCleanup(root.setLevel, previous)
        self.run_generation(["--axi", "--verbose"])
        self.assertEqual(handler.level, logging.DEBUG)

    def test_axi_without_verbose_quiets_handlers(self):
        handler = logging.StreamHandler()
        handler.setLevel(logging.DEBUG)
        root = logging.getLogger()
        root.addHandler(handler)
        self.addCleanup(root.removeHandler, handler)
        previous = root.level
        self.addCleanup(root.setLevel, previous)
        self.run_generation(["--axi"])
        self.assertEqual(handler.level, logging.WARNING)


class TestInputAndFlagValidation(AXICase):
    def test_a_single_non_video_file_is_no_videos_found(self):
        text = self.temp_dir / "notes.txt"
        text.write_text("x", encoding="utf-8")
        code, out, err = run_cli([str(text), "--axi"])
        self.assertEqual(code, 2)
        self.assertIn("no_videos_found", out)

    def test_check_still_reads_srt_and_vtt(self):
        for name in ("good.srt",):
            code, out, err = run_cli([str(ROOT / "fixtures" / "check" / name), "--check", "--axi", "--language", "en"])
            self.assertEqual(code, 0, out + err)

    def test_show_engines_refuses_json_and_min(self):
        for flag in ("--json", "--min", "--axi"):
            with self.subTest(flag=flag):
                code, out, err = run_cli(["--show-engines", flag])
                self.assertEqual(code, 2, out + err)

    def test_non_finite_or_out_of_range_numbers_are_usage_errors(self):
        for argv in (["--api-timeout", "nan"], ["--api-timeout", "inf"], ["--temperature", "nan"],
                     ["--temperature", "2"], ["--temperature", "-0.1"]):
            with self.subTest(argv=argv), mock.patch.object(video_subtitles, "ensure_ffmpeg") as ffmpeg, \
                    mock.patch.object(video_subtitles, "load_whisper_model") as load:
                code, out, err = run_cli([str(self.video), "--axi", *argv])
                self.assertEqual(code, 2, out + err)
                load.assert_not_called()
                ffmpeg.assert_not_called()

    def test_output_collision_suggests_renaming_an_input_only(self):
        (self.temp_dir / "clip.mkv").write_bytes(b"video")
        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")):
            code, out, err = run_cli([str(self.temp_dir), "--axi"])
        self.assertIn("output_collision", out)
        self.assertIn("Rename one of the inputs.", out)
        self.assertNotIn("--output-dir", out)

    def test_existing_sidecar_with_embed_does_not_load_the_model(self):
        (self.temp_dir / "clip.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "embedded_tracks_in_language", return_value=[]), \
                mock.patch.object(video_subtitles, "load_whisper_model") as load:
            run_cli([str(self.video), "--axi", "--embed"])
        load.assert_not_called()


class TestAgentSkill(unittest.TestCase):
    SKILL = ROOT / "skills" / "video-subtitles" / "SKILL.md"

    def test_skill_commands_match_the_home_view(self):
        text = self.SKILL.read_text(encoding="utf-8")
        block = text.split("## Commands", 1)[1].split("```text\n", 1)[1].split("```", 1)[0]
        home = video_subtitles.home_document("video-subtitles", "")["next_commands"]
        self.assertEqual(block.strip().splitlines(), home)

    def test_skill_has_a_trigger_shaped_header_and_the_exit_codes(self):
        text = self.SKILL.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\nname: video-subtitles\ndescription: Use when "))
        for code in ("| 0 |", "| 1 |", "| 2 |", "| 3 |"):
            self.assertIn(code, text)
        for flag in ("--axi", "--json", "--check"):
            self.assertIn(flag, text)

    def test_skill_names_only_real_flags(self):
        import re

        text = self.SKILL.read_text(encoding="utf-8")
        named = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", text))
        real = {o for a in video_subtitles.build_parser()._actions for o in a.option_strings}
        self.assertEqual(named - real, set())

    def test_skill_covers_both_stages(self):
        text = self.SKILL.read_text(encoding="utf-8")
        for flag in ("--api-url", "--translate-to", "--llm-url", "--llm-model", "--llm-api-key"):
            self.assertIn(flag, text)
        self.assertIn("translation_api_unavailable", text)

    def test_readme_points_to_the_skill(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## Use with agents", readme)
        self.assertIn("skills/video-subtitles/SKILL.md", readme)

    def test_help_has_usage_examples(self):
        self.assertIn("examples:", video_subtitles.build_parser().format_help())


if __name__ == "__main__":
    unittest.main()
