"""Behavior tests for the main CLI's AXI output mode (review follow-up)."""

import contextlib
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import video_subtitles
from video_subtitles import SubtitleCue


class OutputCapture(io.StringIO):
    def __init__(self, terminal=False):
        super().__init__()
        self.terminal = terminal

    def isatty(self):
        return self.terminal


def run_cli(argv, terminal=False):
    out, err = OutputCapture(terminal), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = video_subtitles.main(argv)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def toon_value(token):
    token = token.strip()
    if token.startswith('"'):
        return json.loads(token)
    if token == "null":
        return None
    if token == "true":
        return True
    if token == "false":
        return False
    if re.fullmatch(r"-?\d+", token):
        return int(token)
    if re.fullmatch(r"-?(?:\d+\.\d*|\d*\.\d+)(?:e[+-]?\d+)?", token, re.I):
        return float(token)
    return token


def parse_generation_toon(text):
    """Decode the generation result's tabular files and nested summary."""
    lines = text.splitlines()
    if not lines or not (lines[0].startswith("files[") or lines[0] == "files: []"):
        raise AssertionError(f"not a generation TOON result: {text!r}")
    if lines[0] == "files: []":
        count = 0
    else:
        match = re.fullmatch(r"files\[(\d+)]\{path,language,cues,duration,engine}:", lines[0])
        if not match:
            raise AssertionError(f"unexpected files header: {lines[0]!r}")
        count = int(match.group(1))
    files = []
    for line in lines[1:count + 1]:
        if not line.startswith("  "):
            raise AssertionError(f"bad TOON row indentation: {line!r}")
        row = next(csv.reader([line[2:]], skipinitialspace=True))
        if len(row) != 5:
            raise AssertionError(f"bad TOON row width: {line!r}")
        files.append(dict(zip(("path", "language", "cues", "duration", "engine"), map(toon_value, row))))
    if lines[count + 1] != "summary:":
        raise AssertionError(f"missing summary: {text!r}")
    summary = {}
    next_step = None
    skipped_folders = None
    rest = iter(lines[count + 2:])
    for line in rest:
        if line == "error:":
            break
        if line.startswith("next: "):
            next_step = toon_value(line[len("next: "):])
            break
        folders = re.fullmatch(r"skipped_folders\[(\d+)]\{path,error}:", line)
        if folders:
            skipped_folders = []
            for _ in range(int(folders.group(1))):
                row = next(csv.reader([next(rest)[2:]], skipinitialspace=True))
                skipped_folders.append(dict(zip(("path", "error"), map(toon_value, row))))
            continue
        match = re.fullmatch(r"  ([a-z]+): (.*)", line)
        if not match or skipped_folders is not None:
            raise AssertionError(f"unexpected TOON summary line: {line!r}")
        summary[match.group(1)] = toon_value(match.group(2))
    result = {"files": files, "summary": summary}
    if skipped_folders is not None:
        result["skipped_folders"] = skipped_folders
    if next_step is not None:
        result["next"] = next_step
    return result


def parse_error_toon(text):
    lines = text.splitlines()
    if not lines or lines[0] != "error:":
        raise AssertionError(f"not a TOON error: {text!r}")
    error = {}
    for line in lines[1:]:
        match = re.fullmatch(r"  (code|message|hint): (.*)", line)
        if not match:
            raise AssertionError(f"unexpected TOON error line: {line!r}")
        error[match.group(1)] = toon_value(match.group(2))
    return error


def parse_check_toon(text):
    """Decode the nested check-report shape, rejecting every unconsumed line."""
    lines = text.splitlines()
    if not lines:
        raise AssertionError("empty check TOON result")
    consumed = set()

    def take(index, pattern):
        match = re.fullmatch(pattern, lines[index])
        if not match:
            raise AssertionError(f"unexpected TOON line: {lines[index]!r}")
        consumed.add(index)
        return match

    data = {"version": int(take(0, r"version: (\d+)").group(1))}
    take(1, "summary:")
    data["summary"] = {}
    for i in range(2, 5):
        match = take(i, r"  (error|warn|info): (.*)")
        data["summary"][match.group(1)] = toon_value(match.group(2))
    take(5, r"files\[1]:")
    file_match = take(6, r"  - path: (.*)")
    report = {"path": toon_value(file_match.group(1))}

    report["findings"] = []
    skipped_at = lines.index("    skipped:")
    findings_header = next((i for i, line in enumerate(lines) if line.startswith("    findings[")), None)
    if findings_header is not None:
        take(findings_header, r"    findings\[\d+]:")
        finding = {}
        for i in range(findings_header + 1, skipped_at):
            match = take(i, r" {6,8}(?:- )?([a-z]+)(?:\[(\d+)])?: (.*)")
            key, count, value = match.groups()
            finding[key] = [toon_value(cell) for cell in value.split(",")] if count else toon_value(value)
        report["findings"].append(finding)
    elif "    findings: []" in lines:
        take(lines.index("    findings: []"), r"    findings: \[]")

    suggestions_at = lines.index("    suggestions:")
    take(skipped_at, "    skipped:")
    take(suggestions_at, "    suggestions:")
    report["skipped"] = {}
    for i in range(skipped_at + 1, suggestions_at):
        match = take(i, r"      ([a-z_]+): (.*)")
        report["skipped"][match.group(1)] = toon_value(match.group(2))

    report["suggestions"] = {}
    for i, line in enumerate(lines[suggestions_at + 1:], suggestions_at + 1):
        if i in consumed:
            continue
        match = take(i, r'      ("[^"]+"|[A-Za-z_][A-Za-z0-9_.]*)\[(\d+)]\{command,template,label}:')
        rows = range(i + 1, i + 1 + int(match.group(2)))
        suggestions = []
        for row_index in rows:
            take(row_index, r"        .+")
            row = next(csv.reader([lines[row_index][8:]], skipinitialspace=True, strict=True))
            if len(row) != 3:
                raise AssertionError(f"unexpected TOON suggestion row: {lines[row_index]!r}")
            suggestions.append(dict(zip(("command", "template", "label"), map(toon_value, row))))
        report["suggestions"][toon_value(match.group(1))] = suggestions

    for i, line in enumerate(lines):
        if i not in consumed:
            raise AssertionError(f"unexpected TOON line: {line!r}")
    data["files"] = [report]
    return data


class AXICase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_axi_"))
        self.addCleanup(shutil.rmtree, self.temp_dir, True)
        self.video = self.temp_dir / "clip.mp4"
        self.video.write_bytes(b"video")

    def fake_result(self, video_path, **kwargs):
        return video_subtitles.TranscriptionResult(
            video_path,
            "en",
            0.99,
            12.5,
            [SubtitleCue(1, 0.0, 2.0, ["Hello"]), SubtitleCue(2, 2.0, 4.0, ["World"])],
        )

    def run_generation(self, extra, transcribe=None, terminal=False):
        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "embedded_tracks_in_language", return_value=[]), \
                mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")), \
                mock.patch.object(
                    video_subtitles, "transcribe_video_file", side_effect=transcribe or self.fake_result
                ) as transcribe_mock:
            code, out, err = run_cli([str(self.video), *extra], terminal=terminal)
        return code, out, err, transcribe_mock


class TestGenerationOutput(AXICase):
    def test_axi_toon_lists_each_output_and_summary(self):
        code, out, err, transcribe = self.run_generation(["--axi", "--output-format", "both"])
        self.assertEqual(code, 0, err)
        data = parse_generation_toon(out)
        self.assertEqual(data, {
            "files": [
                {"path": str(self.temp_dir / "clip.srt"), "language": "en", "cues": 2,
                 "duration": 12.5, "engine": "medium"},
                {"path": str(self.temp_dir / "clip.vtt"), "language": "en", "cues": 2,
                 "duration": 12.5, "engine": "medium"},
            ],
            "summary": {"videos": 1, "succeeded": 1, "skipped": 0, "refused": 0, "failed": 0},
            "next": f"video-subtitles {self.temp_dir / 'clip.srt'} --check",
        })
        self.assertFalse(transcribe.call_args.kwargs["show_progress"])
        self.assertNotIn("Hello", err)
        self.assertNotIn("World", err)
        self.assertLessEqual(len(err.splitlines()), 2)

    def test_json_is_the_same_data_as_toon(self):
        code, toon_out, _, _ = self.run_generation(["--axi"])
        self.assertEqual(code, 0)
        code, json_out, _, _ = self.run_generation(["--axi", "--json", "--overwrite"])
        self.assertEqual(code, 0)
        self.assertEqual(parse_generation_toon(toon_out), json.loads(json_out))

    def test_min_prints_only_output_paths(self):
        code, out, _, _ = self.run_generation(["--axi", "--min", "--output-format", "both"])
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [str(self.temp_dir / "clip.srt"), str(self.temp_dir / "clip.vtt")])

    def test_non_terminal_stdout_selects_axi_automatically(self):
        code, out, _, _ = self.run_generation([])
        self.assertEqual(code, 0)
        self.assertEqual(parse_generation_toon(out)["files"][0]["path"], str(self.temp_dir / "clip.srt"))

    def test_explicit_model_is_the_reported_engine(self):
        code, out, _, _ = self.run_generation(["--axi", "--model", "small"])
        self.assertEqual(code, 0)
        self.assertEqual(parse_generation_toon(out)["files"][0]["engine"], "small")

    def test_translation_lists_source_and_target_outputs(self):
        translated = [SubtitleCue(1, 0.0, 2.0, ["Bonjour"]), SubtitleCue(2, 2.0, 4.0, ["Monde"])]
        with mock.patch.object(video_subtitles, "check_llm_api", return_value=True), \
                mock.patch.object(video_subtitles, "translate_cues", return_value=translated):
            code, out, _, _ = self.run_generation([
                "--axi", "--language", "en", "--translate-to", "fr",
                "--llm-url", "http://llm", "--llm-model", "translator",
            ])
        self.assertEqual(code, 0)
        files = parse_generation_toon(out)["files"]
        self.assertEqual([row["path"] for row in files], [
            str(self.temp_dir / "clip.en.srt"), str(self.temp_dir / "clip.fr.srt"),
        ])
        self.assertEqual([row["language"] for row in files], ["en", "fr"])
        self.assertTrue(all(row["cues"] == 2 and row["duration"] == 12.5 for row in files))

    def test_from_subs_reports_from_subs_as_the_engine(self):
        (self.temp_dir / "clip.sv.srt").write_text(
            "1\n00:00:01,000 --> 00:00:02,000\nHej\n\n2\n00:00:03,000 --> 00:00:04,500\nTack\n", encoding="utf-8"
        )
        translated = [SubtitleCue(1, 1.0, 2.0, ["Hi"]), SubtitleCue(2, 3.0, 4.5, ["Thanks"])]
        with mock.patch.object(video_subtitles, "check_llm_api", return_value=True), \
                mock.patch.object(video_subtitles, "translate_cues", return_value=translated):
            code, out, err, transcribe = self.run_generation([
                "--axi", "--json", "--language", "sv", "--from-subs", "auto", "--translate-to", "en",
                "--output-format", "both", "--llm-url", "http://llm", "--llm-model", "translator",
            ])
        self.assertEqual(code, 0, err)
        transcribe.assert_not_called()
        files = json.loads(out)["files"]
        self.assertEqual([row["path"] for row in files], [
            str(self.temp_dir / "clip.en.srt"), str(self.temp_dir / "clip.en.vtt"),
        ])
        for row in files:
            self.assertEqual(set(row), {"path", "language", "cues", "duration", "engine"})
            self.assertEqual((row["language"], row["cues"], row["engine"]), ("en", 2, "from-subs"))

    def test_embed_lists_the_subtitle_and_video_outputs(self):
        with mock.patch.object(video_subtitles, "embed_subtitles_into_container") as embed:
            code, out, _, _ = self.run_generation(["--axi", "--embed"])
        self.assertEqual(code, 0)
        embed.assert_called_once()
        self.assertEqual([row["path"] for row in parse_generation_toon(out)["files"]], [
            str(self.temp_dir / "clip.srt"), str(self.temp_dir / "clip_subtitled.mp4"),
        ])

    def test_already_done_is_a_definitive_empty_result(self):
        (self.temp_dir / "clip.srt").write_text("existing", encoding="utf-8")
        (self.temp_dir / "clip_subtitled.mp4").write_text("existing", encoding="utf-8")
        code, out, _, transcribe = self.run_generation(["--axi", "--embed"])
        self.assertEqual(code, 0)
        self.assertEqual(parse_generation_toon(out), {
            "files": [],
            "summary": {"videos": 1, "succeeded": 0, "skipped": 1, "refused": 0, "failed": 0},
        })
        transcribe.assert_not_called()


class TestTOONEncoder(unittest.TestCase):
    def test_unpaired_surrogate_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unpaired surrogate"):
            video_subtitles.encode_toon({"message": "\ud800 "})

    def test_non_finite_floats_become_null(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertEqual(video_subtitles.encode_toon({"value": value}), "value: null")

    def test_empty_dict_list_item_is_a_dash(self):
        self.assertEqual(video_subtitles.encode_toon({"items": [{}]}), "items[1]:\n  -")

    def test_nested_array_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "nested arrays"):
            video_subtitles.encode_toon({"items": [[1, 2]]})


class TestOutputSetting(AXICase):
    def assert_legacy_pipe_output(self):
        subtitle = self.temp_dir / "clip.srt"
        subtitle.write_text("hand edited", encoding="utf-8")
        code, out, err, _ = self.run_generation([])
        self.assertEqual(code, 3, out + err)
        self.assertEqual(
            out,
            f'subtitles for "the spoken language" already exist: {subtitle} '
            "— use --overwrite to recreate subtitles in the spoken language\n",
        )

    def test_human_environment_setting_preserves_legacy_pipe_output(self):
        with mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_OUTPUT": "human"}):
            self.assert_legacy_pipe_output()

    def test_human_dotenv_setting_preserves_legacy_pipe_output(self):
        env_file = self.temp_dir / ".env"
        env_file.write_text("VIDEO_SUBTITLES_OUTPUT=human\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VIDEO_SUBTITLES_OUTPUT", None)
            video_subtitles.load_env_file(env_file)
            self.assert_legacy_pipe_output()

    def test_shell_output_setting_wins_over_dotenv(self):
        env_file = self.temp_dir / ".env"
        env_file.write_text("VIDEO_SUBTITLES_OUTPUT=human\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_OUTPUT": "axi"}):
            video_subtitles.load_env_file(env_file)
            code, out, err, _ = self.run_generation([], terminal=True)
        self.assertEqual(code, 0, err)
        self.assertEqual(parse_generation_toon(out)["summary"]["succeeded"], 1)

    def test_axi_environment_setting_selects_axi_on_a_terminal(self):
        with mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_OUTPUT": "axi"}):
            code, out, err, _ = self.run_generation([], terminal=True)
        self.assertEqual(code, 0, err)
        self.assertEqual(parse_generation_toon(out)["summary"]["succeeded"], 1)

    def test_output_flags_force_axi_with_human_setting(self):
        for flag in ("--axi", "--json", "--min"):
            with self.subTest(flag=flag), mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_OUTPUT": "human"}):
                code, out, err, _ = self.run_generation([flag, "--overwrite"], terminal=True)
                self.assertEqual(code, 0, err)
                if flag == "--json":
                    self.assertEqual(json.loads(out)["summary"]["succeeded"], 1)
                elif flag == "--min":
                    self.assertEqual(out.splitlines(), [str(self.temp_dir / "clip.srt")])
                else:
                    self.assertEqual(parse_generation_toon(out)["summary"]["succeeded"], 1)

    def test_invalid_output_setting_is_a_usage_error_with_valid_values_hint(self):
        with mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_OUTPUT": "yaml"}):
            code, out, err, _ = self.run_generation([])
        self.assertEqual(code, 2, out + err)
        error = parse_error_toon(out)
        self.assertEqual(error["code"], "usage")
        self.assertIn("VIDEO_SUBTITLES_OUTPUT", error["message"])
        for value in ("auto", "human", "axi"):
            self.assertIn(value, error["hint"])

    def test_invalid_output_setting_is_a_human_terminal_usage_error(self):
        with mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_OUTPUT": "yaml"}):
            code, out, err = run_cli([str(self.video)], terminal=True)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("invalid VIDEO_SUBTITLES_OUTPUT value 'yaml'", err)
        for value in ("auto", "human", "axi"):
            self.assertIn(value, err)


class TestAXIErrorsAndFlags(AXICase):
    def test_abbreviated_axi_flag_is_a_terminal_usage_error(self):
        code, out, err = run_cli([str(self.video), "--ax"], terminal=True)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("unrecognized arguments: --ax", err)

    def test_axi_path_after_separator_keeps_legacy_terminal_output(self):
        video = self.temp_dir / "--axi.mp4"
        video.write_bytes(b"video")
        subtitle = self.temp_dir / "--axi.srt"
        subtitle.write_text("hand edited", encoding="utf-8")
        previous_cwd = os.getcwd()
        self.addCleanup(os.chdir, previous_cwd)
        os.chdir(self.temp_dir)
        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "load_whisper_model", return_value=(None, "cpu", "int8")):
            code, out, err = run_cli(["--", "--axi.mp4"], terminal=True)
        self.assertEqual(code, 3, out + err)
        self.assertEqual(
            out,
            f'subtitles for "the spoken language" already exist: {subtitle.name} '
            "— use --overwrite to recreate subtitles in the spoken language\n",
        )

    def test_axi_parse_error_format_does_not_depend_on_flag_order(self):
        for flag in ("--axi", "--json", "--min"):
            for argv in (
                [str(self.video), "--max-lines", "nope", flag],
                [str(self.video), flag, "--max-lines", "nope"],
            ):
                with self.subTest(flag=flag, argv=argv):
                    code, out, err = run_cli(argv, terminal=True)
                    self.assertEqual(code, 2, out + err)
                    self.assertEqual(err, "")
                    error = json.loads(out)["error"] if flag == "--json" else parse_error_toon(out)
                    self.assertEqual(error["code"], "usage")
                    self.assertIn("--max-lines", error["message"])

    def test_json_path_after_separator_does_not_select_json_errors(self):
        code, out, err = run_cli(["--axi", "--repair-only", "--", "--json"], terminal=True)
        self.assertEqual(code, 2, out + err)
        self.assertEqual(err, "")
        error = parse_error_toon(out)
        self.assertEqual(error["code"], "usage")
        self.assertIn("--repair-only", error["message"])

    def assert_structured_error(self, argv, expected_code, expected_exit, patches, json_output):
        output_argv = [*argv, "--axi"]
        if json_output:
            output_argv.append("--json")
        with contextlib.ExitStack() as stack:
            for target, kwargs in patches:
                stack.enter_context(mock.patch.object(video_subtitles, target, **kwargs))
            code, out, err = run_cli(output_argv)
        self.assertEqual(code, expected_exit, out + err)
        error = json.loads(out)["error"] if json_output else parse_error_toon(out)
        self.assertEqual(error["code"], expected_code)
        self.assertTrue(error["message"])
        self.assertTrue(error["hint"])

    def test_every_runtime_error_is_structured_in_toon_and_json(self):
        video = str(self.video)
        empty = self.temp_dir / "empty"
        empty.mkdir()
        ensure_ffmpeg = ("ensure_ffmpeg", {})
        load_model = ("load_whisper_model", {"return_value": (None, "cpu", "int8")})
        cases = [
            ("ffmpeg_unavailable", [video], [("ensure_ffmpeg", {"side_effect": RuntimeError("missing ffmpeg")})]),
            ("input_not_found", [str(self.temp_dir / "missing.mp4")], [ensure_ffmpeg, load_model]),
            ("no_videos_found", [str(empty)], [ensure_ffmpeg, load_model]),
            ("model_load_failed", [video], [ensure_ffmpeg, ("load_whisper_model", {"side_effect": RuntimeError("bad model")})]),
            ("speech_to_text_unavailable", [video, "--api-url", "http://whisper"],
             [ensure_ffmpeg, ("check_remote_api_health", {"return_value": False})]),
            ("translation_api_unavailable", [video, "--language", "en", "--translate-to", "fr",
             "--llm-url", "http://llm", "--llm-model", "translator"],
             [ensure_ffmpeg, load_model, ("check_llm_api", {"return_value": False})]),
        ]
        for code, argv, patches in cases:
            expected_exit = 2 if code in ("input_not_found", "no_videos_found") else 1
            for json_output in (False, True):
                with self.subTest(code=code, json=json_output):
                    self.assert_structured_error(argv, code, expected_exit, patches, json_output)

    def test_bad_engines_file_is_a_structured_usage_error(self):
        bad_engines = self.temp_dir / "bad.yaml"
        bad_engines.write_text("not: [valid", encoding="utf-8")
        for json_output in (False, True):
            with self.subTest(json=json_output):
                self.assert_structured_error(
                    [str(self.video), "--engines-file", str(bad_engines)], "usage", 2, [], json_output,
                )

    def test_min_error_remains_structured(self):
        code, out, err = run_cli([str(self.temp_dir / "missing.mp4"), "--axi", "--min"])
        self.assertEqual(code, 2, out + err)
        self.assertEqual(parse_error_toon(out)["code"], "input_not_found")

    def test_runtime_error_is_structured_and_exits_one(self):
        code, out, err, _ = self.run_generation(
            ["--axi", "--json"], transcribe=RuntimeError("decoder failed")
        )
        self.assertEqual(code, 1)
        error = json.loads(out)["error"]
        self.assertEqual(error["code"], "processing_failed")
        self.assertIn("decoder failed", error["message"])
        self.assertTrue(error["hint"])
        self.assertNotIn("Traceback", out + err)

    def test_existing_subtitles_error_is_structured_and_exits_three(self):
        subtitle = self.temp_dir / "clip.srt"
        subtitle.write_text("hand edited", encoding="utf-8")
        code, out, _, transcribe = self.run_generation(["--axi"])
        self.assertEqual(code, 3)
        data = parse_generation_toon(out)
        self.assertEqual(data["files"], [])
        self.assertEqual(data["summary"]["refused"], 1)
        error = parse_error_toon(out[out.index("error:"):])
        self.assertEqual(error["code"], "subtitles_exist")
        self.assertIn(str(subtitle), error["message"])
        self.assertIn("--overwrite", error["hint"])
        transcribe.assert_not_called()

    def test_usage_error_is_structured_and_exits_two(self):
        code, out, err = run_cli([str(self.video), "--axi", "--show-engines"])
        self.assertEqual(code, 2)
        error = parse_error_toon(out)
        self.assertEqual(error["code"], "usage")
        self.assertIn("--show-engines", error["message"])
        self.assertTrue(error["hint"])
        self.assertEqual(err, "")

    def test_json_usage_error_is_structured_even_before_validation(self):
        code, out, err = run_cli([str(self.video), "--axi", "--json", "--not-a-flag"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "usage")
        self.assertIn("--not-a-flag", json.loads(out)["error"]["message"])
        self.assertEqual(err, "")

    def test_non_axi_embed_does_not_parse_existing_sidecar(self):
        subtitle = self.temp_dir / "clip.srt"
        subtitle.write_bytes("1\r\n00:00:00,000 --> 00:00:01,000\r\nCafé\r\n".encode("cp1252"))
        with mock.patch.object(video_subtitles, "embed_subtitles_into_container") as embed:
            code, out, err, transcribe = self.run_generation(["--embed"], terminal=True)
        self.assertEqual(code, 0, out + err)
        embed.assert_called_once()
        transcribe.assert_not_called()

    def test_show_engines_prints_human_table_in_a_pipe(self):
        with mock.patch.object(
            video_subtitles, "resolve_engines_config", return_value=video_subtitles.BUILTIN_ENGINES_CONFIG
        ):
            code, out, err = run_cli(["--show-engines"])
        self.assertEqual(code, 0, out + err)
        self.assertEqual(out, "engines (built-in defaults)\n  default: whisper\n")
        self.assertEqual(err, "")

    def test_inapplicable_output_flags_are_refused_not_ignored(self):
        cases = [
            [str(self.video), "--axi", "--json", "--min"],
            [str(self.video), "--axi", "--check", "--min"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                code, out, err = run_cli(argv, terminal=argv[-1] == "--min")
                self.assertEqual(code, 2)
                if argv[-1] == "--min" and "--axi" not in argv:
                    self.assertTrue(err)
                else:
                    self.assertIn("usage", out)
                    self.assertTrue(out)


class TestCheckAXI(AXICase):
    def test_real_entry_point_defaults_to_toon_when_stdout_is_a_pipe(self):
        root = Path(video_subtitles.__file__).resolve().parent
        proc = subprocess.run(
            [sys.executable, str(root / "video_subtitles.py"), "fixtures/check/good.srt", "--check", "--language", "en"],
            cwd=root, capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(proc.stdout.startswith("version: 1\nsummary:\n"), proc.stdout)
        self.assertIn("files[1]:", proc.stdout)
        self.assertEqual(proc.stderr, "")

    def test_check_json_schema_and_default_axi_is_toon(self):
        fixture = Path(video_subtitles.__file__).resolve().parent / "fixtures" / "check" / "loop.srt"
        argv = [str(fixture), "--check", "--language", "en"]
        json_code, json_out, json_err = run_cli([*argv, "--axi", "--json"])
        toon_code, toon_out, toon_err = run_cli([*argv, "--axi"])
        self.assertEqual((json_code, toon_code), (1, 1), json_err + toon_err)
        data = json.loads(json_out)
        self.assertEqual(set(data), {"version", "summary", "files"})
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["summary"], {"error": 1, "warn": 0, "info": 0})
        decoded = parse_check_toon(toon_out)
        self.assertEqual(set(decoded), set(data))
        for decoded_file, file in zip(decoded["files"], data["files"]):
            self.assertEqual(
                {k: v for k, v in decoded_file.items() if k != "suggestions"},
                {k: v for k, v in file.items() if k != "suggestions"},
            )
            self.assertEqual(set(decoded_file["suggestions"]), {f["check"] for f in file["findings"]})
        self.assertEqual({k: v for k, v in decoded.items() if k != "files"}, {k: v for k, v in data.items() if k != "files"})

    def test_check_toon_parser_rejects_unrecognized_lines(self):
        fixture = Path(video_subtitles.__file__).resolve().parent / "fixtures" / "check" / "good.srt"
        code, out, err = run_cli([str(fixture), "--check", "--language", "en", "--axi"])
        self.assertEqual(code, 0, err)
        with self.assertRaisesRegex(AssertionError, "unexpected TOON line"):
            parse_check_toon(out.replace("summary:\n", "summary:\n  mystery: 1\n"))

    def test_check_usage_error_is_structured(self):
        code, out, err = run_cli([str(self.temp_dir / "missing.srt"), "--check", "--axi", "--json"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "usage")
        self.assertTrue(json.loads(out)["error"]["hint"])
        self.assertEqual(err, "")


class TestReleaseGate8(AXICase):
    """Release gate 8: lenient cue counting for --embed, the full rerun hint."""

    def test_axi_cue_count_never_fails_a_reused_sidecar(self):
        # Only the AXI cue count is under test: embedding is mocked. Real FFmpeg embeds the
        # short-form WebVTT sidecar, but refuses a sidecar that is not UTF-8 ("Invalid UTF-8"),
        # which fails that video with processing_failed in either output mode.
        sidecars = {
            "short-form WebVTT": ("clip.vtt", "WEBVTT\n\n00:01.000 --> 00:04.000\nHello\n".encode("utf-8")),
            "not UTF-8": ("clip.srt", "1\n00:00:00,000 --> 00:00:01,000\nCaf\u00e9\n".encode("cp1252")),
        }
        for label, (name, data) in sidecars.items():
            output_format = Path(name).suffix[1:]
            sidecar = self.temp_dir / name
            sidecar.write_bytes(data)
            embedded = self.temp_dir / "clip_subtitled.mp4"
            with self.subTest(label), mock.patch.object(
                video_subtitles, "embed_subtitles_into_container", return_value=embedded
            ) as embed:
                # Piped: AXI is selected automatically and its cue count must not add a failure
                code, out, err, transcribe = self.run_generation(["--embed", "--output-format", output_format])
                self.assertEqual(code, 0, out + err)
                data = parse_generation_toon(out)
                self.assertEqual(data["summary"]["failed"], 0)
                self.assertEqual(data["files"][0]["path"], str(embedded))
                self.assertEqual(data["files"][0]["cues"], 0)
                embed.assert_called_once()
                transcribe.assert_not_called()
            sidecar.unlink()

    def test_subtitles_exist_hint_keeps_every_flag_given(self):
        (self.temp_dir / "clip.fr.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nSalut\n", encoding="utf-8")
        flags = ["--language", "en", "--translate-to", "fr", "--llm-url", "http://llm", "--llm-model", "translator"]
        with mock.patch.object(video_subtitles, "check_llm_api", return_value=True):
            code, out, _, transcribe = self.run_generation(
                [*flags, "--llm-api-key", "sk-fake-planted-hint-key", "--json"]
            )
        self.assertEqual(code, 3)
        hint = json.loads(out)["error"]["hint"]
        self.assertEqual(
            hint,
            f"To recreate the subtitles, run: video-subtitles {self.video} --language en "
            "--llm-api-key '<your-llm-api-key>' --llm-model translator --llm-url http://llm "
            "--json --overwrite --translate-to fr",
        )
        self.assertNotIn("sk-fake-planted-hint-key", out)
        transcribe.assert_not_called()

    def test_documented_subtitles_exist_hint_is_what_the_code_prints(self):
        (self.temp_dir / "clip.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
        code, out, _, _ = self.run_generation(["--language", "en", "--json"])
        self.assertEqual(code, 3)
        hint = json.loads(out)["error"]["hint"].replace(str(self.video), "/videos/clip.mp4")
        docs = (Path(video_subtitles.__file__).resolve().parent / "docs" / "axi.md").read_text(encoding="utf-8")
        self.assertIn(f'"hint": "{hint}"', docs)

    def test_full_is_refused_with_the_human_check_report(self):
        fixture = Path(video_subtitles.__file__).resolve().parent / "fixtures" / "check" / "good.srt"
        with mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_OUTPUT": "auto"}):
            code, out, err = run_cli([str(fixture), "--check", "--full"], terminal=True)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("--full", err)


class TestReleaseGate9(AXICase):
    """Release gate 9: generation skips unreadable subfolders; the rerun hint keeps --json and --min."""

    def lock(self, name):
        """A chmod 000 subfolder NAME holding a video; the cleanup restores it so the tree can be removed."""
        if not hasattr(os, "geteuid") or os.geteuid() == 0:
            self.skipTest("needs a non-root POSIX user: root reads any folder")
        folder = self.temp_dir / name
        folder.mkdir()
        (folder / "b.mp4").write_bytes(b"video")
        folder.chmod(0)
        self.addCleanup(folder.chmod, 0o755)
        return folder

    def run_folder(self, extra, terminal=False):
        with mock.patch.object(self, "video", self.temp_dir):
            return self.run_generation(extra, terminal=terminal)

    def test_unreadable_subfolder_is_skipped_listed_and_exits_one(self):
        locked = self.lock("locked")
        code, out, err, transcribe = self.run_folder(["--json"])
        self.assertEqual(code, 1, out + err)
        data = json.loads(out)
        self.assertEqual([f["path"] for f in data["files"]], [str(self.temp_dir / "clip.srt")])
        self.assertEqual(data["summary"]["succeeded"], 1)
        self.assertEqual(data["skipped_folders"], [{"path": str(locked), "error": "Permission denied"}])
        self.assertEqual(data["error"]["code"], "folders_unreadable")
        self.assertIn(str(locked), data["error"]["message"])
        self.assertTrue(data["error"]["hint"])
        transcribe.assert_called_once()

        (self.temp_dir / "clip.srt").unlink()
        code, out, err, _ = self.run_folder([])
        self.assertEqual(code, 1, out + err)
        toon = parse_generation_toon(out)
        self.assertEqual(toon["skipped_folders"], data["skipped_folders"])
        self.assertEqual(parse_error_toon(out[out.index("error:"):])["code"], "folders_unreadable")

    def test_human_mode_warns_lists_the_folder_and_exits_one(self):
        locked = self.lock("locked")
        with self.assertLogs(video_subtitles.logger, "WARNING") as logs:
            code, out, err, transcribe = self.run_folder([], terminal=True)
        self.assertEqual(code, 1, out + err)
        self.assertIn(str(locked), "\n".join(logs.output))
        self.assertIn(f"Skipped 1 folder(s) that cannot be read", out)
        self.assertIn(f"  {locked}: Permission denied", out)
        self.assertTrue((self.temp_dir / "clip.srt").exists())
        transcribe.assert_called_once()

    def test_only_unreadable_subfolders_is_an_empty_run_that_exits_one(self):
        self.video.unlink()
        locked = self.lock("locked")
        code, out, err, transcribe = self.run_folder(["--json"])
        self.assertEqual(code, 1, out + err)
        data = json.loads(out)
        self.assertEqual(data["files"], [])
        self.assertEqual(data["skipped_folders"][0]["path"], str(locked))
        transcribe.assert_not_called()

    def test_unreadable_system_folders_are_ignored(self):
        for name in ("lost+found", "System Volume Information", "$RECYCLE.BIN", "$Recycle.Bin", "system volume information"):
            self.lock(name)
        code, out, err, transcribe = self.run_folder(["--json"])
        self.assertEqual(code, 0, out + err)
        data = json.loads(out)
        self.assertNotIn("skipped_folders", data)
        self.assertNotIn("error", data)
        transcribe.assert_called_once()
        unreadable = []
        self.assertEqual(video_subtitles.discover_video_files(self.temp_dir, unreadable), [self.video])
        self.assertEqual(unreadable, [])

    def test_system_folder_names_match_exactly(self):
        # lost+found is matched case-sensitively (a Unix name); a lookalike is a normal folder
        self.lock("Lost+Found")
        code, out, err, _ = self.run_folder(["--json"])
        self.assertEqual(code, 1, out + err)

    def test_unreadable_input_folder_still_exits_two(self):
        locked = self.lock("locked")
        with mock.patch.object(self, "video", locked):
            code, out, err, transcribe = self.run_generation(["--json"])
        self.assertEqual(code, 2, out + err)
        self.assertEqual(json.loads(out)["error"]["code"], "input_unreadable")
        transcribe.assert_not_called()

    def test_folder_check_still_lists_unreadable_subfolders_but_not_system_folders(self):
        locked = self.lock("locked")
        self.lock("lost+found")
        (self.temp_dir / "clip.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        code, out, err = run_cli([str(self.temp_dir), "--check", "--language", "en", "--json"])
        self.assertEqual(code, 1, out + err)
        errors = {video["path"]: video["error"] for video in json.loads(out)["videos"]}
        self.assertIn(str(locked), errors)
        self.assertTrue(errors[str(locked)].startswith("Cannot read folder"))
        self.assertEqual(len(errors), 2)

    def test_subtitles_exist_hint_keeps_the_output_format_flags(self):
        (self.temp_dir / "clip.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
        code, out, _, _ = self.run_generation(["--language", "en", "--json"])
        self.assertEqual(code, 3)
        self.assertEqual(
            json.loads(out)["error"]["hint"],
            f"To recreate the subtitles, run: video-subtitles {self.video} --json --language en --overwrite",
        )
        code, out, _, _ = self.run_generation(["--language", "en", "--min"])
        self.assertEqual(code, 3)
        hint = parse_error_toon(out[out.index("error:"):])["hint"]
        self.assertEqual(
            hint, f"To recreate the subtitles, run: video-subtitles {self.video} --language en --min --overwrite"
        )


class TestTerminalCompatibility(AXICase):
    def test_existing_subtitles_output_is_unchanged_on_a_terminal(self):
        subtitle = self.temp_dir / "clip.srt"
        subtitle.write_text("hand edited", encoding="utf-8")
        code, out, _, _ = self.run_generation([], terminal=True)
        self.assertEqual(code, 3)
        self.assertEqual(
            out,
            f'subtitles for "the spoken language" already exist: {subtitle} '
            "— use --overwrite to recreate subtitles in the spoken language\n",
        )


if __name__ == "__main__":
    unittest.main()
