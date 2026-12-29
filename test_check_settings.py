"""
test_check_settings.py - Settings to try (epic 07 T4): the fixed, code-owned table from finding
type to suggested settings, and the retry commands built from the flags supplied with --check.

Every suggestion must change a setting from the run's supplied or effective defaults, or be absent
where no setting can fix the finding. Every command without a template must parse with
build_parser(); every template must be quoted and labelled. No model decides any of this and
nothing touches the network.
"""

from pathlib import Path
import re
import shlex
import unittest

import video_subtitles
from video_subtitles import (
    HOLE_MIN_SECONDS,
    SETTINGS_BY_CHECK,
    TEMPLATE_LLM_MODEL,
    TEMPLATE_LLM_URL,
    TEMPLATE_PARAKEET_URL,
    TEMPLATE_VIDEO,
    TEMPLATE_WHISPER_URL,
    CheckReport,
    SubtitleCue,
    build_parser,
    check_finding,
    check_report_lines,
    check_suggestions,
    check_subtitle_cues,
    check_translation_pair,
    drop_drift_reported_by_pair,
    parse_subtitle_file,
    planned_subtitle_paths,
    retry_command,
    suggestions_for,
    supplied_options,
)

from test_subtitle_check import (
    AUDIO_EXPECTED,
    CHECK_FIXTURES,
    EXPECTED,
    no_network,
    run_main,
)

PAIRS = CHECK_FIXTURES / "translation"

# Every finding type the engine emits (the completeness test below derives the same set from
# the check_finding/span_finding call sites, so a new type with no suggestion fails the suite).
ALL_CHECKS = {
    "repeated_cues", "overlap", "long_cue", "reading_speed", "empty_cue", "past_media_end",
    "speech_hole", "music_hole", "language_drift",
    "missing_cue", "merged_cues", "split_cue", "extra_cue", "misaligned",
    "untranslated", "wrong_language", "length_ratio", "filler", "over_line_limits",
}

NO_SUGGESTION_CHECKS = {"overlap", "empty_cue", "past_media_end"}

MEDIA = Path("clip.mp4")


def command_args(*flags):
    """args and the supplied dests for a --check run on clip.mp4 with the given flags."""
    argv = ["clip.mp4", "--check", *flags]
    return build_parser().parse_args(argv), supplied_options(argv)


def emitted_check_types():
    """The finding types in the engine, read from its check_finding/span_finding call sites."""
    source = Path(video_subtitles.__file__).read_text(encoding="utf-8")
    calls = re.findall(r'(?:check_finding|span_finding)\(\s*(?:"([a-z_]+)"|([A-Z_]+))', source)
    return {literal or getattr(video_subtitles, constant) for literal, constant in calls}


def placeholders(command):
    return re.findall(r"<[^<>]+>", command)


class TestTable(unittest.TestCase):
    def test_every_suggestion_changes_a_setting_or_is_absent(self):
        # Literal expectations from the documented defaults (--max-line-len 42, --max-lines 2,
        # --min-hole 1.5, model 'medium' locally and 'large-v3' with --api-url), with the
        # settings in force taken from real parsed CLI args, never rebuilt by the test.
        sampling = {"beam_size": 1, "temperature": 0.2}
        llm = [
            {"llm_model": TEMPLATE_LLM_MODEL, "translate_to": "en"},
            {"llm_url": TEMPLATE_LLM_URL, "llm_model": TEMPLATE_LLM_MODEL, "translate_to": "en"},
        ]
        llm_checks = ("untranslated", "wrong_language", "length_ratio", "filler",
                      "missing_cue", "merged_cues", "split_cue", "extra_cue", "misaligned")
        holes = [
            {"fill_gaps": True},
            {"fill_gaps": True, "fill_gaps_url": TEMPLATE_WHISPER_URL, "fill_gaps_model": "large-v3"},
            {"min_hole": 0.75},
            {"no_vad": True},
        ]
        defaults = {
            "repeated_cues": [sampling, {"model": "large-v3"}],
            "speech_hole": holes,
            "music_hole": holes,
            "language_drift": [{"language": "es"}],
            **{check: llm for check in llm_checks},
            "overlap": [],
            "empty_cue": [],
            "past_media_end": [],
            "long_cue": [{"max_line_len": 36}, {"max_lines": 1}],
            "reading_speed": [{"max_line_len": 36}, {"max_lines": 1}],
            "over_line_limits": [{"max_line_len": 48}, {"max_lines": 3}],
        }
        remote_url = "http://gpu:8000"
        tuned_lines = [{"max_line_len": 30}]
        cases = {
            "no in_force": (None, None, HOLE_MIN_SECONDS, defaults),
            "parsed defaults": (command_args()[0], None, HOLE_MIN_SECONDS, defaults),
            "parsed --api-url": (
                command_args("--api-url", remote_url)[0], None, HOLE_MIN_SECONDS,
                {**defaults, "repeated_cues": [sampling]},
            ),
            "parsed tuned run": (
                command_args(
                    "--language", "es", "--translate-to", "en", "--model", "large-v3",
                    "--min-hole", "0.1", "--fill-gaps", "--fill-gaps-url", "http://whisper:8000",
                    "--fill-gaps-model", "large-v3", "--max-line-len", "36", "--max-lines", "1",
                    "--llm-model", TEMPLATE_LLM_MODEL, "--llm-url", TEMPLATE_LLM_URL,
                )[0],
                "http://whisper:8000", 0.1,
                {**defaults, "repeated_cues": [sampling],
                 "speech_hole": [{"no_vad": True}], "music_hole": [{"no_vad": True}],
                 "language_drift": [], **{check: [] for check in llm_checks},
                 "long_cue": tuned_lines, "reading_speed": tuned_lines,
                 "over_line_limits": [{"max_line_len": 42}, {"max_lines": 2}]},
            ),
        }
        for name, (args, fill_gaps_url, min_hole, expected) in cases.items():
            self.assertEqual(set(expected), set(SETTINGS_BY_CHECK))
            in_force = None if args is None else vars(args)
            for check in SETTINGS_BY_CHECK:
                with self.subTest(case=name, check=check):
                    self.assertEqual(
                        suggestions_for(
                            check, language="es", target="en", min_hole=min_hole,
                            fill_gaps_url=fill_gaps_url, in_force=in_force,
                        ),
                        expected[check],
                    )

    def test_table_covers_exactly_the_checks_the_engine_emits(self):
        self.assertEqual(emitted_check_types(), ALL_CHECKS)
        self.assertEqual(set(SETTINGS_BY_CHECK), ALL_CHECKS)

    def test_unknown_check_has_no_suggestion(self):
        self.assertEqual(suggestions_for("not_a_check"), [])

    def test_no_network_or_model_call(self):
        args, supplied = command_args("--language", "es")
        with no_network():
            for check in ALL_CHECKS:
                for settings in suggestions_for(check, language="es", target="en"):
                    retry_command(settings, args, supplied, MEDIA)

    def test_suggestions_are_deterministic(self):
        for check in ALL_CHECKS:
            self.assertEqual(
                suggestions_for(check, language="it", target="en", min_hole=2.0),
                suggestions_for(check, language="it", target="en", min_hole=2.0),
            )


class TestLoops(unittest.TestCase):
    def test_italian_first_suggestion_is_parakeet_with_language(self):
        first = suggestions_for("repeated_cues", language="it")[0]
        self.assertEqual(first["api_url"], TEMPLATE_PARAKEET_URL)
        self.assertEqual(first["language"], "it")
        args, supplied = command_args()
        record = retry_command(first, args, supplied, MEDIA)
        self.assertTrue(record["template"])
        self.assertIn(f"'{TEMPLATE_PARAKEET_URL}'", record["command"])
        self.assertIn("--language it", record["command"])

    def test_spanish_first_suggestion_is_sampling_then_a_whisper_model(self):
        suggestions = suggestions_for("repeated_cues", language="es")
        self.assertEqual(suggestions[0], {"beam_size": 1, "temperature": 0.2})
        self.assertEqual(suggestions[1].get("model"), "large-v3")
        self.assertNotIn("api_url", suggestions[1])

    def test_spanish_model_suggestion_is_absent_when_large_v3_is_already_in_force(self):
        for current in ({"model": "large-v3"}, {"model": None, "api_url": "http://gpu:8000"}):
            with self.subTest(current=current):
                self.assertEqual(
                    suggestions_for("repeated_cues", language="es", in_force=current),
                    [{"beam_size": 1, "temperature": 0.2}],
                )

    def test_spanish_model_suggestion_differs_from_a_supplied_remote_model(self):
        suggestions = suggestions_for(
            "repeated_cues", language="es",
            in_force={"model": "medium", "api_url": "http://gpu:8000"},
        )
        self.assertEqual(suggestions[1], {"model": "large-v3"})

    def test_unknown_language_takes_whisper_and_a_labelled_language_template(self):
        suggestions = suggestions_for("repeated_cues")
        self.assertEqual(suggestions[0], {"beam_size": 1, "temperature": 0.2})
        self.assertEqual(suggestions[1].get("model"), "large-v3")

    def test_parakeet_suggestion_stays_a_labelled_template_even_with_a_supplied_api_url(self):
        # The supplied endpoint made the file that looped; the suggestion is a different engine,
        # so its URL stays a labelled template rather than the endpoint already tried.
        args, supplied = command_args("--api-url", "http://gpu:8000")
        finding = check_finding("repeated_cues", "error", [_cue(1)], "loop")
        report = CheckReport(Path("clip.it.srt"), [finding], {})
        commands = check_suggestions(report, args, supplied, MEDIA, language="it")
        record = commands[finding["id"]][0]
        self.assertTrue(record["template"])
        self.assertIn(f"'{TEMPLATE_PARAKEET_URL}'", record["command"])
        self.assertNotIn("http://gpu:8000", record["command"])
        self.assertEqual(record["label"], "alternative engine (Parakeet)")
        self.assertIn(
            f"    try (template; alternative engine (Parakeet)): {record['command']}",
            check_report_lines(report, commands),
        )


class TestHoles(unittest.TestCase):
    def test_hole_suggestions_in_order(self):
        for check in ("speech_hole", "music_hole"):
            suggestions = suggestions_for(check, min_hole=2.0)
            self.assertEqual(suggestions[0], {"fill_gaps": True})
            self.assertTrue(suggestions[1]["fill_gaps"])
            self.assertEqual(suggestions[1]["fill_gaps_url"], TEMPLATE_WHISPER_URL)
            self.assertEqual(suggestions[1]["fill_gaps_model"], "large-v3")
            self.assertLess(suggestions[2]["min_hole"], 2.0)
            self.assertGreater(suggestions[2]["min_hole"], 0)
            self.assertEqual(suggestions[3], {"no_vad": True})

    def test_known_fill_gaps_endpoint_is_used_instead_of_a_template(self):
        suggestions = suggestions_for("speech_hole", fill_gaps_url="http://whisper:8000")
        self.assertEqual(suggestions[1]["fill_gaps_url"], "http://whisper:8000")
        args, supplied = command_args()
        self.assertFalse(retry_command(suggestions[1], args, supplied, MEDIA)["template"])

    def test_lower_min_hole_defaults_from_the_engine_default(self):
        suggestions = suggestions_for("speech_hole")
        self.assertLess(suggestions[2]["min_hole"], HOLE_MIN_SECONDS)

    def test_min_hole_at_the_floor_omits_the_no_op_retry(self):
        suggestions = suggestions_for("speech_hole", min_hole=0.1)
        self.assertFalse(any("min_hole" in settings for settings in suggestions))


class TestLanguageAndTranslation(unittest.TestCase):
    def test_language_drift_suggests_the_files_language(self):
        self.assertEqual(suggestions_for("language_drift", language="es"), [{"language": "es"}])

    def test_language_drift_without_a_language_carries_a_template(self):
        settings = suggestions_for("language_drift")[0]
        args, supplied = command_args()
        record = retry_command(settings, args, supplied, MEDIA)
        self.assertTrue(record["template"])
        self.assertIn("'<language-code>'", record["command"])

    def test_language_drift_in_a_translation_suggests_another_llm_never_the_target(self):
        suggestions = suggestions_for("language_drift", language="en", target="en", translated=True)
        self.assertEqual(suggestions, suggestions_for("wrong_language", language="en", target="en"))
        self.assertFalse(any("language" in settings for settings in suggestions))

    def test_translation_problems_suggest_another_llm_model_or_url(self):
        for check in ("untranslated", "wrong_language", "length_ratio", "filler",
                      "missing_cue", "merged_cues", "split_cue", "extra_cue", "misaligned"):
            with self.subTest(check=check):
                suggestions = suggestions_for(check, target="en")
                self.assertEqual(suggestions[0]["llm_model"], TEMPLATE_LLM_MODEL)
                self.assertEqual(suggestions[0]["translate_to"], "en")
                self.assertEqual(suggestions[1]["llm_url"], TEMPLATE_LLM_URL)
                self.assertEqual(suggestions[1]["llm_model"], TEMPLATE_LLM_MODEL)

    def test_unknown_target_language_carries_a_quoted_template(self):
        settings = suggestions_for("untranslated")[0]
        args, supplied = command_args()
        record = retry_command(settings, args, supplied, MEDIA)
        self.assertTrue(record["template"])
        self.assertIn("'<target-language>'", record["command"])

    def test_timing_problems_without_a_setting_fix_have_no_suggestion(self):
        for check in ("overlap", "empty_cue", "past_media_end"):
            with self.subTest(check=check):
                self.assertEqual(suggestions_for(check), [])

    def test_long_cues_and_reading_speed_suggest_smaller_line_limits(self):
        for check in ("long_cue", "reading_speed"):
            with self.subTest(check=check):
                self.assertEqual(
                    suggestions_for(check),
                    [{"max_line_len": 36}, {"max_lines": 1}],
                )
                self.assertEqual(
                    suggestions_for(check, in_force={"max_line_len": 30, "max_lines": 3}),
                    [{"max_line_len": 24}, {"max_lines": 2}],
                )
                self.assertEqual(
                    suggestions_for(check, in_force={"max_line_len": 1, "max_lines": 1}), []
                )

    def test_over_line_limits_suggests_larger_line_limits_than_those_in_force(self):
        self.assertEqual(
            suggestions_for("over_line_limits"),
            [{"max_line_len": 48}, {"max_lines": 3}],
        )
        self.assertEqual(
            suggestions_for("over_line_limits", in_force={"max_line_len": 50, "max_lines": 4}),
            [{"max_line_len": 56}, {"max_lines": 5}],
        )


def _cue(index):
    return SubtitleCue(index, float(index), index + 0.5, [f"line {index}"])


class TestPairDriftDeduplication(unittest.TestCase):
    """A translated file's language_drift cues that the pair already reports are not reported twice."""

    def drift(self, *indexes):
        return check_finding("language_drift", "error", [_cue(i) for i in indexes], "evidence")

    def test_drift_fully_covered_by_pair_findings_is_dropped(self):
        own = CheckReport(Path("t.en.srt"), [self.drift(6)], {})
        pair = CheckReport(Path("t.en.srt"), [check_finding("wrong_language", "error", [_cue(6)], "x")], {},
                           source=Path("s.es.srt"))
        drop_drift_reported_by_pair(own, pair, {i: _cue(i) for i in range(1, 10)})
        self.assertEqual(own.findings, [])

    def test_untranslated_cues_count_as_reported(self):
        own = CheckReport(Path("t.en.srt"), [self.drift(2, 6)], {})
        pair = CheckReport(Path("t.en.srt"), [
            check_finding("untranslated", "error", [_cue(2)], "x"),
            check_finding("wrong_language", "error", [_cue(6)], "x"),
        ], {}, source=Path("s.es.srt"))
        drop_drift_reported_by_pair(own, pair, {i: _cue(i) for i in range(1, 10)})
        self.assertEqual(own.findings, [])

    def test_drift_cues_the_pair_does_not_report_are_kept(self):
        other = check_finding("overlap", "warn", [_cue(1)], "o")
        own = CheckReport(Path("t.en.srt"), [other, self.drift(4, 6, 8)], {})
        pair = CheckReport(Path("t.en.srt"), [
            check_finding("wrong_language", "error", [_cue(6)], "x"),
            check_finding("extra_cue", "warn", [_cue(8)], "x"),
        ], {}, source=Path("s.es.srt"))
        drop_drift_reported_by_pair(own, pair, {i: _cue(i) for i in range(1, 10)})
        self.assertEqual(own.findings[0], other)
        drift = own.findings[1]
        self.assertEqual(drift["cues"], [4, 8])
        self.assertEqual(drift["id"], "language_drift:4")
        self.assertEqual((drift["start"], drift["end"]), (4.0, 8.5))
        self.assertIn("cue 6 is in the translation report", drift["evidence"])

    def test_no_pair_findings_leaves_the_report_alone(self):
        own = CheckReport(Path("t.en.srt"), [self.drift(6)], {})
        before = list(own.findings)
        drop_drift_reported_by_pair(own, CheckReport(Path("t.en.srt"), [], {}, source=Path("s.es.srt")),
                                    {i: _cue(i) for i in range(1, 10)})
        self.assertEqual(own.findings, before)


class TestRetryCommand(unittest.TestCase):
    def test_every_suggested_value_round_trips_through_the_parser(self):
        args, supplied = command_args()
        for check in ALL_CHECKS:
            for settings in suggestions_for(check, language="es", target="en"):
                record = retry_command(settings, args, supplied, MEDIA)
                parsed = build_parser().parse_args(shlex.split(record["command"])[1:])
                for dest, value in settings.items():
                    with self.subTest(check=check, dest=dest, command=record["command"]):
                        self.assertEqual(getattr(parsed, dest), value)

    def test_check_embed_error_names_the_refused_flag(self):
        code, out, err = run_main([str(CHECK_FIXTURES / "good.srt"), "--check", "--embed"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("--embed", err)

    def test_built_from_supplied_flags_minus_check_against_json(self):
        args, supplied = command_args(
            "--against", "clip.en.srt", "--json", "--language", "es",
            "--min-hole", "2.0", "--llm-url", "http://litellm:4000", "--max-line-len", "40",
        )
        record = retry_command({"beam_size": 1, "temperature": 0.2}, args, supplied, MEDIA)
        command = record["command"]
        self.assertNotIn("--check", command)
        self.assertNotIn("--against", command)
        self.assertNotIn("--json", command)
        self.assertIn("--language es", command)
        self.assertIn("--min-hole 2.0", command)
        self.assertIn("--llm-url http://litellm:4000", command)
        self.assertIn("--max-line-len 40", command)
        self.assertIn("--beam-size 1", command)
        self.assertIn("--temperature 0.2", command)
        self.assertFalse(record["template"])

    def test_every_command_includes_overwrite(self):
        args, supplied = command_args()
        for check in ALL_CHECKS:
            for settings in suggestions_for(check, language="es", target="en"):
                record = retry_command(settings, args, supplied, MEDIA)
                self.assertIn("--overwrite", record["command"])
                parsed = build_parser().parse_args(shlex.split(record["command"])[1:])
                self.assertTrue(parsed.overwrite)

    def test_suggested_setting_overrides_the_supplied_value_once(self):
        args, supplied = command_args("--min-hole", "2.0")
        record = retry_command({"min_hole": 1.0}, args, supplied, MEDIA)
        self.assertEqual(record["command"].count("--min-hole"), 1)
        self.assertIn("--min-hole 1.0", record["command"])
        self.assertNotIn("--min-hole 2.0", record["command"])

    def test_bare_subtitle_file_carries_a_quoted_video_template(self):
        args, supplied = command_args()
        record = retry_command({"no_vad": True}, args, supplied, None)
        self.assertTrue(record["template"])
        self.assertIn(f"'{TEMPLATE_VIDEO}'", record["command"])

    def test_media_path_with_spaces_is_quoted_and_parses(self):
        args, supplied = command_args()
        media = Path("my clips/holiday film.mp4")
        record = retry_command({"no_vad": True}, args, supplied, media)
        self.assertIn("'my clips/holiday film.mp4'", record["command"])
        parsed = build_parser().parse_args(shlex.split(record["command"])[1:])
        self.assertEqual(parsed.input, media)

    def test_supplied_keys_become_labelled_templates(self):
        args, supplied = command_args("--api-key", "SUPERSECRET123", "--llm-api-key", "OTHERKEY456")
        for settings in ({"no_vad": True}, {"llm_model": "gpt-4o"}, {}):
            record = retry_command(settings, args, supplied, MEDIA)
            with self.subTest(command=record["command"]):
                self.assertNotIn("SUPERSECRET123", record["command"])
                self.assertNotIn("OTHERKEY456", record["command"])
                self.assertIn("--api-key '<your-api-key>'", record["command"])
                self.assertIn("--llm-api-key '<your-llm-api-key>'", record["command"])
                self.assertTrue(record["template"])

    def test_keys_from_the_environment_are_not_added(self):
        args, supplied = command_args()
        args.api_key, args.llm_api_key = "ENVKEY1", "ENVKEY2"
        record = retry_command({"no_vad": True}, args, supplied, MEDIA)
        self.assertNotIn("--api-key", record["command"])
        self.assertNotIn("ENVKEY", record["command"])
        self.assertFalse(record["template"])

    def test_supplied_store_true_flags_are_kept(self):
        args, supplied = command_args("--fill-gaps", "--verbose")
        record = retry_command({"no_vad": True}, args, supplied, MEDIA)
        self.assertIn("--fill-gaps", record["command"])
        self.assertIn("--verbose", record["command"])
        self.assertNotIn("--fill-gaps True", record["command"])

    def test_every_non_template_command_parses_with_build_parser(self):
        arg_sets = [
            command_args(),
            command_args("--language", "it"),
            command_args("--language", "es", "--translate-to", "en",
                         "--llm-url", "http://litellm:4000", "--llm-model", "gpt-4o-mini"),
            command_args("--api-url", "http://gpu:8000", "--fill-gaps-url", "http://whisper:8000",
                         "--min-hole", "2.5", "--output-format", "both"),
        ]
        for args, supplied in arg_sets:
            for check in ALL_CHECKS:
                for settings in suggestions_for(check, language="es", target="en", min_hole=2.5,
                                                fill_gaps_url="http://whisper:8000"):
                    record = retry_command(settings, args, supplied, MEDIA)
                    if record["template"]:
                        continue
                    with self.subTest(check=check, command=record["command"]):
                        self.assertEqual(placeholders(record["command"]), [])
                        parsed = build_parser().parse_args(shlex.split(record["command"])[1:])
                        self.assertTrue(parsed.overwrite)
                        self.assertFalse(parsed.check)
                        self.assertIsNone(parsed.against)
                        self.assertFalse(parsed.json)

    def test_template_commands_parse_once_filled_in(self):
        samples = {
            TEMPLATE_VIDEO: "clip.mp4", TEMPLATE_PARAKEET_URL: "http://parakeet:8000",
            TEMPLATE_WHISPER_URL: "http://whisper:8000", TEMPLATE_LLM_URL: "http://litellm:4000",
            TEMPLATE_LLM_MODEL: "another-model", "<language-code>": "es", "<target-language>": "en",
            "<your-api-key>": "sk-1", "<your-llm-api-key>": "sk-2",
        }
        args, supplied = command_args("--language", "es", "--api-key", "SECRET1", "--llm-api-key", "SECRET2")
        for check in ALL_CHECKS:
            for settings in suggestions_for(check, language="es", target="en"):
                record = retry_command(settings, args, supplied, None)
                filled = re.sub(r"'<([^<>]+>)'", lambda m: shlex.quote(samples["<" + m.group(1)]),
                                record["command"])
                with self.subTest(check=check, command=filled):
                    self.assertEqual(placeholders(filled), [])
                    parsed = build_parser().parse_args(shlex.split(filled)[1:])
                    self.assertTrue(parsed.overwrite)

    def test_every_template_is_quoted_and_labelled(self):
        arg_sets = [command_args(), command_args("--language", "it", "--translate-to", "en"),
                    command_args("--api-key", "SECRET1", "--llm-api-key", "SECRET2")]
        for args, supplied in arg_sets:
            for check in ALL_CHECKS:
                for settings in suggestions_for(check):
                    for media in (None, MEDIA):
                        record = retry_command(settings, args, supplied, media)
                        command = record["command"]
                        with self.subTest(check=check, command=command):
                            self.assertEqual(record["template"], bool(placeholders(command)))
                            # Every placeholder is inside single quotes and labelled
                            self.assertEqual(re.sub(r"'<[^<>]+>'", "", command).find("<"), -1)
                            for label in placeholders(command):
                                self.assertIn(f"'{label}'", command)
                                self.assertRegex(label, r"^<[a-z][a-z-]+>$")


class TestReportSuggestions(unittest.TestCase):
    def test_tagged_file_retry_writes_the_same_tagged_output_name(self):
        args, supplied = command_args()
        finding = check_finding("repeated_cues", "error", [_cue(1)], "loop")
        report = CheckReport(Path("clip.es.srt"), [finding], {})
        commands = check_suggestions(report, args, supplied, MEDIA, language="es")[finding["id"]]
        self.assertTrue(commands)
        for record in commands:
            with self.subTest(command=record["command"]):
                self.assertIn("--sub-lang-tag es", record["command"])
                parsed = build_parser().parse_args(shlex.split(record["command"])[1:])
                output = planned_subtitle_paths(
                    parsed.input, parsed.output_format, parsed.output_dir, parsed.sub_lang_tag
                )["srt"]
                self.assertEqual(output, report.path)

    def test_translation_retries_do_not_carry_the_checked_file_tag(self):
        finding = check_finding("repeated_cues", "error", [_cue(1)], "loop")
        report = CheckReport(Path("clip.es.srt"), [finding], {})
        args, supplied = command_args("--translate-to", "en")
        supplied_commands = check_suggestions(report, args, supplied, MEDIA, language="es")[finding["id"]]
        self.assertTrue(supplied_commands)
        for record in supplied_commands:
            self.assertIn("--translate-to en", record["command"])
            self.assertNotIn("--sub-lang-tag", record["command"])

        finding = check_finding("untranslated", "warn", [_cue(1)], "untranslated")
        report = CheckReport(Path("clip.es.srt"), [finding], {})
        args, supplied = command_args()
        suggested_commands = check_suggestions(
            report, args, supplied, MEDIA, language="es", target="en", translated=True
        )[finding["id"]]
        self.assertTrue(suggested_commands)
        for record in suggested_commands:
            self.assertIn("--translate-to en", record["command"])
            self.assertNotIn("--sub-lang-tag", record["command"])

    def test_untagged_file_retry_commands_are_unchanged(self):
        args, supplied = command_args()
        finding = check_finding("repeated_cues", "error", [_cue(1)], "loop")
        report = CheckReport(Path("clip.srt"), [finding], {})
        commands = check_suggestions(report, args, supplied, MEDIA, language="es")[finding["id"]]
        expected = [
            retry_command(settings, args, supplied, MEDIA)
            for settings in suggestions_for("repeated_cues", language="es")
        ]
        self.assertEqual(commands, expected)
        for record in commands:
            self.assertNotIn("--sub-lang-tag", record["command"])

    def test_language_like_video_stem_does_not_tag_an_untagged_retry(self):
        args, supplied = command_args()
        media = Path("clip.es.mp4")
        finding = check_finding("repeated_cues", "error", [_cue(1)], "loop")
        untagged = CheckReport(Path("clip.es.srt"), [finding], {})
        commands = check_suggestions(untagged, args, supplied, media, language="es")[finding["id"]]
        self.assertTrue(commands)
        for record in commands:
            self.assertNotIn("--sub-lang-tag", record["command"])

        tagged = CheckReport(Path("clip.es.es.srt"), [finding], {})
        commands = check_suggestions(tagged, args, supplied, media, language="es")[finding["id"]]
        self.assertTrue(commands)
        for record in commands:
            self.assertIn("--sub-lang-tag es", record["command"])

    def test_transcription_retry_for_a_translation_does_not_carry_its_tag(self):
        args, supplied = command_args()
        finding = check_finding("repeated_cues", "error", [_cue(1)], "loop")
        report = CheckReport(Path("clip.es.srt"), [finding], {})
        commands = check_suggestions(
            report, args, supplied, MEDIA, language="es", translated=True
        )[finding["id"]]
        self.assertTrue(commands)
        for record in commands:
            self.assertNotIn("--sub-lang-tag", record["command"])

    def reports(self):
        reports = []
        for name in EXPECTED:
            reports.append(check_subtitle_cues(parse_subtitle_file(CHECK_FIXTURES / name)))
        for name, (audio, language, _) in AUDIO_EXPECTED.items():
            path = CHECK_FIXTURES / name
            reports.append(check_subtitle_cues(
                parse_subtitle_file(path), audio.duration if audio else None, path=path,
                audio=audio, language=language or "es",
            ))
        reports.append(check_subtitle_cues(
            parse_subtitle_file(CHECK_FIXTURES / "past_media_end.srt"), media_duration=10.0
        ))
        source = parse_subtitle_file(PAIRS / "source.es.srt")
        for path in sorted(PAIRS.glob("*.en.srt")):
            reports.append(check_translation_pair(source, parse_subtitle_file(path), "es", "en"))
        return reports

    def test_every_fixture_finding_gets_a_command_or_has_no_setting_fix(self):
        args, supplied = command_args("--language", "es", "--translate-to", "en")
        seen = set()
        with no_network():
            for report in self.reports():
                suggestions = check_suggestions(report, args, supplied, MEDIA, language="es", target="en")
                self.assertEqual(set(suggestions), {f["id"] for f in report.findings})
                for finding in report.findings:
                    seen.add(finding["check"])
                    commands = suggestions[finding["id"]]
                    if finding["check"] in NO_SUGGESTION_CHECKS | {"language_drift"}:
                        self.assertEqual(commands, [])
                    else:
                        self.assertTrue(commands, finding)
                    for record in commands:
                        self.assertEqual(set(record), {"command", "template", "label"})
                        self.assertIn("--overwrite", record["command"])
        self.assertEqual(seen, ALL_CHECKS)

    def test_commands_are_deduplicated(self):
        args, supplied = command_args("--fill-gaps-url", "http://whisper:8000",
                                      "--fill-gaps-model", "large-v3")
        report = check_subtitle_cues(
            parse_subtitle_file(CHECK_FIXTURES / "speech_hole.srt"),
            audio=AUDIO_EXPECTED["speech_hole.srt"][0], media_duration=17.0,
        )
        suggestions = check_suggestions(report, args, supplied, MEDIA)
        for commands in suggestions.values():
            texts = [record["command"] for record in commands]
            self.assertEqual(len(texts), len(set(texts)))

    def test_supplied_min_hole_is_used_and_a_matching_language_retry_is_omitted(self):
        args, supplied = command_args("--min-hole", "3.0", "--language", "es")
        report = check_subtitle_cues(
            parse_subtitle_file(CHECK_FIXTURES / "speech_hole.srt"),
            audio=AUDIO_EXPECTED["speech_hole.srt"][0], media_duration=17.0,
        )
        commands = check_suggestions(report, args, supplied, MEDIA)[report.findings[0]["id"]]
        self.assertIn("--min-hole 1.5", commands[2]["command"])
        drift = check_subtitle_cues(
            parse_subtitle_file(CHECK_FIXTURES / "language_drift.es.srt"), language="es"
        )
        commands = check_suggestions(drift, args, supplied, MEDIA)[drift.findings[0]["id"]]
        self.assertEqual(commands, [])

    def test_file_language_retry_differs_from_the_supplied_language(self):
        args, supplied = command_args("--language", "es")
        drift = check_subtitle_cues(parse_subtitle_file(PAIRS / "wrong_language.en.srt"), language="en")
        (finding,) = drift.findings
        commands = check_suggestions(drift, args, supplied, MEDIA, language="en")[finding["id"]]
        self.assertEqual(len(commands), 1)
        self.assertIn("--language en", commands[0]["command"])
        self.assertNotIn("--language es", commands[0]["command"])

    def test_translated_flag_switches_drift_suggestions(self):
        args, supplied = command_args("--language", "es", "--translate-to", "en")
        drift = check_subtitle_cues(parse_subtitle_file(PAIRS / "wrong_language.en.srt"), language="en")
        (finding,) = drift.findings
        commands = check_suggestions(drift, args, supplied, MEDIA, language="en", target="en", translated=True)
        for record in commands[finding["id"]]:
            self.assertNotIn("--language en", record["command"])
            self.assertIn("--llm-model", record["command"])

    def test_a_real_path_shaped_like_a_placeholder_is_not_a_template(self):
        args, supplied = command_args()
        record = retry_command({"no_vad": True}, args, supplied, Path("<weird>"))
        self.assertFalse(record["template"])

    def test_known_endpoint_and_target_come_from_the_supplied_flags(self):
        args, supplied = command_args("--api-url", "http://gpu:8000", "--translate-to", "en")
        report = check_translation_pair(
            parse_subtitle_file(PAIRS / "source.es.srt"),
            parse_subtitle_file(PAIRS / "untranslated.en.srt"), "es", "en",
        )
        suggestions = check_suggestions(report, args, supplied, MEDIA)
        commands = suggestions[report.findings[0]["id"]]
        self.assertIn("--translate-to en", commands[0]["command"])
        self.assertNotIn("'<target-language>'", commands[0]["command"])
        hole_report = check_subtitle_cues(
            parse_subtitle_file(CHECK_FIXTURES / "speech_hole.srt"),
            audio=AUDIO_EXPECTED["speech_hole.srt"][0], media_duration=17.0,
        )
        hole_commands = check_suggestions(hole_report, args, supplied, MEDIA)
        variant = hole_commands[hole_report.findings[0]["id"]][1]
        self.assertNotIn("--fill-gaps-url http://gpu:8000", variant["command"])
        self.assertIn(f"--fill-gaps-url '{TEMPLATE_WHISPER_URL}'", variant["command"])
        self.assertTrue(variant["template"])
        printed = "\n".join(check_report_lines(hole_report, hole_commands))
        self.assertNotIn("--fill-gaps-url http://gpu:8000", printed)
        self.assertIn(f"--fill-gaps-url '{TEMPLATE_WHISPER_URL}'", printed)


if __name__ == "__main__":
    unittest.main()
