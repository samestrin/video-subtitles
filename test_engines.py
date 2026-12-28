"""
test_engines.py - Engine selection by language (epic 08 T1).

Loads and validates the JSON/YAML engines config (parse by extension, schema,
key-shaped value refusal, language-code normalisation), and covers
`--show-engines` and the now-optional `input` positional.
"""

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import video_subtitles
from video_subtitles import (
    EnginesError,
    load_engines_file,
    parse_engines_config,
    main,
    build_parser,
)

EXAMPLE = {
    "engines": {
        "whisper": {"type": "local", "model": "large-v3"},
        "parakeet": {"type": "api", "url": "http://localhost:8000/v1",
                     "model": "parakeet-tdt", "api_key_env": "PARAKEET_API_KEY"},
    },
    "languages": {"es": ["whisper", "parakeet"], "it": ["parakeet", "whisper"]},
    "default": ["whisper"],
}

EXAMPLE_YAML = """\
engines:
  whisper:
    type: local
    model: large-v3
  parakeet:
    type: api
    url: http://localhost:8000/v1
    model: parakeet-tdt
    api_key_env: PARAKEET_API_KEY
languages:
  es: [whisper, parakeet]
  it: [parakeet, whisper]
default: [whisper]
"""


class TestEnginesLoader(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_engines_"))
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)
        self.env = mock.patch.dict(os.environ, {"PARAKEET_API_KEY": "unused"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def write(self, name, text):
        path = self.temp_dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_yaml_and_json_resolve_the_same(self):
        yaml_config = load_engines_file(self.write("engines.yaml", EXAMPLE_YAML))
        json_config = load_engines_file(self.write("engines.json", json.dumps(EXAMPLE)))
        self.assertEqual(yaml_config.engines, json_config.engines)
        self.assertEqual(yaml_config.languages, json_config.languages)
        self.assertEqual(yaml_config.default, json_config.default)
        self.assertEqual(yaml_config.languages["es"], ["whisper", "parakeet"])
        self.assertEqual(yaml_config.languages["it"], ["parakeet", "whisper"])
        self.assertEqual(yaml_config.default, ["whisper"])
        self.assertEqual(yaml_config.engines["whisper"].model, "large-v3")
        self.assertEqual(yaml_config.engines["parakeet"].url, "http://localhost:8000/v1")
        self.assertEqual(yaml_config.engines["parakeet"].api_key_env, "PARAKEET_API_KEY")

    def test_valid_values_pass(self):
        config = parse_engines_config(EXAMPLE, "test")
        self.assertEqual(config.engines["whisper"].model, "large-v3")
        self.assertEqual(config.engines["parakeet"].model, "parakeet-tdt")
        self.assertEqual(config.engines["parakeet"].url, "http://localhost:8000/v1")

    def test_language_codes_are_normalised(self):
        data = {
            "engines": {"whisper": {"type": "local"}},
            "languages": {"Spanish": ["whisper"], "IT": ["whisper"], "english": ["whisper"]},
            "default": ["whisper"],
        }
        config = parse_engines_config(data, "test")
        self.assertEqual(set(config.languages), {"es", "it", "en"})

    def test_normalised_language_codes_must_not_collide(self):
        data = {
            "engines": {"whisper": {"type": "local"}, "parakeet": {"type": "local"}},
            "languages": {"es": ["whisper"], "Spanish": ["parakeet"]},
            "default": ["whisper"],
        }
        with self.assertRaisesRegex(
                EnginesError, r"languages\['Spanish'\] normalizes to 'es', which is already configured"):
            parse_engines_config(data, "test")

    def test_an_unquoted_yaml_boolean_language_key_is_refused(self):
        # YAML 1.1 reads the Norwegian code no as False, which would never match a video
        text = "engines:\n  whisper: {{type: local}}\nlanguages:\n  {key}: [whisper]\n"
        for key, value in (("no", "false"), ("No", "false"), ("off", "false"), ("yes", "true")):
            with self.subTest(key=key):
                with self.assertRaisesRegex(
                        EnginesError, rf"YAML reads as the boolean {value}.*quote.*\"no\": \[\.\.\.\]"):
                    load_engines_file(self.write("engines.yaml", text.format(key=key)))

    def test_a_quoted_norwegian_key_is_accepted(self):
        text = "engines:\n  whisper: {{type: local}}\nlanguages:\n  {key}: [whisper]\n"
        for key in ('"no"', "'no'", "norwegian", "nb", "nor"):
            with self.subTest(key=key):
                config = load_engines_file(self.write("engines.yaml", text.format(key=key)))
                self.assertEqual(config.languages, {"no": ["whisper"]})

    def test_top_level_must_be_a_mapping(self):
        with self.assertRaisesRegex(EnginesError, r"engines config 'test' must be a mapping"):
            parse_engines_config([], "test")

    def test_engines_must_be_a_present_mapping(self):
        for data in ({}, {"engines": []}):
            with self.subTest(data=data):
                with self.assertRaisesRegex(EnginesError, r"engines config 'test' has no 'engines' mapping"):
                    parse_engines_config(data, "test")

    def test_languages_must_be_a_mapping(self):
        data = {"engines": {}, "languages": [], "default": []}
        with self.assertRaisesRegex(
                EnginesError, r"engines config 'test' has a 'languages' value that is not a mapping"):
            parse_engines_config(data, "test")

    def test_default_must_be_a_list(self):
        data = {"engines": {}, "languages": {}, "default": "whisper"}
        with self.assertRaisesRegex(
                EnginesError, r"engines config 'test' has a 'default' value that is not a list"):
            parse_engines_config(data, "test")

    def test_language_engines_must_be_a_list(self):
        data = {"engines": {"whisper": {"type": "local"}},
                "languages": {"es": "whisper"}, "default": []}
        with self.assertRaisesRegex(EnginesError, r"languages\['es'\] must be a list of engine names"):
            parse_engines_config(data, "test")

    def test_default_entries_must_be_strings(self):
        data = {"engines": {"whisper": {"type": "local"}}, "languages": {}, "default": [1]}
        with self.assertRaisesRegex(EnginesError, r"'default' must be a list of engine names"):
            parse_engines_config(data, "test")

    def test_unknown_engine_in_languages(self):
        data = {"engines": {"whisper": {"type": "local"}},
                "languages": {"es": ["whisper", "nope"]}, "default": ["whisper"]}
        with self.assertRaisesRegex(EnginesError, r"unknown engine 'nope' in languages\['es'\]"):
            parse_engines_config(data, "test")

    def test_unknown_engine_in_default(self):
        data = {"engines": {"whisper": {"type": "local"}},
                "languages": {}, "default": ["nope"]}
        with self.assertRaisesRegex(EnginesError, r"unknown engine 'nope' in 'default'"):
            parse_engines_config(data, "test")

    def test_unknown_type(self):
        data = {"engines": {"foo": {"type": "wut"}}, "languages": {}, "default": ["foo"]}
        with self.assertRaisesRegex(EnginesError, r"unknown engine type 'wut' \(expected 'local' or 'api'\)"):
            parse_engines_config(data, "test")

    def test_engine_spec_must_be_a_mapping(self):
        data = {"engines": {"foo": "local"}, "languages": {}, "default": []}
        with self.assertRaisesRegex(EnginesError, r"engine 'foo' must be a mapping with a 'type'"):
            parse_engines_config(data, "test")

    def test_model_must_be_a_string(self):
        data = {"engines": {"foo": {"type": "local", "model": 123}},
                "languages": {}, "default": ["foo"]}
        with self.assertRaisesRegex(EnginesError, r"engine 'foo' has a 'model' value that is not a string"):
            parse_engines_config(data, "test")

    def test_url_must_be_a_string(self):
        data = {"engines": {"foo": {"type": "api", "url": 8080}},
                "languages": {}, "default": ["foo"]}
        with self.assertRaisesRegex(EnginesError, r"engine 'foo' has a 'url' value that is not a string"):
            parse_engines_config(data, "test")

    def test_api_key_env_must_be_a_string(self):
        data = {"engines": {"foo": {"type": "api", "url": "http://localhost:8000/v1",
                                    "api_key_env": ["A"]}},
                "languages": {}, "default": ["foo"]}
        with self.assertRaisesRegex(EnginesError, r"engine 'foo' has an 'api_key_env' value that is not a string"):
            parse_engines_config(data, "test")

    def test_api_key_env_must_not_be_blank(self):
        data = {"engines": {"foo": {"type": "api", "url": "http://localhost:8000/v1",
                                    "api_key_env": "  "}},
                "languages": {}, "default": ["foo"]}
        with self.assertRaisesRegex(EnginesError, r"engine 'foo' has a blank 'api_key_env'"):
            parse_engines_config(data, "test")

    def test_missing_url_for_api(self):
        data = {"engines": {"foo": {"type": "api"}}, "languages": {}, "default": ["foo"]}
        with self.assertRaisesRegex(EnginesError, r"api engine 'foo' has no 'url'"):
            parse_engines_config(data, "test")

    def test_api_key_env_not_set_when_chosen(self):
        data = {
            "engines": {"parakeet": {"type": "api", "url": "http://localhost:8000/v1",
                                     "api_key_env": "MISSING_KEY"}},
            "languages": {"it": ["parakeet"]},
            "default": ["parakeet"],
        }
        with mock.patch.dict(os.environ, {"PARAKEET_API_KEY": "unused"}, clear=False), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MISSING_KEY", None)
            with self.assertRaisesRegex(EnginesError, r"api engine 'parakeet' needs its API key env var 'MISSING_KEY'"):
                parse_engines_config(data, "test")

    def test_api_key_env_set_when_chosen_passes(self):
        data = {
            "engines": {"parakeet": {"type": "api", "url": "http://localhost:8000/v1",
                                     "api_key_env": "SET_KEY"}},
            "languages": {"it": ["parakeet"]},
            "default": ["parakeet"],
        }
        with mock.patch.dict(os.environ, {"SET_KEY": "x"}):
            config = parse_engines_config(data, "test")
        self.assertEqual(config.languages["it"], ["parakeet"])

    def test_defined_but_not_chosen_api_needs_no_key(self):
        # an api engine that no language or default references is never chosen,
        # so its api_key_env may be unset
        data = {
            "engines": {
                "whisper": {"type": "local"},
                "parakeet": {"type": "api", "url": "http://localhost:8000/v1",
                             "api_key_env": "UNSET_BUT_UNCHOSEN"},
            },
            "languages": {"es": ["whisper"]},
            "default": ["whisper"],
        }
        os.environ.pop("UNSET_BUT_UNCHOSEN", None)
        config = parse_engines_config(data, "test")
        self.assertEqual(config.languages["es"], ["whisper"])

    def test_refuses_sk_key(self):
        data = {"engines": {"whisper": {"type": "local", "model": "sk-abc123"}},
                "languages": {}, "default": ["whisper"]}
        with self.assertRaisesRegex(EnginesError, r"looks like an API key"):
            parse_engines_config(data, "test")

    def test_refuses_gsk_key(self):
        data = {"engines": {"whisper": {"type": "local", "model": "gsk_abc123"}},
                "languages": {}, "default": ["whisper"]}
        with self.assertRaisesRegex(EnginesError, r"looks like an API key"):
            parse_engines_config(data, "test")

    def test_refuses_forty_character_base64_key(self):
        planted = "A" * 40  # a 40-character base64-shaped value
        data = {"engines": {"whisper": {"type": "local", "model": planted}},
                "languages": {}, "default": ["whisper"]}
        with self.assertRaisesRegex(EnginesError, r"looks like an API key"):
            parse_engines_config(data, "test")

    def test_refuses_url_with_user_password_or_query(self):
        for url in ("http://u:p@host", "http://u@host", "http://host?key=value"):
            with self.subTest(url=url):
                data = {"engines": {"api": {"type": "api", "url": url}},
                        "languages": {}, "default": ["api"]}
                with self.assertRaisesRegex(EnginesError, r"must not carry a user, password or query string"):
                    parse_engines_config(data, "test")

    def test_missing_file_is_an_error(self):
        with self.assertRaisesRegex(EnginesError, r"cannot read engines file"):
            load_engines_file(self.temp_dir / "nope.yaml")

    def test_unknown_extension_is_an_error(self):
        path = self.write("engines.txt", "engines: {}\n")
        with self.assertRaisesRegex(EnginesError, r"must be \.yaml, \.yml or \.json"):
            load_engines_file(path)

    def test_bad_yaml_is_an_error(self):
        path = self.write("engines.yaml", "engines: [unclosed\n")
        with self.assertRaisesRegex(EnginesError, r"cannot read engines file .*invalid YAML"):
            load_engines_file(path)

    def test_bad_json_is_an_error(self):
        path = self.write("engines.json", '{"engines": [}')
        with self.assertRaisesRegex(EnginesError, r"cannot read engines file .*invalid JSON"):
            load_engines_file(path)


class TestShowEngines(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_show_engines_"))
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)
        self.env = mock.patch.dict(os.environ, {"PARAKEET_API_KEY": "unused"})
        self.env.start()
        self.addCleanup(self.env.stop)
        # Point the default lookup directory at an empty temp dir so the host's
        # real ~/.config cannot leak in.
        self.dir_patch = mock.patch.object(video_subtitles, "ENGINES_CONFIG_DIR", self.temp_dir)
        self.dir_patch.start()
        self.addCleanup(self.dir_patch.stop)

    def run_show(self, argv):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(argv)
        return code, stdout.getvalue()

    def test_show_engines_needs_no_video(self):
        code, out = self.run_show(["--show-engines"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "engines (built-in defaults)\n  default: whisper\n")

    def test_show_engines_lists_resolved_choices_and_source(self):
        path = self.temp_dir / "engines.yaml"
        path.write_text(EXAMPLE_YAML, encoding="utf-8")
        code, out = self.run_show(["--show-engines", "--engines-file", str(path)])
        self.assertEqual(code, 0)
        self.assertEqual(
            out,
            f"engines ({path})\n"
            "  es: whisper, parakeet\n"
            "  it: parakeet, whisper\n"
            "  default: whisper\n",
        )

    def test_show_engines_validation_error_exits_2(self):
        path = self.temp_dir / "bad.yaml"
        path.write_text("engines:\n  whisper:\n    type: bogus\n", encoding="utf-8")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["--show-engines", "--engines-file", str(path)])
        self.assertEqual(code, 2)
        self.assertIn("unknown engine type 'bogus'", stderr.getvalue())

    def test_env_var_path_is_used(self):
        path = self.temp_dir / "engines.yaml"
        path.write_text(EXAMPLE_YAML, encoding="utf-8")
        with mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_ENGINES": str(path)}):
            code, out = self.run_show(["--show-engines"])
        self.assertEqual(code, 0)
        self.assertIn(f"engines ({path})", out)

    def test_default_yaml_path_is_used(self):
        path = self.temp_dir / "engines.yaml"
        path.write_text(EXAMPLE_YAML, encoding="utf-8")
        code, out = self.run_show(["--show-engines"])
        self.assertEqual(code, 0)
        self.assertIn(f"engines ({path})", out)

    def test_url_error_does_not_echo_credentials(self):
        path = self.temp_dir / "secret.yaml"
        path.write_text(
            "engines:\n  remote:\n    type: api\n    url: http://user:s3cret@host/v1\n"
            "languages: {}\ndefault: [remote]\n",
            encoding="utf-8",
        )
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["--show-engines", "--engines-file", str(path)])
        self.assertEqual(code, 2)
        self.assertIn("engine 'remote' has a 'url' that must not carry", stderr.getvalue())
        self.assertNotIn("s3cret", stderr.getvalue())
        self.assertNotIn("http://user", stderr.getvalue())

    def test_missing_input_shows_the_home_view(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                mock.patch.dict(os.environ, {"VIDEO_SUBTITLES_OUTPUT": "axi"}):
            code = main([])
        self.assertEqual(code, 0)
        self.assertIn("bin:", stdout.getvalue())
        self.assertIn("next_commands[3]:", stdout.getvalue())

    def test_input_is_now_optional_in_the_parser(self):
        args = build_parser().parse_args(["--show-engines"])
        self.assertIsNone(args.input)
        self.assertTrue(args.show_engines)


class TestEngineRouting(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_engine_routing_"))
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)
        self.video = self.temp_dir / "clip.mp4"
        self.video.write_text("dummy", encoding="utf-8")
        self.wav = self.temp_dir / "clip.wav"
        self.engines_file = self.temp_dir / "engines.yaml"
        self.engines_file.write_text(EXAMPLE_YAML, encoding="utf-8")
        self.env = mock.patch.dict(os.environ, {"PARAKEET_API_KEY": "env-secret"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def run_main(
        self, argv, detected="it", load_side_effect=None, build_side_effect=None, health_result=True,
        after_build=None,
    ):
        import numpy as np

        self.loaded_models = []

        def load_model(model_size="medium", **kwargs):
            model = mock.Mock(name=f"WhisperModel({model_size})")
            if isinstance(detected, Exception):
                model.detect_language.side_effect = detected
            elif isinstance(detected, list):
                model.detect_language.side_effect = [(lang, 0.9, []) for lang in detected]
            else:
                model.detect_language.return_value = (detected, 0.9, [])
            self.loaded_models.append(model)
            return model, "cpu", "int8"

        @contextlib.contextmanager
        def extracted_audio(*args, **kwargs):
            yield self.wav

        def cues(wav_path, **kwargs):
            return video_subtitles.PipelineResult(
                language=kwargs.get("language") or "und",
                language_probability=1.0,
                duration=0.0,
                cues=[],
                stages={},
            )

        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "extract_audio_track", extracted_audio), \
                mock.patch.object(video_subtitles, "_read_wav_16k", return_value=np.zeros(960000, dtype=np.float32)), \
                mock.patch.object(video_subtitles, "export_subtitles"), \
                mock.patch.object(video_subtitles, "write_hole_report"), \
                mock.patch.object(
                    video_subtitles, "load_whisper_model",
                    side_effect=load_side_effect or load_model,
                ) as self.load, \
                mock.patch.object(
                    video_subtitles, "check_remote_api_health", return_value=health_result,
                ) as self.health, \
                mock.patch.object(
                    video_subtitles, "build_cues", side_effect=build_side_effect or cues,
                ) as self.build, \
                self.assertLogs("video_subtitles", level="INFO") as logs:
            code = main(argv)
            if after_build is not None:
                after_build()
        self.logs = "\n".join(logs.output)
        return code

    def test_example_file_routes_italian_to_parakeet_and_spanish_to_whisper(self):
        code = self.run_main([str(self.video), "--engines-file", str(self.engines_file)], detected="Italian")
        self.assertEqual(code, 0)
        kwargs = self.build.call_args[1]
        self.assertIsNone(kwargs["model"])
        self.assertEqual(kwargs["api_url"], "http://localhost:8000/v1")
        self.assertEqual(kwargs["remote_model"], "parakeet-tdt")
        self.assertEqual(kwargs["language"], "it")
        self.assertEqual(kwargs["api_key"], "env-secret")
        self.health.assert_called_once_with(
            "http://localhost:8000/v1", timeout=600.0, api_key="env-secret"
        )
        self.assertIn(f"engine for it: parakeet (from {self.engines_file})", self.logs)
        self.assertNotIn("env-secret", self.logs)
        audio = self.loaded_models[0].detect_language.call_args[1]["audio"]
        self.assertEqual(len(audio), 30 * 16000)
        self.assertEqual(
            self.loaded_models[0].detect_language.call_args[1]["language_detection_segments"], 1
        )

        code = self.run_main([str(self.video), "--engines-file", str(self.engines_file)], detected="es")
        self.assertEqual(code, 0)
        kwargs = self.build.call_args[1]
        self.assertIs(kwargs["model"], self.loaded_models[0])
        self.assertIsNone(kwargs["api_url"])
        self.assertEqual(kwargs["remote_model"], "large-v3")
        self.assertEqual(kwargs["language"], "es")
        self.health.assert_not_called()
        self.assertIn(f"engine for es: whisper (from {self.engines_file})", self.logs)

    def test_model_and_api_url_flags_win_without_probing(self):
        code = self.run_main([
            str(self.video), "--engines-file", str(self.engines_file), "--model", "tiny", "--language", "it",
        ])
        self.assertEqual(code, 0)
        self.assertEqual(self.load.call_args[1]["model_size"], "tiny")
        self.assertIs(self.build.call_args[1]["model"], self.loaded_models[0])
        self.loaded_models[0].detect_language.assert_not_called()
        self.health.assert_not_called()

        code = self.run_main([
            str(self.video), "--engines-file", str(self.engines_file),
            "--api-url", "http://override:9000", "--language", "it",
        ])
        self.assertEqual(code, 0)
        self.load.assert_not_called()
        self.health.assert_called_once_with("http://override:9000", api_key=None)
        self.assertEqual(self.build.call_args[1]["api_url"], "http://override:9000")
        self.assertEqual(self.build.call_args[1]["remote_model"], "large-v3")

    def test_unknown_language_uses_default(self):
        code = self.run_main([str(self.video), "--engines-file", str(self.engines_file)], detected="xx")
        self.assertEqual(code, 0)
        self.assertIs(self.build.call_args[1]["model"], self.loaded_models[0])
        self.assertEqual(self.build.call_args[1]["language"], "xx")
        self.assertIn(f"engine for xx: whisper (from {self.engines_file})", self.logs)
        self.health.assert_not_called()

    def test_explicit_language_skips_probe(self):
        code = self.run_main([
            str(self.video), "--engines-file", str(self.engines_file), "--language", "it",
        ])
        self.assertEqual(code, 0)
        self.load.assert_not_called()
        self.health.assert_called_once()
        self.assertEqual(self.build.call_args[1]["language"], "it")

    def test_remote_default_skips_probe_and_logs_unknown_language(self):
        config = dict(EXAMPLE)
        config["default"] = ["parakeet"]
        self.engines_file = self.engines_file.with_suffix(".json")
        self.engines_file.write_text(json.dumps(config), encoding="utf-8")

        code = self.run_main([str(self.video), "--engines-file", str(self.engines_file)])
        self.assertEqual(code, 0)
        self.load.assert_not_called()
        self.health.assert_called_once()
        self.assertIsNone(self.build.call_args[1]["language"])
        self.assertIn("Source language is unknown", self.logs)
        self.assertIn(f"engine for default: parakeet (from {self.engines_file})", self.logs)

    def test_failed_probe_uses_default_and_logs_unknown_language(self):
        code = self.run_main(
            [str(self.video), "--engines-file", str(self.engines_file)],
            detected=RuntimeError("probe failed"),
        )
        self.assertEqual(code, 0)
        self.assertEqual(self.load.call_count, 1)
        self.assertIs(self.build.call_args[1]["model"], self.loaded_models[0])
        self.assertIsNone(self.build.call_args[1]["language"])
        self.assertIn("Source language is unknown", self.logs)
        self.assertIn("probe failed", self.logs)
        self.assertIn(f"engine for default: whisper (from {self.engines_file})", self.logs)

    def test_translate_to_still_uses_the_config(self):
        with mock.patch.object(video_subtitles, "check_llm_api", return_value=True), \
                mock.patch.object(video_subtitles, "translate_cues", return_value=[]):
            code = self.run_main([
                str(self.video), "--engines-file", str(self.engines_file),
                "--translate-to", "en", "--llm-url", "http://llm:9000", "--llm-model", "translator",
            ], detected="it")
        self.assertEqual(code, 0)
        self.assertEqual(self.build.call_args[1]["api_url"], "http://localhost:8000/v1")
        self.assertEqual(self.build.call_args[1]["language"], "it")
        self.assertNotIn("Ignoring the engines file", self.logs)

    def test_bad_config_is_a_usage_error_before_transcription(self):
        stderr = io.StringIO()
        with mock.patch.object(video_subtitles, "ensure_ffmpeg") as ffmpeg, \
                contextlib.redirect_stderr(stderr):
            code = main([str(self.video), "--engines-file", str(self.temp_dir / "missing.yaml")])
        self.assertEqual(code, 2)
        self.assertIn("cannot read engines file", stderr.getvalue())
        ffmpeg.assert_not_called()

    def test_direct_translate_ignores_config_with_one_log_line(self):
        code = self.run_main([
            str(self.video), "--engines-file", str(self.engines_file), "--task", "translate", "--language", "it",
        ])
        self.assertEqual(code, 0)
        self.assertEqual(self.load.call_args[1]["model_size"], "medium")
        self.assertEqual(self.build.call_args[1]["task"], "translate")
        self.assertIs(self.build.call_args[1]["model"], self.loaded_models[0])
        self.health.assert_not_called()
        self.assertEqual(self.logs.count("Ignoring the engines file for --task translate"), 1)
        self.assertNotIn("engine for it:", self.logs)

    def test_api_key_is_redacted_from_engine_errors(self):
        def cues(wav_path, **kwargs):
            raise RuntimeError("remote server echoed env-secret")

        code = self.run_main(
            [str(self.video), "--engines-file", str(self.engines_file), "--language", "it", "-v"],
            build_side_effect=cues,
        )
        self.assertEqual(code, 1)
        self.assertNotIn("env-secret", self.logs)
        self.assertIn("remote server echoed <redacted>", self.logs)

    def test_remote_request_error_does_not_echo_api_key(self):
        self.wav.write_bytes(b"wav")
        request = video_subtitles.httpx.Request(
            "POST", "http://localhost:8000/v1", extensions={"timeout": {}}
        )
        response = video_subtitles.httpx.Response(
            500, text="remote server echoed env-secret", request=request
        )
        with mock.patch.object(
            video_subtitles.httpx.Client, "stream", autospec=True, return_value=contextlib.nullcontext(response)
        ):
            with self.assertRaises(RuntimeError) as raised:
                video_subtitles.request_remote_inference(
                    "http://localhost:8000/v1", self.wav, api_key="env-secret"
                )
        self.assertNotIn("env-secret", str(raised.exception))
        self.assertIn("remote server echoed <redacted>", str(raised.exception))

    def test_timeout_redaction_preserves_the_httpx_cause(self):
        self.wav.write_bytes(b"wav")
        with mock.patch.object(
            video_subtitles.httpx.Client, "stream", autospec=True, side_effect=video_subtitles.httpx.ReadTimeout("slow env-secret")
        ):
            with self.assertRaises(RuntimeError) as raised:
                video_subtitles.request_remote_inference(
                    "http://localhost:8000/v1", self.wav, api_key="env-secret"
                )
        self.assertIsInstance(raised.exception.__cause__, video_subtitles.httpx.TimeoutException)
        self.assertNotIn("env-secret", str(raised.exception))
        self.assertNotIn("env-secret", str(raised.exception.__cause__))

    def test_repair_only_uses_the_selected_api_engine(self):
        subtitle = "1\n00:00:00,000 --> 00:00:01,000\nCiao\n"
        (self.temp_dir / "clip.it.srt").write_text(subtitle, encoding="utf-8")
        (self.temp_dir / "clip.en.srt").write_text(subtitle, encoding="utf-8")

        def no_holes(cues, *args, **kwargs):
            return cues, []

        with mock.patch.object(video_subtitles, "check_llm_api", return_value=True), \
                mock.patch.object(video_subtitles, "detect_speech_regions", return_value=[]), \
                mock.patch.object(video_subtitles, "find_music_spans_or_warn", return_value=None), \
                mock.patch.object(video_subtitles, "_wav_duration", return_value=1.0), \
                mock.patch.object(video_subtitles, "repair_caption_holes", side_effect=no_holes), \
                mock.patch.object(video_subtitles, "make_slice_transcriber") as slice_transcriber:
            code = self.run_main([
                str(self.video), "--engines-file", str(self.engines_file),
                "--repair-only", "--language", "it", "--translate-to", "en",
                "--llm-url", "http://llm:9000", "--llm-model", "translator",
            ])
        self.assertEqual(code, 0, self.logs)
        kwargs = slice_transcriber.call_args[1]
        self.assertIsNone(kwargs["model"])
        self.assertEqual(kwargs["api_url"], "http://localhost:8000/v1")
        self.assertEqual(kwargs["remote_model"], "parakeet-tdt")
        self.assertEqual(kwargs["api_key"], "env-secret")
        self.build.assert_not_called()

    def test_empty_default_logs_unknown_and_rejects_an_unlisted_language(self):
        config = dict(EXAMPLE)
        config["default"] = []
        self.engines_file = self.engines_file.with_suffix(".json")
        self.engines_file.write_text(json.dumps(config), encoding="utf-8")

        code = self.run_main([str(self.video), "--engines-file", str(self.engines_file)])
        self.assertEqual(code, 1)
        self.assertIn("Source language is unknown", self.logs)
        self.assertIn("default list is empty", self.logs)
        self.load.assert_not_called()
        self.health.assert_not_called()
        self.build.assert_not_called()

    def test_failed_lazy_health_check_fails_the_video(self):
        code = self.run_main(
            [str(self.video), "--engines-file", str(self.engines_file), "--language", "it"],
            health_result=False,
        )
        self.assertEqual(code, 1)
        self.health.assert_called_once()
        self.build.assert_not_called()
        self.assertIn("Failed to connect to remote Whisper server", self.logs)
        self.assertNotIn("env-secret", self.logs)

    def test_api_engine_cannot_use_the_local_cuda_reload_guard(self):
        config = parse_engines_config(EXAMPLE, "test")
        runtime = video_subtitles.EngineRuntime(config)
        runtime.current = video_subtitles.LoadedEngine(config.engines["parakeet"])
        with self.assertRaisesRegex(RuntimeError, "not a local faster-whisper engine"):
            runtime.reload_current_on_cpu()

    def test_redact_error_keeps_clean_errors_and_preserves_inference_type(self):
        runtime = video_subtitles.EngineRuntime(parse_engines_config(EXAMPLE, "test"))
        clean = RuntimeError("unrelated failure")
        self.assertIs(runtime.redact_error(clean), clean)

        redacted = runtime.redact_error(video_subtitles.InferenceError("failed with env-secret"))
        self.assertIsInstance(redacted, video_subtitles.InferenceError)
        self.assertEqual(str(redacted), "failed with <redacted>")
        self.assertNotIn("env-secret", str(redacted))

    def test_two_language_batch_loads_and_health_checks_each_engine_once(self):
        second = self.temp_dir / "second.mp4"
        second.write_text("dummy", encoding="utf-8")
        code = self.run_main(
            [str(self.temp_dir), "--engines-file", str(self.engines_file)], detected=["it", "es"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(self.load.call_count, 1)
        self.assertEqual(self.health.call_count, 1)
        self.assertEqual(self.loaded_models[0].detect_language.call_count, 2)
        self.assertEqual(self.build.call_count, 2)
        self.assertEqual(self.build.call_args_list[0][1]["api_url"], "http://localhost:8000/v1")
        self.assertIs(self.build.call_args_list[1][1]["model"], self.loaded_models[0])

    def test_configured_local_engine_reloads_on_cpu_after_cuda_failure(self):
        gpu_model = mock.Mock(name="gpu")
        gpu_model.detect_language.return_value = ("es", 0.9, [])
        cpu_model = mock.Mock(name="cpu")

        def load_model(*args, **kwargs):
            if not self.loaded_models:
                self.loaded_models.append(gpu_model)
                return gpu_model, "cuda", "float16"
            self.loaded_models.append(cpu_model)
            return cpu_model, "cpu", "int8"

        calls = []
        def cues(wav_path, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise video_subtitles.InferenceError("cuDNN failed")
            return video_subtitles.PipelineResult("es", 1.0, 0.0, [], {})

        code = self.run_main(
            [str(self.video), "--engines-file", str(self.engines_file)],
            load_side_effect=load_model,
            build_side_effect=cues,
        )
        self.assertEqual(code, 0)
        self.assertEqual(self.load.call_count, 2)
        self.assertEqual(self.load.call_args[1]["model_size"], "large-v3")
        self.assertEqual(self.load.call_args[1]["device"], "cpu")
        self.assertIs(calls[1]["model"], cpu_model)
        self.assertIsNone(calls[1]["api_url"])
        gpu_model.detect_language.assert_called_once()


    def test_fallback_engines_are_passed_without_loading_them(self):
        def load_fallback():
            fallbacks = self.build.call_args.kwargs["fallback_engines"]
            self.assertEqual(len(fallbacks), 1)
            self.load.assert_not_called()
            self.health.assert_called_once()

            fallback = fallbacks[0]()
            self.assertEqual(fallback.spec.name, "whisper")
            self.load.assert_called_once_with(
                model_size="large-v3", device=None, compute_type=None
            )

        code = self.run_main([
            str(self.video), "--engines-file", str(self.engines_file), "--language", "it",
        ], after_build=load_fallback)
        self.assertEqual(code, 0)

    def test_no_engine_fallback_disables_the_fallback_list(self):
        code = self.run_main([
            str(self.video), "--engines-file", str(self.engines_file), "--language", "it",
            "--no-engine-fallback",
        ])
        self.assertEqual(code, 0)
        self.assertEqual(self.build.call_args.kwargs["fallback_engines"], [])


class TestEngineFallback(unittest.TestCase):
    def setUp(self):
        self.model = mock.Mock(name="looping_engine")
        self.fallback = video_subtitles.LoadedEngine(
            video_subtitles.EngineSpec(name="parakeet", type="local", model="parakeet-tdt"),
            model=mock.Mock(name="fallback_engine"),
        )

    def run_build(self, initial, fallback_engines=None, slices=None):
        info = SimpleNamespace(duration=12.0, language="it", language_probability=0.9)
        self.model.transcribe.return_value = (iter(initial), info)
        slices = slices if slices is not None else mock.Mock(return_value=[])
        with mock.patch.object(video_subtitles, "detect_speech_regions", return_value=[]), \
                mock.patch.object(video_subtitles, "make_slice_transcriber", return_value=slices) as maker:
            result = video_subtitles.build_cues(
                Path("unused.wav"), model=self.model, show_progress=False,
                source_name="clip.mp4",
                **({} if fallback_engines is None else {"fallback_engines": fallback_engines}),
            )
        return result, maker, slices

    @staticmethod
    def repeated_segments(count, text="loop"):
        return [
            SimpleNamespace(start=float(i), end=float(i + 1), text=f" {text}", words=None)
            for i in range(count)
        ]

    def assert_fallback_not_called(self, result, maker, slices):
        maker.assert_not_called()
        slices.assert_not_called()
        self.assertNotIn("engine_fallback", result.stages)

    def test_loop_is_replaced_by_next_engine_and_reported(self):
        slices = mock.Mock(return_value=[
            {"start": 0.0, "end": 4.0, "text": " Primo", "words": None},
            {"start": 5.0, "end": 9.0, "text": " Secondo", "words": None},
        ])
        with self.assertLogs(video_subtitles.logger, level="INFO") as logs:
            result, maker, slices = self.run_build(
                self.repeated_segments(10), [self.fallback], slices,
            )

        self.assertEqual([cue.text for cue in result.cues], ["Primo", "Secondo"])
        self.assertEqual([cue.index for cue in result.cues], [1, 2])
        slices.assert_called_once_with(0.0, 10.0)
        self.assertIs(maker.call_args.kwargs["model"], self.fallback.model)
        self.assertEqual(maker.call_args.kwargs["language"], "it")
        stage = result.stages["engine_fallback"]
        self.assertEqual(stage["spans"], 1)
        self.assertEqual(stage["attempts"], 1)
        self.assertEqual(stage["repaired"], 1)
        self.assertEqual(stage["unresolved"], 0)
        self.assertIsInstance(stage["seconds"], (int, float))
        output = "\n".join(logs.output)
        self.assertIn("clip.mp4", output)
        self.assertIn("00:00:00,000 --> 00:00:10,000", output)
        self.assertIn("parakeet", output)

    def test_loop_on_every_engine_keeps_original_and_warns(self):
        slices = mock.Mock(return_value=self.repeated_segments(10, "fallback loop"))
        with self.assertLogs(video_subtitles.logger, level="WARNING") as logs:
            result, _, slices = self.run_build(
                self.repeated_segments(10), [self.fallback], slices,
            )

        self.assertEqual([cue.text for cue in result.cues], ["loop"] * 10)
        slices.assert_called_once_with(0.0, 10.0)
        self.assertEqual(result.stages["engine_fallback"]["repaired"], 0)
        self.assertEqual(result.stages["engine_fallback"]["unresolved"], 1)
        output = "\n".join(logs.output)
        self.assertIn("00:00:00,000 --> 00:00:10,000", output)
        self.assertIn("Keeping the original", output)

    def test_empty_fallback_replies_keep_original_and_try_every_engine(self):
        second_fallback = video_subtitles.LoadedEngine(
            video_subtitles.EngineSpec(name="whisper", type="local"),
            model=mock.Mock(name="empty_engine"),
        )
        slices = mock.Mock(return_value=[])
        with self.assertLogs(video_subtitles.logger, level="WARNING") as logs:
            result, _, slices = self.run_build(
                self.repeated_segments(10), [self.fallback, second_fallback], slices,
            )

        self.assertEqual([cue.text for cue in result.cues], ["loop"] * 10)
        self.assertEqual(slices.call_count, 2)
        stage = result.stages["engine_fallback"]
        self.assertEqual(stage["attempts"], 2)
        self.assertEqual(stage["repaired"], 0)
        self.assertEqual(stage["unresolved"], 1)
        self.assertIn("Keeping the original", "\n".join(logs.output))

    def test_hallucinated_fallback_reply_is_dropped_and_original_kept(self):
        slices = mock.Mock(return_value=[
            {"start": 0.0, "end": 4.0, "text": " Thanks for watching!", "words": None},
        ])
        with self.assertLogs(video_subtitles.logger, level="INFO") as logs:
            result, _, _ = self.run_build(
                self.repeated_segments(10), [self.fallback], slices,
            )

        self.assertEqual([cue.text for cue in result.cues], ["loop"] * 10)
        stage = result.stages["engine_fallback"]
        self.assertEqual(stage["repaired"], 0)
        self.assertEqual(stage["unresolved"], 1)
        output = "\n".join(logs.output)
        self.assertIn("Dropped a Whisper hallucination at 00:00:00,000", output)
        self.assertIn("Thanks for watching!", output)
        self.assertIn("Keeping the original", output)
        self.assertNotIn("Engine fallback repaired", output)

    def test_fallback_candidates_are_clamped_to_the_loop_span(self):
        slices = mock.Mock(return_value=[
            {"start": -0.5, "end": 2.0, "text": " Primo", "words": None},
            {"start": 9.8, "end": 9.9, "text": " Si", "words": None},
        ])
        result, _, _ = self.run_build(self.repeated_segments(10), [self.fallback], slices)

        self.assertEqual([cue.text for cue in result.cues], ["Primo", "Si"])
        self.assertEqual(result.cues[0].start, 0.0)
        self.assertEqual(result.cues[-1].end, 10.0)

    def test_fallback_candidate_that_clamps_to_zero_length_is_dropped(self):
        slices = mock.Mock(return_value=[
            {"start": 1.0, "end": 8.0, "text": " Recuperato", "words": None},
            {"start": 10.0, "end": 10.0, "text": " Fuori", "words": None},
        ])
        result, _, _ = self.run_build(self.repeated_segments(10), [self.fallback], slices)

        self.assertEqual([cue.text for cue in result.cues], ["Recuperato"])
        self.assertTrue(all(cue.end > cue.start for cue in result.cues))

    def test_fallback_candidates_are_duration_normalized(self):
        short = mock.Mock(return_value=[
            {"start": 1.0, "end": 1.2, "text": " Si", "words": None},
        ])
        short_result, _, _ = self.run_build(self.repeated_segments(10), [self.fallback], short)
        self.assertAlmostEqual(short_result.cues[0].end, 2.0)

        long = mock.Mock(return_value=[
            {"start": 0.0, "end": 10.0, "text": " Primo", "words": None},
        ])
        long_result, _, _ = self.run_build(self.repeated_segments(10), [self.fallback], long)
        self.assertAlmostEqual(long_result.cues[0].end, 1.5)

    def test_fallback_uses_word_timings_and_clamps_segment_overlap(self):
        slices = mock.Mock(return_value=[
            {
                "start": 0.0, "end": 1.0, "text": " Q&A time",
                "words": [
                    {"word": " Q", "start": 0.0, "end": 0.2, "probability": 0.9},
                    {"word": "&A", "start": 0.2, "end": 0.4, "probability": 0.8},
                    {"word": " ", "start": 0.4, "end": 0.4},
                    {"word": " time", "start": 0.4, "end": 0.8, "probability": 0.9},
                ],
            },
            {
                "start": 0.5, "end": 0.6, "text": " Next",
                "words": [{"word": " Next", "start": 0.5, "end": 0.6}],
            },
        ])
        result, _, _ = self.run_build(self.repeated_segments(10), [self.fallback], slices)
        self.assertEqual([cue.text for cue in result.cues], ["Q&A time", "Next"])
        self.assertLessEqual(result.cues[0].end, result.cues[1].start)

    def test_next_engine_is_tried_when_the_first_fallback_loops(self):
        second_fallback = video_subtitles.LoadedEngine(
            video_subtitles.EngineSpec(name="whisper", type="local"),
            model=mock.Mock(name="working_engine"),
        )
        slices = mock.Mock(side_effect=[
            self.repeated_segments(10, "fallback loop"),
            [{"start": 1.0, "end": 8.0, "text": " Recuperato", "words": None}],
        ])
        result, _, slices = self.run_build(
            self.repeated_segments(10), [self.fallback, second_fallback], slices,
        )
        self.assertEqual([cue.text for cue in result.cues], ["Recuperato"])
        self.assertEqual(slices.call_count, 2)
        self.assertEqual(result.stages["engine_fallback"]["attempts"], 2)
        self.assertEqual(result.stages["engine_fallback"]["repaired"], 1)

    def test_failed_fallback_does_not_prevent_the_next_engine(self):
        broken = mock.Mock(side_effect=RuntimeError("load failed"))
        slices = mock.Mock(return_value=[
            {"start": 1.0, "end": 8.0, "text": " Recuperato", "words": None},
        ])
        with self.assertLogs(video_subtitles.logger, level="WARNING") as logs:
            result, _, _ = self.run_build(
                self.repeated_segments(10), [broken, self.fallback], slices,
            )
        self.assertEqual([cue.text for cue in result.cues], ["Recuperato"])
        self.assertEqual(result.stages["engine_fallback"]["repaired"], 1)
        self.assertIn("load failed", "\n".join(logs.output))

    def test_each_looping_span_is_repaired_after_earlier_cue_counts_change(self):
        initial = self.repeated_segments(10) + [
            SimpleNamespace(start=10.0, end=11.0, text=" Middle", words=None),
        ] + [
            SimpleNamespace(start=11.0 + i, end=12.0 + i, text=" Second loop", words=None)
            for i in range(10)
        ]

        def reply(start, end):
            text = "Primo" if start == 0.0 else "Terzo"
            first_start = start if start == 0.0 else start - 0.5
            return [
                {"start": first_start, "end": start + 2.0, "text": f" {text}", "words": None},
                {"start": end - 2.0, "end": end, "text": " Fine", "words": None},
            ]

        slices = mock.Mock(side_effect=reply)
        with self.assertLogs(video_subtitles.logger, level="INFO") as logs:
            result, _, slices = self.run_build(initial, [self.fallback], slices)
        self.assertEqual(
            [cue.text for cue in result.cues],
            ["Primo", "Fine", "Middle", "Terzo", "Fine"],
        )
        self.assertEqual([cue.index for cue in result.cues], [1, 2, 3, 4, 5])
        self.assertEqual(result.cues[3].start, 11.0)
        self.assertEqual(slices.call_args_list, [mock.call(0.0, 10.0), mock.call(11.0, 21.0)])
        self.assertEqual(result.stages["engine_fallback"]["spans"], 2)
        self.assertEqual(result.stages["engine_fallback"]["repaired"], 2)
        self.assertEqual("\n".join(logs.output).count("Engine fallback repaired"), 2)

    def test_five_cue_repeat_is_never_retranscribed(self):
        result, maker, slices = self.run_build(self.repeated_segments(5), [self.fallback])
        self.assertEqual([cue.text for cue in result.cues], ["loop"] * 5)
        self.assertEqual(result.stages["repetition_guard"]["longest"], 5)
        self.assert_fallback_not_called(result, maker, slices)

    def test_spans_without_loops_are_never_retranscribed(self):
        initial = [
            SimpleNamespace(start=0.0, end=2.0, text=" Primo", words=None),
            SimpleNamespace(start=3.0, end=5.0, text=" Secondo", words=None),
        ]
        result, maker, slices = self.run_build(initial, [self.fallback])
        self.assertEqual([cue.text for cue in result.cues], ["Primo", "Secondo"])
        self.assert_fallback_not_called(result, maker, slices)

    def test_one_engine_list_makes_no_fallback_call(self):
        result, maker, slices = self.run_build(self.repeated_segments(10), [])
        self.assertEqual([cue.text for cue in result.cues], ["loop"] * 10)
        self.assert_fallback_not_called(result, maker, slices)

    def test_split_phrase_loop_is_warned_and_counted(self):
        splits = [" ein kleiner Schuh, ein kleiner Schuh,", " kleiner Schuh,", " ein kleiner Schuh, ein"]
        initial = [SimpleNamespace(start=0.0, end=2.0, text=" Wo ist mein Schuh?", words=None)] + [
            SimpleNamespace(start=float(i + 2), end=float(i + 3), text=splits[i % 3], words=None)
            for i in range(30)
        ]
        with self.assertLogs(video_subtitles.logger, level="WARNING") as logs:
            result, maker, slices = self.run_build(initial)
        output = "\n".join(logs.output)
        self.assertIn("short phrase repeated across cues, worst is cues 2-31", output)
        self.assertIn("--beam-size 1, --temperature 0.2", output)
        self.assertEqual(result.stages["repetition_guard"]["runs"], 1)
        self.assertEqual(result.stages["repetition_guard"]["longest"], 30)
        self.assert_fallback_not_called(result, maker, slices)

    def test_loop_both_checks_flag_counts_once(self):
        initial = self.repeated_segments(12, "ein kleiner Schuh, ein kleiner Schuh,")
        self.assertTrue(video_subtitles.detect_word_loops(
            [video_subtitles.SubtitleCue(i + 1, 0.0, 1.0, [s.text]) for i, s in enumerate(initial)]
        ))
        with self.assertLogs(video_subtitles.logger, level="WARNING") as logs:
            result, _, _ = self.run_build(initial)
        output = "\n".join(logs.output)
        self.assertIn("run(s) of identical cue text", output)
        self.assertIn("short phrase repeated across cues", output)
        self.assertEqual(result.stages["repetition_guard"]["runs"], 1)
        self.assertEqual(result.stages["repetition_guard"]["longest"], 12)

    def test_build_cues_without_fallback_argument_behaves_as_before(self):
        result, maker, slices = self.run_build(self.repeated_segments(10))
        self.assertEqual([cue.text for cue in result.cues], ["loop"] * 10)
        self.assertEqual(result.stages["repetition_guard"]["longest"], 10)
        self.assert_fallback_not_called(result, maker, slices)


if __name__ == "__main__":
    unittest.main()