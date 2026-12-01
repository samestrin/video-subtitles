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

    def test_missing_input_is_a_usage_error(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as cm:
            main([])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("the following arguments are required: input", stderr.getvalue())

    def test_input_is_now_optional_in_the_parser(self):
        args = build_parser().parse_args(["--show-engines"])
        self.assertIsNone(args.input)
        self.assertTrue(args.show_engines)


if __name__ == "__main__":
    unittest.main()