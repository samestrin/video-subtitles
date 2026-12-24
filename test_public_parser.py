import copy
from pathlib import Path
import tempfile
import unittest

import video_subtitles


PUBLIC_FLAG_DESTS = {
    "against", "api_key", "api_timeout", "api_url", "axi", "beam_size", "check",
    "compute_type", "device", "embed", "engines", "engines_file", "fill_gaps",
    "fill_gaps_model", "fill_gaps_url", "from_subs", "full", "help", "json",
    "lang_check_threshold", "language", "llm_api_key", "llm_model", "llm_url",
    "max_line_len", "max_lines", "min", "min_gap", "min_hole", "min_music_gap",
    "model", "no_engine_fallback", "no_vad", "no_word_timestamps", "output_dir",
    "output_format", "overwrite", "recommend", "repair_only", "sample_clips",
    "sample_seconds", "show_engines", "skip_hole_repair", "skip_lang_check",
    "sub_lang_tag", "task", "temperature", "translate_to", "verbose", "version",
}


class TestOptionActions(unittest.TestCase):
    def test_returns_only_actions_with_option_strings(self):
        actions = video_subtitles.option_actions(video_subtitles.build_parser())
        self.assertEqual({action.dest for action in actions}, PUBLIC_FLAG_DESTS)
        self.assertTrue(all(action.option_strings for action in actions))


class TestPublicFlagTable(unittest.TestCase):
    def test_keys_are_unchanged(self):
        self.assertEqual(set(video_subtitles.PUBLIC_FLAG_TABLE), PUBLIC_FLAG_DESTS)


class TestSuppliedOptions(unittest.TestCase):
    def test_reports_the_same_options(self):
        cases = [
            ([], set()),
            (["--language", "es"], {"language"}),
            (["--max-line-len", "42"], {"max_line_len"}),
            (["--no-vad"], {"no_vad"}),
            (["--verbose"], {"verbose"}),
        ]
        for argv, expected in cases:
            with self.subTest(argv=argv):
                self.assertEqual(video_subtitles.supplied_options(argv), expected)

    def test_leaves_public_flag_table_defaults_untouched(self):
        before = {
            dest: copy.deepcopy(action.default)
            for dest, action in video_subtitles.PUBLIC_FLAG_TABLE.items()
        }
        video_subtitles.supplied_options(["--language", "es"])
        self.assertEqual(
            {dest: action.default for dest, action in video_subtitles.PUBLIC_FLAG_TABLE.items()},
            before,
        )


class TestRecommendUsageError(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.video = Path(folder.name) / "clip.mp4"
        self.video.write_bytes(b"")

    def usage_error(self, *flags):
        argv = ["--recommend", str(self.video), *flags]
        parser = video_subtitles.build_parser()
        args = parser.parse_args(argv)
        return video_subtitles.recommend_usage_error(parser, args, argv)

    def test_refuses_the_same_flags(self):
        cases = [
            (("--translate-to", "en"), "--recommend cannot be combined with --translate-to."),
            (("--check",), "--recommend cannot be combined with --check."),
            (("--against", "clip.en.srt"), "--recommend cannot be combined with --against."),
            (("--overwrite",), "--recommend cannot be combined with --overwrite."),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags):
                self.assertEqual(self.usage_error(*flags), expected)


if __name__ == "__main__":
    unittest.main()
