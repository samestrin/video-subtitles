"""
test_translation_check.py - --check on a source and translated pair (epic 07 T3), with no model or network call.

fixtures/check/translation/source.es.srt is the source of every pair. good.en.srt is its translation and
yields no finding; each other <problem>.en.srt is good.en.srt with one problem and yields exactly that finding.
"""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import video_subtitles
from video_subtitles import SubtitleCue, check_translation_pair, parse_subtitle_file

from test_subtitle_check import FINDING_KEYS, no_network, run_main

PAIRS = Path(__file__).resolve().parent / "fixtures" / "check" / "translation"
SOURCE = PAIRS / "source.es.srt"

# fixture -> (check, severity, cue numbers) of its one finding. missing_cue numbers the source cue,
# the others the translated cues.
EXPECTED = {
    "missing_cue.en.srt": ("missing_cue", "error", [5]),
    "merged_cues.en.srt": ("merged_cues", "warn", [5]),
    "split_cue.en.srt": ("split_cue", "warn", [4, 5]),
    "extra_cue.en.srt": ("extra_cue", "warn", [12]),
    "misaligned.en.srt": ("misaligned", "warn", [3]),
    "untranslated.en.srt": ("untranslated", "error", [6]),
    "source_language.en.srt": ("untranslated", "error", [6]),
    "wrong_language.en.srt": ("wrong_language", "error", [6]),
    "length_ratio.en.srt": ("length_ratio", "warn", [6]),
    "filler.en.srt": ("filler", "warn", [2, 4, 6]),
    "line_limits.en.srt": ("over_line_limits", "warn", [9]),
}


def check_pair(name, source_lang="es", target_lang="en", **kwargs):
    return check_translation_pair(
        parse_subtitle_file(SOURCE), parse_subtitle_file(PAIRS / name), source_lang, target_lang, **kwargs
    )


def cue(index, start, end, *lines):
    return SubtitleCue(index, start, end, list(lines))


class TestPairFixtures(unittest.TestCase):
    def test_each_pair_yields_exactly_its_finding(self):
        for name, (check, severity, cues) in EXPECTED.items():
            with self.subTest(fixture=name):
                report = check_pair(name)
                self.assertEqual(len(report.findings), 1, report.findings)
                finding = report.findings[0]
                self.assertEqual(set(finding), FINDING_KEYS)
                self.assertEqual((finding["check"], finding["severity"], finding["cues"]), (check, severity, cues))
                self.assertEqual(report.skipped, {})

    def test_good_pair_yields_none(self):
        report = check_pair("good.en.srt")
        self.assertEqual(report.findings, [])
        self.assertEqual(report.skipped, {})

    def test_every_fixture_is_covered(self):
        self.assertEqual(
            {p.name for p in PAIRS.glob("*.srt")}, set(EXPECTED) | {"source.es.srt", "good.en.srt"}
        )

    def test_evidence_names_the_cues_of_both_files(self):
        self.assertIn("source cue 5", check_pair("missing_cue.en.srt").findings[0]["evidence"])
        self.assertIn("source cues 5-6", check_pair("merged_cues.en.srt").findings[0]["evidence"])
        self.assertIn("source cue 4", check_pair("split_cue.en.srt").findings[0]["evidence"])
        self.assertIn("identical to the source", check_pair("untranslated.en.srt").findings[0]["evidence"])
        self.assertIn("Spanish", check_pair("source_language.en.srt").findings[0]["evidence"])
        self.assertIn("English", check_pair("wrong_language.en.srt").findings[0]["evidence"])

    def test_deterministic(self):
        self.assertEqual(check_pair("filler.en.srt").findings, check_pair("filler.en.srt").findings)


class TestPairChecks(unittest.TestCase):
    def test_line_limits_follow_max_line_len_and_max_lines(self):
        self.assertEqual(check_pair("good.en.srt", max_line_len=20).findings[0]["check"], "over_line_limits")
        self.assertEqual(check_pair("line_limits.en.srt", max_lines=3).findings, [])

    def test_lyrics_line_limits_leave_room_for_the_note_marks(self):
        source = [cue(1, 0, 3, "♪ Las ruedas del autobús giran y giran sin parar ♪")]
        fits = [cue(1, 0, 3, "♪ The wheels on the bus go round ♪", "♪ and round all day long ♪")]
        self.assertEqual(check_translation_pair(source, fits, "es", "en").findings, [])

    def test_long_translation_is_a_length_outlier(self):
        source = [cue(1, 0, 3, "Sí, claro, por supuesto.")]
        long = [cue(1, 0, 3, "Yes, of course, naturally, I would be very happy to come along with you all tonight.")]
        report = check_translation_pair(source, long, "es", "en", max_line_len=100)
        self.assertEqual([f["check"] for f in report.findings], ["length_ratio"])

    def test_short_lines_are_not_compared_by_length(self):
        source = [cue(1, 0, 1, "Sí."), cue(2, 1, 2, "¡Corre!")]
        translated = [cue(1, 0, 1, "Yes, sure."), cue(2, 1, 2, "Run, run, run!")]
        self.assertEqual(check_translation_pair(source, translated, "es", "en").findings, [])

    def test_identical_lines_already_in_the_target_language_are_kept(self):
        # translate_cues keeps lyrics already in the target language; a short name stays as it is
        source = [cue(1, 0, 3, "♪ The wheels on the bus go round and round ♪"), cue(2, 3, 4, "Ramírez.")]
        self.assertEqual(check_translation_pair(source, list(source), "es", "en").findings, [])

    def test_lyrics_are_not_scored_for_language(self):
        source = [cue(1, 0, 3, "♪ Volare, oh oh, cantare, oh oh oh oh ♪")]
        translated = [cue(1, 0, 3, "♪ Volare, oh oh, cantare, oh oh, oh oh ♪")]
        self.assertEqual(check_translation_pair(source, translated, "es", "en").findings, [])

    def test_empty_cues_are_left_to_the_empty_cue_check(self):
        source = [cue(1, 0, 3, "No sé qué estás haciendo aquí, mi amor."), cue(2, 3, 4)]
        translated = [cue(1, 0, 3), cue(2, 3, 4)]
        self.assertEqual(check_translation_pair(source, translated, "es", "en").findings, [])

    def test_same_translation_of_short_source_lines_is_not_filler(self):
        # "Vale.", "Bueno." and "De acuerdo." can all be "Okay."; only lines of 20+ letters count
        source = [cue(1, 0, 1, "Vale."), cue(2, 2, 3, "Bueno."), cue(3, 4, 5, "De acuerdo.")]
        translated = [cue(n, 2 * n - 2, 2 * n - 1, "Okay.") for n in range(1, 4)]
        self.assertEqual(check_translation_pair(source, translated, "es", "en").findings, [])

    def test_filler_cues_get_only_the_filler_finding(self):
        # Italian filler would also be wrong_language for each cue; filler explains them once
        lines = ["No sé qué estás haciendo aquí, mi amor.", "¿Dónde está el dinero que te di ayer?",
                 "Te lo juro por mi madre, yo no fui."]
        source = [cue(n, 3 * n, 3 * n + 2, line) for n, line in enumerate(lines, start=1)]
        translated = [cue(n, 3 * n, 3 * n + 2, "Non capisco cosa stai dicendo adesso.") for n in range(1, 4)]
        report = check_translation_pair(source, translated, "es", "en")
        self.assertEqual([(f["check"], f["cues"]) for f in report.findings], [("filler", [1, 2, 3])])

    def test_same_translation_of_a_repeated_source_is_not_filler(self):
        line = "No sé qué estás haciendo aquí, mi amor."
        source = [cue(n, 2 * n, 2 * n + 1, line) for n in range(1, 5)]
        translated = [cue(n, 2 * n, 2 * n + 1, "I don't know what you're doing here.") for n in range(1, 5)]
        self.assertEqual(check_translation_pair(source, translated, "es", "en").findings, [])

    def test_unknown_languages_skip_only_the_language_checks(self):
        report = check_pair("untranslated.en.srt", source_lang=None, target_lang=None)
        self.assertEqual([f["check"] for f in report.findings], ["untranslated"])
        self.assertEqual(report.skipped, {
            "untranslated": "skipped: language unknown; only lines identical to the source are checked",
            "wrong_language": "skipped: language unknown",
        })
        # With the source language unknown, a line still in Spanish is only known to be not in English
        self.assertEqual(
            [f["check"] for f in check_pair("source_language.en.srt", source_lang=None).findings], ["wrong_language"]
        )
        self.assertEqual(check_pair("wrong_language.en.srt", target_lang=None).findings, [])

    def test_languages_the_detector_lacks_are_skipped(self):
        report = check_pair("good.en.srt", source_lang="gl", target_lang="haw")
        self.assertEqual(report.findings, [])
        self.assertEqual(report.skipped, {
            "untranslated": "skipped: the detector cannot check 'gl'; only lines identical to the source are checked",
            "wrong_language": "skipped: the detector cannot check 'haw'",
        })

    def test_zero_length_cues_pair_with_their_copy(self):
        source = [cue(1, 0, 2, "No sé qué estás haciendo aquí, mi amor."), cue(2, 2, 2, "¡Ay!"), cue(3, 2, 4, "Vamos.")]
        translated = [cue(1, 0, 2, "I don't know what you're doing here, my love."), cue(2, 2, 2, "Ouch!"),
                      cue(3, 2, 4, "Let's go.")]
        self.assertEqual(check_translation_pair(source, translated, "es", "en").findings, [])

    def test_norwegian_is_named_in_the_evidence(self):
        source = [cue(1, 0, 3, "Jeg vet ikke hva du gjør her, kjære deg.")]
        report = check_translation_pair(source, [cue(1, 0, 3, "Jeg vet ikke hva du gjør her i kveld, kjære.")], "no", "en")
        self.assertEqual([f["check"] for f in report.findings], ["untranslated"])
        self.assertIn("Norwegian", report.findings[0]["evidence"])

    def test_no_model_or_network_call(self):
        with no_network() as guards:
            for name in EXPECTED:
                check_pair(name)
        for guard in guards:
            guard.assert_not_called()


class TestPairCheckMode(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="test_translation_check_"))
        self.video = self.dir / "clip.mp4"
        self.video.write_bytes(b"dummy")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_json(self, argv, duration=40.0):
        with no_network() as guards, \
                mock.patch.object(video_subtitles, "probe_media_duration", return_value=duration):
            code, out, err = run_main(argv + ["--json"])
        for guard in guards:
            guard.assert_not_called()
        return code, (json.loads(out)["files"] if out else None), err

    def pair_files(self, translation="good.en.srt", source_tag="es", target_tag="en"):
        shutil.copy(SOURCE, self.dir / f"clip.{source_tag}.srt")
        shutil.copy(PAIRS / translation, self.dir / f"clip.{target_tag}.srt")

    def test_video_pair_found_by_name_with_roles_from_the_flags(self):
        self.pair_files()
        code, files, _ = self.run_json([str(self.video), "--check", "--language", "es", "--translate-to", "en"])
        self.assertEqual(code, 0)
        self.assertEqual([Path(f["path"]).name for f in files], ["clip.en.srt", "clip.es.srt", "clip.en.srt"])
        pair = files[2]
        self.assertEqual(Path(pair["source"]).name, "clip.es.srt")
        self.assertEqual((pair["findings"], pair["skipped"]), ([], {}))

    def test_video_pair_with_a_problem_exits_1(self):
        self.pair_files("wrong_language.en.srt")
        code, files, _ = self.run_json([str(self.video), "--check", "--language", "es", "--translate-to", "en"])
        self.assertEqual(code, 1)
        self.assertEqual([f["check"] for f in files[2]["findings"]], ["wrong_language"])

    def test_pair_without_language_is_never_guessed(self):
        self.pair_files("wrong_language.en.srt")
        code, files, _ = self.run_json([str(self.video), "--check", "--translate-to", "en"])
        self.assertEqual(code, 0)
        pair = files[-1]
        self.assertEqual(pair["findings"], [])
        self.assertIsNone(pair["source"])
        self.assertIn("--language", pair["skipped"]["translation"])

    def test_same_source_and_target_is_not_a_pair(self):
        self.pair_files()
        code, files, _ = self.run_json([str(self.video), "--check", "--language", "en", "--translate-to", "en"])
        self.assertEqual(code, 0)
        self.assertIn("same language", files[-1]["skipped"]["translation"])

    def test_missing_source_file_is_said(self):
        shutil.copy(PAIRS / "good.en.srt", self.dir / "clip.en.srt")
        code, files, _ = self.run_json([str(self.video), "--check", "--language", "es", "--translate-to", "en"])
        self.assertEqual(code, 0)
        self.assertIn("clip.es", files[-1]["skipped"]["translation"])

    def test_no_translate_to_checks_no_pair(self):
        self.pair_files("wrong_language.en.srt")
        code, files, _ = self.run_json([str(self.video), "--check", "--language", "es"])
        self.assertEqual(code, 0)
        self.assertTrue(all("source" not in f for f in files))

    def test_no_file_in_the_target_language_checks_no_pair(self):
        self.pair_files("wrong_language.en.srt")
        code, files, _ = self.run_json([str(self.video), "--check", "--language", "es", "--translate-to", "fr"])
        self.assertEqual(code, 0)
        self.assertTrue(all("source" not in f for f in files))

    def test_only_source_file_pairs_across_formats(self):
        # find_check_subtitle_files takes the SRT and the VTT only where no SRT exists, so
        # clip.es.srt and clip.en.vtt are the pair a run left; with one source file there is no doubt
        shutil.copy(SOURCE, self.dir / "clip.es.srt")
        cues = parse_subtitle_file(PAIRS / "missing_cue.en.srt")
        (self.dir / "clip.en.vtt").write_text(video_subtitles.render_vtt(cues), encoding="utf-8")
        code, files, _ = self.run_json([str(self.video), "--check", "--language", "es", "--translate-to", "en"])
        self.assertEqual(code, 1)
        pair = files[-1]
        self.assertEqual((Path(pair["path"]).name, Path(pair["source"]).name), ("clip.en.vtt", "clip.es.srt"))
        self.assertEqual([f["check"] for f in pair["findings"]], ["missing_cue"])

    def test_srt_and_vtt_pairs_by_format(self):
        self.pair_files()
        for tag, name in (("es", "source.es.srt"), ("en", "missing_cue.en.srt")):
            cues = parse_subtitle_file(PAIRS / name)
            (self.dir / f"clip.{tag}.vtt").write_text(video_subtitles.render_vtt(cues), encoding="utf-8")
        code, files, _ = self.run_json([
            str(self.video), "--check", "--language", "es", "--translate-to", "en", "--output-format", "both",
        ])
        self.assertEqual(code, 1)
        pairs = {Path(f["path"]).name: f for f in files if "source" in f}
        self.assertEqual(Path(pairs["clip.en.srt"]["source"]).name, "clip.es.srt")
        self.assertEqual(Path(pairs["clip.en.vtt"]["source"]).name, "clip.es.vtt")
        self.assertEqual(pairs["clip.en.srt"]["findings"], [])
        self.assertEqual([f["check"] for f in pairs["clip.en.vtt"]["findings"]], ["missing_cue"])

    def test_against_takes_roles_from_the_command_line(self):
        code, files, _ = self.run_json([
            str(SOURCE), "--check", "--against", str(PAIRS / "source_language.en.srt"),
        ])
        self.assertEqual(code, 1)
        self.assertEqual(
            [Path(f["path"]).name for f in files], ["source.es.srt", "source_language.en.srt", "source_language.en.srt"]
        )
        pair = files[2]
        self.assertEqual(pair["source"], str(SOURCE))
        # the languages come from the file names (es, en)
        self.assertEqual([f["check"] for f in pair["findings"]], ["untranslated"])
        self.assertEqual(pair["skipped"], {})

    def test_against_with_untagged_files_and_language_flags(self):
        source, translated = self.dir / "a.srt", self.dir / "b.srt"
        shutil.copy(SOURCE, source)
        shutil.copy(PAIRS / "wrong_language.en.srt", translated)
        code, files, _ = self.run_json([str(source), "--check", "--against", str(translated)])
        self.assertEqual(code, 0)
        self.assertEqual(files[2]["skipped"]["wrong_language"], "skipped: language unknown")
        code, files, _ = self.run_json([
            str(source), "--check", "--against", str(translated), "--language", "es", "--translate-to", "en",
        ])
        self.assertEqual(code, 1)
        self.assertEqual([f["check"] for f in files[2]["findings"]], ["wrong_language"])

    def test_against_a_video_with_several_files_needs_language(self):
        self.pair_files()
        shutil.copy(PAIRS / "good.en.srt", self.dir / "clip.srt")
        translated = self.dir / "other.srt"
        shutil.copy(PAIRS / "missing_cue.en.srt", translated)
        code, files, _ = self.run_json([str(self.video), "--check", "--against", str(translated)])
        self.assertEqual(code, 0)
        self.assertIn("--language", files[-1]["skipped"]["translation"])
        code, files, _ = self.run_json([
            str(self.video), "--check", "--against", str(translated), "--language", "es",
        ])
        self.assertEqual(code, 1)
        self.assertEqual(Path(files[-1]["source"]).name, "clip.es.srt")
        self.assertEqual([f["check"] for f in files[-1]["findings"]], ["missing_cue"])

    def test_against_the_same_file_is_not_a_pair(self):
        code, files, _ = self.run_json([str(SOURCE), "--check", "--against", str(SOURCE)])
        self.assertEqual(code, 0)
        self.assertIn("same file", files[-1]["skipped"]["translation"])

    def test_against_a_file_of_the_video_itself(self):
        self.pair_files("missing_cue.en.srt")
        code, files, _ = self.run_json([
            str(self.video), "--check", "--against", str(self.dir / "clip.en.srt"), "--language", "es",
        ])
        self.assertEqual(code, 1)
        self.assertEqual(Path(files[-1]["source"]).name, "clip.es.srt")
        self.assertEqual([f["check"] for f in files[-1]["findings"]], ["missing_cue"])

    def test_text_report_names_the_pair(self):
        with no_network():
            code, out, _ = run_main([str(SOURCE), "--check", "--against", str(PAIRS / "filler.en.srt")])
        self.assertEqual(code, 1)
        self.assertIn(f"{PAIRS / 'filler.en.srt'} (translation of {SOURCE}): 1 finding(s)", out)
        self.assertIn("[warn] filler", out)


if __name__ == "__main__":
    unittest.main()
