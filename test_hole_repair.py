"""
test_hole_repair.py - Caption hole repair (review follow-up).

Every fixture is generated here: cue lists, fake transcribers that return fixed text,
and WAV files made with FFmpeg from silence or a tone. No show audio or text.
"""

import contextlib
import io
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import video_subtitles
from video_subtitles import (
    CaptionHole,
    SubtitleCue,
    check_ffmpeg_installed,
    find_caption_holes,
    hole_report_lines,
    main,
    make_slice_transcriber,
    mark_lyrics,
    parse_subtitle_file,
    render_srt,
    repair_caption_holes,
    translate_cues,
    translate_new_cues,
    write_hole_report,
)


def seg(start, end, text):
    return {"start": start, "end": end, "text": text}


class FakeSlices:
    """
    A fake slice transcriber. replies maps a time to the text heard there: a slice that
    contains the time returns one 1.5 s segment of that text, on the full-file clock.
    """

    def __init__(self, replies=None, fail=False):
        self.replies = replies or {}
        self.fail = fail
        self.calls = []

    def __call__(self, start, end):
        self.calls.append((round(start, 3), round(end, 3)))
        if self.fail:
            raise RuntimeError("server down")
        return [seg(t, t + 1.5, text) for t, text in sorted(self.replies.items()) if start <= t < end]


def cue(index, start, end, text):
    return SubtitleCue(index, start, end, [text])


def texts(cues):
    return [c.text for c in cues]


def repair(cues, regions, slices, duration=60.0, **kwargs):
    return repair_caption_holes(cues, duration, regions, slices, language="es", **kwargs)


class TestFindCaptionHoles(unittest.TestCase):
    def test_speech_with_no_cue_is_a_no_cue_hole(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]
        holes = find_caption_holes(cues, [(4.0, 7.0)], 12.0)
        self.assertEqual([(h.start, h.end, h.kind, h.speech) for h in holes], [(4.0, 7.0, "no_cue", True)])

    def test_cue_ending_inside_speech_is_ended_early(self):
        cues = [cue(1, 0.0, 3.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]
        holes = find_caption_holes(cues, [(0.5, 6.0)], 12.0)
        self.assertEqual([(h.start, h.end, h.kind) for h in holes], [(3.0, 6.0, "ended_early")])
        self.assertIs(holes[0].cue, cues[0])

    def test_speech_starting_within_slack_after_a_cue_is_ended_early(self):
        cues = [cue(1, 0.0, 3.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]
        self.assertEqual(find_caption_holes(cues, [(3.2, 6.0)], 12.0)[0].kind, "ended_early")
        self.assertEqual(find_caption_holes(cues, [(3.5, 6.0)], 12.0)[0].kind, "no_cue")

    def test_holes_under_min_hole_are_ignored(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]
        self.assertEqual(find_caption_holes(cues, [(4.0, 5.2)], 12.0), [])
        self.assertEqual(len(find_caption_holes(cues, [(4.0, 5.2)], 12.0, min_hole=1.0)), 1)

    def test_long_gap_is_a_hole_whatever_the_voice_detector_says(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 40.0, 42.0, "Adiós.")]
        holes = find_caption_holes(cues, None, 70.0)
        self.assertEqual(
            [(h.start, h.end, h.kind) for h in holes], [(2.0, 40.0, "long_gap"), (42.0, 70.0, "long_gap")]
        )
        self.assertEqual(find_caption_holes(cues, None, 70.0, min_gap=40.0), [])

    def test_speech_inside_a_long_gap_is_left_to_the_long_gap(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 40.0, 42.0, "Adiós.")]
        holes = find_caption_holes(cues, [(10.0, 14.0)], 42.0)
        self.assertEqual([h.kind for h in holes], ["long_gap"])

    def test_marking_rule(self):
        self.assertFalse(CaptionHole(1.0, 3.0, "no_cue", speech=True).lyrics)
        self.assertTrue(CaptionHole(1.0, 3.0, "no_cue", speech=False).lyrics)
        self.assertTrue(CaptionHole(1.0, 30.0, "long_gap").lyrics)


class TestRepairCaptionHoles(unittest.TestCase):
    def test_dropped_stretch_is_transcribed_again_and_inserted_at_the_right_time(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]
        slices = FakeSlices({4.5: "Estamos de nuevo aquí."})
        out, holes = repair(cues, [(4.0, 7.0)], slices, duration=12.0)
        # 0.5 s of padding on each side of the hole
        self.assertEqual(slices.calls, [(3.5, 7.5)])
        self.assertEqual(texts(out), ["Hola.", "Estamos de nuevo aquí.", "Adiós."])
        self.assertEqual([c.index for c in out], [1, 2, 3])
        self.assertEqual((out[1].start, out[1].end), (4.5, 6.0))
        self.assertEqual([(h.kind, h.status) for h in holes], [("no_cue", "repaired")])
        # A dialogue hole found by the voice detector is not marked as lyrics
        self.assertNotIn("♪", out[1].text)

    def test_cue_that_ended_early_is_extended_without_a_model_call(self):
        cues = [cue(1, 0.0, 3.0, "Hola, ¿qué tal?"), cue(2, 10.0, 12.0, "Adiós.")]
        slices = FakeSlices()
        out, holes = repair(cues, [(0.5, 6.0)], slices, duration=12.0)
        self.assertEqual(out[0].end, 6.0)
        self.assertEqual(slices.calls, [])
        self.assertEqual([(h.kind, h.status) for h in holes], [("ended_early", "extended")])

    def test_extension_stops_before_the_next_cue(self):
        cues = [cue(1, 0.0, 3.0, "Hola, ¿qué tal?"), cue(2, 5.0, 7.0, "Adiós.")]
        out, _ = repair(cues, [(0.5, 6.0)], FakeSlices(), duration=12.0)
        self.assertAlmostEqual(out[0].end, 5.0 - video_subtitles.CUE_GAP)
        self.assertLess(out[0].end, out[1].start)

    def test_gap_left_before_the_next_cue_is_not_a_hole(self):
        # Even with a tiny --min-hole, the 0.08 s left before the next cue is never transcribed
        cues = [cue(1, 0.0, 3.0, "Hola, ¿qué tal?"), cue(2, 5.0, 7.0, "Adiós.")]
        slices = FakeSlices()
        out, holes = repair(cues, [(0.5, 6.0)], slices, duration=12.0, min_hole=0.05)
        self.assertEqual(slices.calls, [])
        self.assertEqual([(h.kind, h.status) for h in holes], [("ended_early", "extended")])

    def test_extension_stops_at_the_hard_maximum(self):
        cues = [cue(1, 0.0, 3.0, "Hola, ¿qué tal?"), cue(2, 18.0, 19.0, "Adiós.")]
        out, holes = repair(cues, [(0.5, 16.0)], FakeSlices(), duration=19.0)
        self.assertEqual(out[0].end, video_subtitles.HOLE_MAX_CUE_SECONDS)
        self.assertEqual(holes[0].status, "extended")

    def test_cue_already_at_the_maximum_stays_a_hole(self):
        cues = [cue(1, 0.0, 10.0, "Hola, ¿qué tal?"), cue(2, 18.0, 19.0, "Adiós.")]
        out, holes = repair(cues, [(0.5, 16.0)], FakeSlices(), duration=19.0)
        self.assertEqual(out[0].end, 10.0)
        self.assertEqual(holes[0].status, "empty")

    def test_speech_past_the_extension_cap_is_transcribed_again(self):
        # Review finding: the 6 s after the capped cue were neither transcribed nor reported
        cues = [cue(1, 0.0, 3.0, "Hola, ¿qué tal?"), cue(2, 17.0, 19.0, "Adiós.")]
        slices = FakeSlices({11.0: "Y luego seguimos aquí."})
        out, holes = repair(cues, [(0.5, 16.0)], slices, duration=19.0)
        self.assertEqual(out[0].end, video_subtitles.HOLE_MAX_CUE_SECONDS)
        self.assertEqual(slices.calls, [(9.5, 16.5)])
        self.assertEqual(texts(out), ["Hola, ¿qué tal?", "Y luego seguimos aquí.", "Adiós."])
        self.assertEqual([(h.kind, h.status) for h in holes], [("ended_early", "extended"), ("no_cue", "repaired")])

    def test_speech_past_the_extension_cap_that_stays_empty_is_reported(self):
        cues = [cue(1, 0.0, 3.0, "Hola, ¿qué tal?"), cue(2, 17.0, 19.0, "Adiós.")]
        _, holes = repair(cues, [(0.5, 16.0)], FakeSlices(), duration=19.0)
        lines = hole_report_lines(holes)
        self.assertEqual(len(lines), 1)
        self.assertIn("00:00:10,000 --> 00:00:16,000", lines[0])

    def test_silent_slice_stays_a_reported_hole(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]
        out, holes = repair(cues, [(4.0, 7.0)], FakeSlices(), duration=12.0)
        self.assertEqual(texts(out), ["Hola.", "Adiós."])
        self.assertEqual(holes[0].status, "empty")
        lines = hole_report_lines(holes)
        self.assertEqual(len(lines), 1)
        self.assertIn("00:00:04", lines[0])
        self.assertIn("no caption", lines[0])

    def test_failed_slice_stays_a_reported_hole(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]
        with self.assertLogs(video_subtitles.logger, "WARNING"):
            out, holes = repair(cues, [(4.0, 7.0)], FakeSlices(fail=True), duration=12.0)
        self.assertEqual(texts(out), ["Hola.", "Adiós."])
        self.assertEqual(holes[0].status, "failed")
        self.assertIn("failed", hole_report_lines(holes)[0])

    def test_new_cues_pass_through_the_loop_check(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 20.0, 22.0, "Adiós.")]
        slices = FakeSlices({4.0: "¡Vamos!", 6.0: "¡Vamos!", 8.0: "¡Vamos!"})
        out, holes = repair(cues, [(3.5, 10.0)], slices, duration=22.0)
        self.assertEqual(texts(out), ["Hola.", "Adiós."])
        self.assertEqual(holes[0].status, "empty")

    def test_new_cues_pass_through_the_language_check(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]
        slices = FakeSlices({4.5: "I really do not know what you mean by that."})
        out, holes = repair(cues, [(4.0, 7.0)], slices, duration=12.0)
        self.assertEqual(texts(out), ["Hola.", "Adiós."])
        self.assertEqual(holes[0].status, "empty")

    def test_text_repeating_a_neighbour_is_not_inserted_twice(self):
        cues = [cue(1, 0.0, 3.6, "Hola, buenas noches."), cue(2, 10.0, 12.0, "Adiós.")]
        slices = FakeSlices({3.6: "Hola, buenas noches."})
        out, _ = repair(cues, [(4.0, 7.0)], slices, duration=12.0)
        self.assertEqual(texts(out), ["Hola, buenas noches.", "Adiós."])

    def test_new_cue_is_clamped_between_its_neighbours(self):
        cues = [cue(1, 0.0, 3.6, "Hola."), cue(2, 7.2, 9.0, "Adiós.")]
        # Heard in the padding, so it starts before the previous cue ends
        slices = FakeSlices({3.55: "Estamos de nuevo aquí y otra vez."})
        out, _ = repair(cues, [(4.0, 7.0)], slices, duration=12.0)
        self.assertEqual(len(out), 3)
        self.assertGreaterEqual(out[1].start, out[0].end)
        self.assertLessEqual(out[1].end, out[2].start)

    def test_long_gap_with_text_gets_lyrics_cues(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 40.0, 42.0, "Adiós.")]
        slices = FakeSlices({10.0: "Bailando toda la noche"})
        out, holes = repair(cues, None, slices, duration=42.0)
        self.assertEqual(texts(out), ["Hola.", "♪ Bailando toda la noche ♪", "Adiós."])
        self.assertEqual([(h.kind, h.status) for h in holes], [("long_gap", "repaired")])
        # A 38 s gap is cut in two windows of at most 30 s (plus the padding)
        self.assertEqual(len(slices.calls), 2)
        self.assertTrue(all(b - a <= video_subtitles.LONG_GAP_WINDOW + 1.0 for a, b in slices.calls))

    def test_long_gap_lyrics_in_another_language_are_kept(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 40.0, 42.0, "Adiós.")]
        slices = FakeSlices({10.0: "My love, he has got nothing at all"})
        out, _ = repair(cues, None, slices, duration=42.0)
        self.assertEqual(texts(out)[1], "♪ My love, he has got nothing at all ♪")

    def test_long_gap_that_returns_nothing_stays_empty_and_unreported(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 40.0, 42.0, "Adiós.")]
        out, holes = repair(cues, None, FakeSlices(), duration=42.0)
        self.assertEqual(texts(out), ["Hola.", "Adiós."])
        self.assertEqual(holes[0].status, "empty")
        self.assertEqual(hole_report_lines(holes), [])

    def test_hole_the_voice_detector_did_not_call_speech_is_marked(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]
        hole = CaptionHole(4.0, 7.0, "no_cue", speech=False)
        with mock.patch.object(video_subtitles, "find_caption_holes", return_value=[hole]):
            out, _ = repair(cues, None, FakeSlices({4.5: "Bailando toda la noche"}), duration=12.0)
        self.assertEqual(texts(out)[1], "♪ Bailando toda la noche ♪")

    def test_input_cues_are_not_reordered_or_dropped(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 2.5, 4.0, "¿Qué tal?")]
        out, holes = repair(cues, [(0.0, 3.9)], FakeSlices(), duration=4.0)
        self.assertEqual(texts(out), ["Hola.", "¿Qué tal?"])
        self.assertEqual(holes, [])


class TestRepairDetails(unittest.TestCase):
    def test_overlapping_windows_do_not_add_the_same_words_twice(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 60.0, 62.0, "Adiós.")]

        def slices(start, end):
            # Both windows hear the line at the seam between them
            return [seg(31.0, 33.0, "Bailando toda la noche")]

        out, _ = repair(cues, None, slices, duration=62.0)
        self.assertEqual(texts(out), ["Hola.", "♪ Bailando toda la noche ♪", "Adiós."])

    def test_overlapping_new_cues_are_trimmed_not_stacked(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 12.0, "Adiós.")]

        def slices(start, end):
            return [seg(4.0, 6.0, "Estamos de nuevo aquí."), seg(5.0, 6.5, "Otra vez juntas.")]

        out, _ = repair(cues, [(4.0, 7.0)], slices, duration=12.0)
        self.assertEqual(texts(out), ["Hola.", "Estamos de nuevo aquí.", "Otra vez juntas.", "Adiós."])
        self.assertEqual(out[1].end, out[2].start)

    def test_lyrics_lines_fit_the_line_length_with_their_marks(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 40.0, 42.0, "Adiós.")]
        heard = {10.0: "Bailando toda la noche hasta que salga el sol otra vez"}
        out, _ = repair(cues, None, FakeSlices(heard), duration=42.0, max_line_len=30)
        self.assertTrue(all(len(line) <= 30 for c in out for line in c.lines))
        self.assertTrue(out[1].lines[0].startswith("♪ ") and out[1].lines[-1].endswith(" ♪"))

    def test_log_lists_holes_but_not_empty_long_gaps(self):
        empty_gap = CaptionHole(100.0, 130.0, "long_gap")
        empty_gap.status = "empty"
        fixed = CaptionHole(4.0, 7.0, "no_cue")
        fixed.status = "repaired"
        fixed.cues = [cue(1, 4.5, 6.0, "Hola.")]
        with self.assertLogs(video_subtitles.logger, "INFO") as logs:
            video_subtitles.log_holes([empty_gap, fixed], "clip.mkv")
        text = "\n".join(logs.output)
        self.assertIn("00:00:04,000 - 00:00:07,000", text)
        self.assertIn("1 cue(s) added", text)
        self.assertNotIn("00:01:40", text)
        self.assertIn("long_gap", repr(empty_gap))


class TestLyricsMarks(unittest.TestCase):
    def test_mark_lyrics(self):
        self.assertEqual(mark_lyrics(["La la la"]), ["♪ La la la ♪"])
        self.assertEqual(mark_lyrics(["Uno dos", "tres"]), ["♪ Uno dos", "tres ♪"])
        self.assertEqual(mark_lyrics(["♪ Ya está ♪"]), ["♪ Ya está ♪"])
        self.assertEqual(mark_lyrics([]), [])


class TestHoleReport(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_holes_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_sidecar_lists_still_empty_speech_holes_only(self):
        empty = CaptionHole(65.0, 68.5, "no_cue")
        empty.status = "empty"
        repaired = CaptionHole(70.0, 72.0, "no_cue")
        repaired.status = "repaired"
        music = CaptionHole(100.0, 130.0, "long_gap")
        music.status = "empty"
        path = self.temp_dir / "clip.es.holes.txt"
        write_hole_report(path, [empty, repaired, music])
        content = path.read_text(encoding="utf-8")
        self.assertIn("00:01:05", content)
        self.assertNotIn("00:01:10", content)
        self.assertNotIn("00:01:40", content)

    def test_no_empty_holes_removes_an_old_sidecar(self):
        path = self.temp_dir / "clip.es.holes.txt"
        path.write_text("old", encoding="utf-8")
        write_hole_report(path, [])
        self.assertFalse(path.exists())
        write_hole_report(path, [])  # no file, no error
        self.assertFalse(path.exists())


@unittest.skipUnless(check_ffmpeg_installed(), "FFmpeg is required to cut slices")
class TestSliceTranscriber(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_slices_"))
        self.wav = self.temp_dir / "a.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000",
             "-t", "20", "-ac", "1", str(self.wav)],
            check=True,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_remote_slice_forces_language_turns_vad_off_and_shifts_times(self):
        good = {"start": 0.5, "end": 1.5, "text": " ¡Bienvenidas!", "no_speech_prob": 0.1,
                "avg_logprob": -0.2, "compression_ratio": 1.1,
                "words": [{"word": " ¡Bienvenidas!", "start": 0.5, "end": 1.5}]}
        noise = dict(good, text=" Gracias.", no_speech_prob=0.9)
        with mock.patch.object(video_subtitles, "request_remote_inference",
                               return_value={"segments": [good, noise]}) as req:
            transcribe = make_slice_transcriber(self.wav, api_url="http://whisper", language="es")
            found = transcribe(4.0, 8.0)
        kwargs = req.call_args.kwargs
        self.assertFalse(kwargs["vad_filter"])
        self.assertEqual(kwargs["language"], "es")
        self.assertEqual([s["text"] for s in found], [" ¡Bienvenidas!"])
        self.assertAlmostEqual(found[0]["start"], 4.5)
        self.assertAlmostEqual(found[0]["words"][0]["end"], 5.5)

    def test_local_slice_uses_a_larger_beam(self):
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (
            iter([SimpleNamespace(start=0.2, end=1.0, text=" Hola", no_speech_prob=0.1, avg_logprob=-0.2,
                                  compression_ratio=1.0, words=None)]),
            None,
        )
        transcribe = make_slice_transcriber(self.wav, model=fake_model, language="es")
        found = transcribe(2.0, 5.0)
        kwargs = fake_model.transcribe.call_args.kwargs
        self.assertEqual(kwargs["beam_size"], video_subtitles.HOLE_BEAM_SIZE)
        self.assertGreater(video_subtitles.HOLE_BEAM_SIZE, 5)
        self.assertFalse(kwargs["vad_filter"])
        self.assertEqual(kwargs["language"], "es")
        self.assertAlmostEqual(found[0]["start"], 2.2)

    def test_tone_slice_end_to_end_with_a_fake_local_model(self):
        # Synthetic "music" (a tone) in a long uncaptioned gap: the fake model hears lyrics there
        fake_model = mock.Mock()
        fake_model.transcribe.side_effect = lambda *a, **k: (
            iter([SimpleNamespace(start=1.0, end=3.0, text=" Bailando toda la noche", no_speech_prob=0.1,
                                  avg_logprob=-0.3, compression_ratio=1.0, words=None)]),
            None,
        )
        cues = [cue(1, 0.0, 1.0, "Hola."), cue(2, 19.0, 20.0, "Adiós.")]
        transcribe = make_slice_transcriber(self.wav, model=fake_model, language="es")
        out, _ = repair_caption_holes(cues, 20.0, None, transcribe, language="es", min_gap=15.0)
        self.assertEqual(texts(out), ["Hola.", "♪ Bailando toda la noche ♪", "Adiós."])

    def test_wav_duration(self):
        self.assertAlmostEqual(video_subtitles._wav_duration(self.wav), 20.0, places=2)

    def test_needs_a_backend(self):
        with self.assertRaises(ValueError):
            make_slice_transcriber(self.wav)


class TestBuildCuesHoleRepair(unittest.TestCase):
    def run_build(self, **kwargs):
        info = SimpleNamespace(duration=12.0, language="es", language_probability=0.9)
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (
            iter([SimpleNamespace(start=0.0, end=2.0, text=" Hola.", words=None),
                  SimpleNamespace(start=10.0, end=12.0, text=" Adiós.", words=None)]),
            info,
        )
        slices = FakeSlices({4.5: "Estamos de nuevo aquí."})
        with mock.patch.object(video_subtitles, "detect_speech_regions", return_value=[(4.0, 7.0)]), \
                mock.patch.object(video_subtitles, "make_slice_transcriber", return_value=slices) as maker:
            result = video_subtitles.build_cues(Path("unused.wav"), model=fake_model, show_progress=False, **kwargs)
        return result, maker

    def test_off_by_default_for_library_callers(self):
        result, maker = self.run_build()
        maker.assert_not_called()
        self.assertEqual(texts(result.cues), ["Hola.", "Adiós."])
        self.assertNotIn("hole_repair", result.stages)

    def test_repairs_with_the_detected_language(self):
        result, maker = self.run_build(repair_holes=True)
        self.assertEqual(maker.call_args.kwargs["language"], "es")
        self.assertEqual(texts(result.cues), ["Hola.", "Estamos de nuevo aquí.", "Adiós."])
        self.assertEqual(result.stages["hole_repair"]["holes"], 1)
        self.assertEqual(result.stages["hole_repair"]["cues_added"], 1)
        self.assertEqual(len(result.holes), 1)

    def test_failure_keeps_the_main_pass(self):
        with mock.patch.object(video_subtitles, "repair_caption_holes", side_effect=RuntimeError("boom")), \
                self.assertLogs(video_subtitles.logger, "WARNING") as logs:
            result, _ = self.run_build(repair_holes=True)
        self.assertEqual(texts(result.cues), ["Hola.", "Adiós."])
        self.assertIn("Hole repair failed", "\n".join(logs.output))

    def test_not_in_whisper_translate_mode(self):
        result, maker = self.run_build(repair_holes=True, task="translate")
        maker.assert_not_called()


def echo_reply(prefix="EN "):
    def fake(system_prompt, payload, **kwargs):
        return {"translations": [{"id": c["id"], "text": prefix + c["text"]} for c in payload["cues"]]}
    return fake


LLM = dict(llm_url="http://llm", llm_model="m")


class TestLyricsTranslation(unittest.TestCase):
    def test_lyrics_are_translated_without_marks_and_keep_them(self):
        cues = [cue(1, 0.0, 2.0, "Hola, ¿cómo estás?"), cue(2, 3.0, 5.0, "♪ Bailando toda la noche ♪")]
        with mock.patch.object(video_subtitles, "request_llm_json", side_effect=echo_reply()) as llm:
            out = translate_cues(cues, "es", "en", **LLM)
        sent = [c["text"] for c in llm.call_args.kwargs["payload"]["cues"]]
        self.assertEqual(sent, ["Hola, ¿cómo estás?", "Bailando toda la noche"])
        self.assertEqual(texts(out), ["EN Hola, ¿cómo estás?", "♪ EN Bailando toda la noche ♪"])

    def test_lyrics_already_in_the_target_language_are_not_sent(self):
        cues = [cue(1, 0.0, 2.0, "Hola, ¿cómo estás?"), cue(2, 3.0, 5.0, "♪ My love, he has got nothing at all ♪")]
        with mock.patch.object(video_subtitles, "request_llm_json", side_effect=echo_reply()) as llm:
            out = translate_cues(cues, "es", "en", **LLM)
        sent = [c["text"] for c in llm.call_args.kwargs["payload"]["cues"]]
        self.assertEqual(sent, ["Hola, ¿cómo estás?"])
        self.assertEqual(texts(out)[1], "♪ My love, he has got nothing at all ♪")

    def test_translate_new_cues_sends_only_new_cues_with_neighbours_as_context(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 3.0, 5.0, "¿Qué tal?"), cue(3, 6.0, 7.0, "Estamos aquí."),
                cue(4, 8.0, 9.0, "Adiós."), cue(5, 10.0, 12.0, "♪ Bailando toda la noche ♪")]
        existing = [["Hello."], ["How are you?"], None, ["Bye."], None]
        with mock.patch.object(video_subtitles, "request_llm_json", side_effect=echo_reply()) as llm:
            out = translate_new_cues(cues, existing, "es", "en", **LLM)
        payloads = [c.kwargs["payload"] for c in llm.call_args_list]
        self.assertEqual([[c["text"] for c in p["cues"]] for p in payloads],
                         [["Estamos aquí."], ["Bailando toda la noche"]])
        self.assertEqual(payloads[0]["context"],
                         [{"source": "Hola.", "translation": "Hello."},
                          {"source": "¿Qué tal?", "translation": "How are you?"}])
        self.assertEqual(out, [["Hello."], ["How are you?"], ["EN Estamos aquí."], ["Bye."],
                               ["♪ EN Bailando toda la noche ♪"]])

    def test_consecutive_new_cues_go_in_one_request(self):
        # One long gap gives several lyric cues in a row: one request, in order, with the context before them
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 3.0, 5.0, "♪ Bailando toda la noche ♪"),
                cue(3, 6.0, 8.0, "♪ Hasta que salga el sol ♪"), cue(4, 9.0, 11.0, "♪ Otra vez juntas ♪"),
                cue(5, 12.0, 13.0, "Adiós.")]
        existing = [["Hello."], None, None, None, ["Bye."]]
        with mock.patch.object(video_subtitles, "request_llm_json", side_effect=echo_reply()) as llm:
            out = translate_new_cues(cues, existing, "es", "en", **LLM)
        self.assertEqual(llm.call_count, 1)
        payload = llm.call_args.kwargs["payload"]
        self.assertEqual([(c["id"], c["text"]) for c in payload["cues"]],
                         [(1, "Bailando toda la noche"), (2, "Hasta que salga el sol"), (3, "Otra vez juntas")])
        self.assertEqual(payload["context"], [{"source": "Hola.", "translation": "Hello."}])
        self.assertEqual(out[1:4], [["♪ EN Bailando toda la noche ♪"], ["♪ EN Hasta que salga el sol ♪"],
                                    ["♪ EN Otra vez juntas ♪"]])
        self.assertEqual((out[0], out[4]), (["Hello."], ["Bye."]))

    def test_new_lyrics_already_in_the_target_language_are_copied_not_sent(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 3.0, 5.0, "♪ My love, he has got nothing at all ♪"),
                cue(3, 6.0, 8.0, "Estamos aquí.")]
        existing = [["Hello."], None, None]
        with mock.patch.object(video_subtitles, "request_llm_json", side_effect=echo_reply()) as llm:
            out = translate_new_cues(cues, existing, "es", "en", **LLM)
        sent = [c["text"] for call in llm.call_args_list for c in call.kwargs["payload"]["cues"]]
        self.assertEqual(sent, ["Estamos aquí."])
        self.assertEqual(out[1], ["♪ My love, he has got nothing at all ♪"])

    def test_translate_new_cues_with_nothing_new_sends_nothing(self):
        cues = [cue(1, 0.0, 2.0, "Hola.")]
        with mock.patch.object(video_subtitles, "request_llm_json") as llm:
            self.assertEqual(translate_new_cues(cues, [["Hello."]], "es", "en", **LLM), [["Hello."]])
        llm.assert_not_called()


def timing(srt):
    return re.findall(r".* --> .*", srt)


def blocks(path):
    """(start, end, text) of every cue: the cue number is left out, since inserted cues renumber the file."""
    return [(c.start, c.end, c.text) for c in parse_subtitle_file(path)]


class TestRepairMain(unittest.TestCase):
    """The CLI: on by default, --repair-only on an existing pair, --skip-hole-repair, the sidecar."""

    SOURCE = [cue(1, 0.0, 2.0, "Hola, bienvenidas."), cue(2, 10.0, 12.0, "¿Cómo estáis?"),
              cue(3, 20.0, 22.0, "Muy bien, gracias."), cue(4, 30.0, 32.0, "Adiós a todas.")]
    TARGET = [cue(1, 0.0, 2.0, "Hi, welcome."), cue(2, 10.0, 12.0, "How are you all?"),
              cue(3, 20.0, 22.0, "Very well, thanks."), cue(4, 30.0, 32.0, "Goodbye, everyone.")]
    REGIONS = [(4.0, 7.0), (14.0, 17.0)]
    HEARD = {4.5: "Estamos de nuevo aquí.", 14.5: "¡Bienvenidas a la nueva temporada, reinas!"}

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_repair_main_"))
        self.video = self.temp_dir / "clip.mkv"
        self.video.write_text("dummy", encoding="utf-8")
        self.src = self.temp_dir / "clip.es.srt"
        self.tgt = self.temp_dir / "clip.en.srt"

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def write_pair(self):
        self.src.write_text(render_srt(self.SOURCE), encoding="utf-8")
        self.tgt.write_text(render_srt(self.TARGET), encoding="utf-8")

    def run_main(self, extra, regions=None, heard=None, transcribe=None):
        argv = [str(self.video), "--translate-to", "en", "--llm-url", "http://llm", "--llm-model", "m",
                "--api-url", "http://whisper", *extra]
        slices = FakeSlices(self.HEARD if heard is None else heard)
        wav = self.temp_dir / "audio.wav"
        wav.write_bytes(b"")

        @contextlib.contextmanager
        def fake_extract(video_path, timeout=600.0, temp_dir=None):
            yield wav

        def fake_result(video_path, **kwargs):
            return video_subtitles.TranscriptionResult(video_path, "es", 1.0, 40.0, list(self.SOURCE))

        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "check_remote_api_health", return_value=True), \
                mock.patch.object(video_subtitles, "check_llm_api", return_value=True), \
                mock.patch.object(video_subtitles, "extract_audio_track", side_effect=fake_extract), \
                mock.patch.object(video_subtitles, "_wav_duration", return_value=40.0), \
                mock.patch.object(video_subtitles, "detect_speech_regions",
                                  return_value=self.REGIONS if regions is None else regions), \
                mock.patch.object(video_subtitles, "make_slice_transcriber", return_value=slices) as maker, \
                mock.patch.object(video_subtitles, "transcribe_video_file",
                                  side_effect=transcribe or fake_result) as fake_transcribe, \
                mock.patch.object(video_subtitles, "request_llm_json", side_effect=echo_reply()) as llm, \
                self.assertLogs(video_subtitles.logger, level="INFO") as logs:
            code = main(argv)
        return SimpleNamespace(code=code, maker=maker, slices=slices, transcribe=fake_transcribe, llm=llm,
                               logs="\n".join(logs.output))

    def test_repair_only_adds_two_translated_cues_and_keeps_every_other_byte_identical(self):
        self.write_pair()
        before = blocks(self.tgt)
        run = self.run_main(["--language", "es", "--repair-only"])
        self.assertEqual(run.code, 0)
        run.transcribe.assert_not_called()
        after = blocks(self.tgt)
        self.assertEqual(len(after), len(before) + 2)
        self.assertEqual([b for b in after if b in before], before)
        new = [b for b in after if b not in before]
        self.assertEqual(new, [(4.5, 6.0, "EN Estamos de nuevo aquí."), (14.5, 16.0, "EN ¡Bienvenidas a la\nnueva temporada, reinas!")])
        # Only the two new cues went to the chat API
        sent = [c["text"] for call in run.llm.call_args_list for c in call.kwargs["payload"]["cues"]]
        self.assertEqual(sent, ["Estamos de nuevo aquí.", "¡Bienvenidas a la nueva temporada, reinas!"])
        # Source and target keep the same timecodes
        src, tgt = self.src.read_text(encoding="utf-8"), self.tgt.read_text(encoding="utf-8")
        self.assertEqual(timing(src), timing(tgt))
        self.assertIn("Estamos de nuevo aquí.", src)
        self.assertIn("00:00:04", run.logs)

    def test_repair_only_passes_singing_spans_to_hole_repair(self):
        self.write_pair()
        with mock.patch.object(video_subtitles, "find_music_spans_or_warn", return_value=[(0.0, 40.0)]), \
                mock.patch.object(video_subtitles, "find_singing_spans_or_warn", return_value=[(4.0, 7.0)]), \
                mock.patch.object(video_subtitles, "repair_caption_holes",
                                  wraps=video_subtitles.repair_caption_holes) as repair_spy:
            self.run_main(["--language", "es", "--repair-only"])
        self.assertEqual(repair_spy.call_args.kwargs["singing_spans"], [(4.0, 7.0)])

    def test_repair_only_carries_an_extended_end_to_the_target(self):
        self.write_pair()
        run = self.run_main(["--language", "es", "--repair-only"], regions=[(0.5, 6.0)])
        self.assertEqual(run.code, 0)
        run.llm.assert_not_called()
        tgt = parse_subtitle_file(self.tgt)
        self.assertEqual((tgt[0].end, tgt[0].text), (6.0, "Hi, welcome."))
        self.assertEqual(timing(self.src.read_text(encoding="utf-8")), timing(self.tgt.read_text(encoding="utf-8")))

    def test_repair_only_with_no_holes_leaves_both_files_alone(self):
        self.write_pair()
        src_before, tgt_before = self.src.read_bytes(), self.tgt.read_bytes()
        run = self.run_main(["--language", "es", "--repair-only"], regions=[])
        self.assertEqual(run.code, 0)
        run.llm.assert_not_called()
        self.assertEqual((self.src.read_bytes(), self.tgt.read_bytes()), (src_before, tgt_before))

    def test_repair_only_writes_the_sidecar_for_empty_holes(self):
        self.write_pair()
        run = self.run_main(["--language", "es", "--repair-only"], heard={})
        self.assertEqual(run.code, 0)
        report = (self.temp_dir / "clip.es.holes.txt").read_text(encoding="utf-8")
        self.assertIn("00:00:04", report)
        self.assertIn("00:00:14", report)

    def test_repair_only_needs_both_files(self):
        self.src.write_text(render_srt(self.SOURCE), encoding="utf-8")
        run = self.run_main(["--language", "es", "--repair-only"])
        self.assertEqual(run.code, 1)
        self.assertIn("clip.en.srt", run.logs)
        run.llm.assert_not_called()

    def test_repair_only_refuses_pairs_whose_timecodes_differ(self):
        self.src.write_text(render_srt(self.SOURCE), encoding="utf-8")
        self.tgt.write_text(render_srt(self.TARGET[:3]), encoding="utf-8")
        tgt_before = self.tgt.read_bytes()
        run = self.run_main(["--language", "es", "--repair-only"])
        self.assertEqual(run.code, 1)
        self.assertEqual(self.tgt.read_bytes(), tgt_before)

    def test_repair_only_option_checks(self):
        cases = [
            ["--repair-only", "--translate-to", "en", "--llm-url", "u", "--llm-model", "m"],
            ["--repair-only", "--language", "es"],
            ["--repair-only", "--language", "es", "--translate-to", "en", "--llm-url", "u", "--llm-model", "m",
             "--overwrite"],
            ["--repair-only", "--language", "es", "--translate-to", "en", "--llm-url", "u", "--llm-model", "m",
             "--skip-hole-repair"],
            ["--min-hole", "0"],
            ["--min-gap", "-1"],
        ]
        for extra in cases:
            with self.subTest(extra=extra), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                main([str(self.video), *extra])

    def test_overwrite_keeps_the_full_run(self):
        self.write_pair()
        run = self.run_main(["--language", "es", "--overwrite"])
        self.assertEqual(run.code, 0)
        run.transcribe.assert_called_once()
        kwargs = run.transcribe.call_args.kwargs
        self.assertTrue(kwargs["repair_holes"])
        self.assertEqual((kwargs["min_hole"], kwargs["min_gap"]), (1.5, 20.0))
        sent = [c["text"] for call in run.llm.call_args_list for c in call.kwargs["payload"]["cues"]]
        self.assertEqual(sent, [c.text for c in self.SOURCE])

    def test_existing_pair_without_repair_only_is_refused(self):
        # review follow-up: the target file exists, so a normal run refuses it; --repair-only above still works
        self.write_pair()
        tgt_before = self.tgt.read_bytes()
        src_before = self.src.read_bytes()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            run = self.run_main(["--language", "es"])
        self.assertEqual(run.code, 3)
        run.maker.assert_not_called()
        run.transcribe.assert_not_called()
        run.llm.assert_not_called()
        self.assertEqual(self.tgt.read_bytes(), tgt_before)
        self.assertEqual(self.src.read_bytes(), src_before)
        self.assertIn(
            f'subtitles for "es" already exist: {self.tgt} — use --overwrite to recreate subtitles in es',
            out.getvalue(),
        )

    def test_reused_source_is_repaired_before_translation(self):
        self.src.write_text(render_srt(self.SOURCE), encoding="utf-8")
        run = self.run_main(["--language", "es"])
        self.assertEqual(run.code, 0)
        run.transcribe.assert_not_called()
        src = self.src.read_text(encoding="utf-8")
        tgt = self.tgt.read_text(encoding="utf-8")
        self.assertIn("Estamos de nuevo aquí.", src)
        self.assertIn("EN Estamos de nuevo aquí.", tgt)
        self.assertEqual(timing(src), timing(tgt))

    def test_skip_hole_repair_changes_nothing(self):
        self.src.write_text(render_srt(self.SOURCE), encoding="utf-8")
        run = self.run_main(["--language", "es", "--skip-hole-repair"])
        self.assertEqual(run.code, 0)
        run.maker.assert_not_called()
        self.assertEqual(blocks(self.src), [(c.start, c.end, c.text) for c in self.SOURCE])
        self.assertEqual([t for _, _, t in blocks(self.tgt)], ["EN " + c.text for c in self.SOURCE])
        self.assertFalse((self.temp_dir / "clip.es.holes.txt").exists())

    def test_skip_hole_repair_is_passed_to_transcription(self):
        run = self.run_main(["--skip-hole-repair"])
        self.assertEqual(run.code, 0)
        self.assertFalse(run.transcribe.call_args.kwargs["repair_holes"])

    def test_min_hole_and_min_gap_are_passed_on(self):
        self.src.write_text(render_srt(self.SOURCE), encoding="utf-8")
        with mock.patch.object(video_subtitles, "repair_caption_holes",
                               side_effect=lambda cues, *a, **k: (list(cues), [])) as rep:
            run = self.run_main(["--language", "es", "--min-hole", "3", "--min-gap", "25"])
        self.assertEqual(run.code, 0)
        self.assertEqual((rep.call_args.kwargs["min_hole"], rep.call_args.kwargs["min_gap"]), (3.0, 25.0))

    def test_repair_failure_on_a_reused_source_still_translates(self):
        self.src.write_text(render_srt(self.SOURCE), encoding="utf-8")
        with mock.patch.object(video_subtitles, "repair_caption_holes", side_effect=RuntimeError("boom")):
            run = self.run_main(["--language", "es"])
        self.assertEqual(run.code, 0)
        self.assertIn("Hole repair failed", run.logs)
        self.assertTrue(self.tgt.exists())

    def test_fresh_run_writes_the_sidecar(self):
        hole = CaptionHole(4.0, 7.0, "no_cue")
        hole.status = "empty"

        def fake_result(video_path, **kwargs):
            return video_subtitles.TranscriptionResult(video_path, "es", 1.0, 40.0, list(self.SOURCE), holes=[hole])

        run = self.run_main([], transcribe=fake_result)
        self.assertEqual(run.code, 0)
        self.assertIn("00:00:04", (self.temp_dir / "clip.es.holes.txt").read_text(encoding="utf-8"))

    def test_plain_transcription_writes_the_sidecar(self):
        hole = CaptionHole(4.0, 7.0, "no_cue")
        hole.status = "failed"

        def fake_result(video_path, **kwargs):
            return video_subtitles.TranscriptionResult(video_path, "es", 1.0, 40.0, list(self.SOURCE), holes=[hole])

        argv = [str(self.video), "--api-url", "http://whisper", "--sub-lang-tag", "es"]
        with mock.patch.object(video_subtitles, "ensure_ffmpeg"), \
                mock.patch.object(video_subtitles, "check_remote_api_health", return_value=True), \
                mock.patch.object(video_subtitles, "transcribe_video_file", side_effect=fake_result):
            self.assertEqual(main(argv), 0)
        self.assertTrue((self.temp_dir / "clip.es.holes.txt").exists())

    def test_flags_are_in_help(self):
        text = video_subtitles.build_parser().format_help()
        for flag in ("--skip-hole-repair", "--min-hole", "--min-gap", "--repair-only"):
            self.assertIn(flag, text)


if __name__ == "__main__":
    unittest.main()
