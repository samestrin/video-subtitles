"""
test_music_spans.py - Captions for the gaps inside songs (review follow-up).

Every fixture is generated here: cue lists, fake transcribers, a fake tagger that calls any
loud frame music, and WAV files made from tones, a generated melody and silence. No show audio
or text, and no test downloads the tagger's weights (see conftest.py). The one test on the
real ONNX model reads the weights from the local cache and is skipped when they are missing.
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace
import shutil
import tempfile
import unittest
from unittest import mock
import wave

import numpy as np

import video_subtitles
from video_subtitles import (
    CaptionHole,
    INSTRUMENTAL_TEXT,
    MUSIC_FRAME_HOP,
    MUSIC_FRAME_SECONDS,
    YamnetTagger,
    detect_music_spans,
    find_music_spans,
    hole_report_lines,
    repair_caption_holes,
)
from test_hole_repair import FakeSlices, TestRepairMain, cue, texts

SR = 16000


def write_wav(path, audio):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def tone(seconds, freq=440.0, level=0.3):
    t = np.arange(int(SR * seconds)) / SR
    return level * np.sin(2 * np.pi * freq * t)


def melody(seconds, bpm=120, seed=0):
    """A generated tune: plucked notes with harmonics, a bass line and a noise drum on the beat."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * seconds)) / SR
    out = np.zeros_like(t)
    notes = [261.63, 293.66, 329.63, 349.23, 392.0, 440.0, 493.88, 523.25]
    step = 60 / bpm / 2
    for i in range(int(seconds / step)):
        a, b = int(i * step * SR), int((i + 1) * step * SR)
        tt = t[a:b] - t[a]
        f = notes[(i * 3) % 8]
        out[a:b] += sum(0.2 / k * np.sin(2 * np.pi * f * k * tt) for k in range(1, 6)) * np.exp(-3 * tt)
        out[a:b] += 0.15 * np.sin(2 * np.pi * notes[(i // 4) % 4] / 2 * tt)
        if i % 2 == 0:
            n = min(b - a, int(0.05 * SR))
            out[a:a + n] += rng.normal(0, 0.3, n) * np.exp(-np.arange(n) / 400)
    return out


def silence(seconds):
    return np.zeros(int(SR * seconds))


class LoudIsMusic:
    """A fake tagger: a frame is music (0.9) when it is loud, otherwise 0. Records each call's length."""

    def __init__(self):
        self.calls = []

    def __call__(self, audio):
        self.calls.append(len(audio))
        win, hop = int(MUSIC_FRAME_SECONDS * SR), int(MUSIC_FRAME_HOP * SR)
        count = max(1, 1 + (len(audio) - win) // hop)
        return np.array([0.9 if np.sqrt(np.mean(audio[i * hop:i * hop + win] ** 2)) > 0.01 else 0.0
                         for i in range(count)])


class TestFindMusicSpans(unittest.TestCase):
    def test_seconds_over_the_threshold_make_a_span(self):
        scores = [0.0] * 3 + [0.9] * 10 + [0.0] * 5
        self.assertEqual(find_music_spans(scores), [(3.0, 13.0)])

    def test_short_dips_are_bridged(self):
        scores = [0.9] * 6 + [0.1] * 2 + [0.9] * 6
        self.assertEqual(find_music_spans(scores), [(0.0, 14.0)])

    def test_long_breaks_split_spans(self):
        scores = [0.9] * 6 + [0.1] * 4 + [0.9] * 6
        self.assertEqual(find_music_spans(scores), [(0.0, 6.0), (10.0, 16.0)])

    def test_short_bursts_are_not_songs(self):
        scores = [0.0] * 3 + [0.9] * 3 + [0.0] * 3
        self.assertEqual(find_music_spans(scores), [])
        self.assertEqual(find_music_spans(scores, min_span=2.0), [(3.0, 6.0)])

    def test_threshold(self):
        scores = [0.3] * 10
        self.assertEqual(find_music_spans(scores), [])
        self.assertEqual(find_music_spans(scores, threshold=0.25), [(0.0, 10.0)])

    def test_nothing_in(self):
        self.assertEqual(find_music_spans([]), [])


class TestDetectMusicSpans(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_music_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_tone_is_found_and_silence_is_not(self):
        wav = self.temp_dir / "a.wav"
        write_wav(wav, np.concatenate([silence(5), tone(20), silence(10)]))
        spans = detect_music_spans(wav, tagger=LoudIsMusic())
        self.assertEqual(len(spans), 1)
        start, end = spans[0]
        self.assertAlmostEqual(start, 5.0, delta=1.0)
        self.assertAlmostEqual(end, 25.0, delta=1.0)

    def test_silence_has_no_spans(self):
        wav = self.temp_dir / "a.wav"
        write_wav(wav, silence(30))
        self.assertEqual(detect_music_spans(wav, tagger=LoudIsMusic()), [])

    def test_long_files_go_to_the_tagger_in_chunks_with_no_seam(self):
        # A tone across a chunk boundary stays one span
        wav = self.temp_dir / "a.wav"
        write_wav(wav, np.concatenate([silence(50), tone(30), silence(20)]))
        tagger = LoudIsMusic()
        with mock.patch.object(video_subtitles, "MUSIC_CHUNK_SECONDS", 60.0):
            spans = detect_music_spans(wav, tagger=tagger)
        self.assertGreater(len(tagger.calls), 1)
        self.assertTrue(all(n <= 61 * SR for n in tagger.calls))
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 50.0, delta=1.0)
        self.assertAlmostEqual(spans[0][1], 80.0, delta=1.0)

    def test_a_tail_shorter_than_one_frame_is_padded(self):
        wav = self.temp_dir / "a.wav"
        write_wav(wav, tone(60.3))
        tagger = LoudIsMusic()
        with mock.patch.object(video_subtitles, "MUSIC_CHUNK_SECONDS", 60.0):
            spans = detect_music_spans(wav, tagger=tagger)
        self.assertTrue(all(n >= MUSIC_FRAME_SECONDS * SR for n in tagger.calls))
        self.assertAlmostEqual(spans[0][1], 60.3, delta=0.5)

    def test_wrong_wav_format_is_refused(self):
        wav = self.temp_dir / "a.wav"
        with wave.open(str(wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(b"\0\0\0\0" * SR)
        with self.assertRaises(ValueError):
            detect_music_spans(wav, tagger=LoudIsMusic())

    def test_uses_the_loaded_tagger_by_default(self):
        wav = self.temp_dir / "a.wav"
        write_wav(wav, tone(10))
        with mock.patch.object(video_subtitles, "load_music_tagger", return_value=LoudIsMusic()) as load:
            self.assertEqual(len(detect_music_spans(wav)), 1)
        load.assert_called_once()


class TestMusicHoles(unittest.TestCase):
    """repair_caption_holes with music spans: gaps inside a song, instrumental cues, silence."""

    # A song from 10 s to 40 s with lyric cues and short uncovered gaps between them (3.5 s, 5 s)
    LYRICS = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 13.0, "♪ Primera línea ♪"),
              cue(3, 16.5, 19.0, "♪ Segunda línea ♪"), cue(4, 24.0, 40.0, "♪ Tercera línea ♪"),
              cue(5, 41.0, 43.0, "Adiós.")]

    def lyrics(self):
        return [cue(c.index, c.start, c.end, c.text) for c in self.LYRICS]

    def test_short_gaps_inside_a_song_are_transcribed_and_marked(self):
        slices = FakeSlices({13.5: "Bailando toda la noche", 19.5: "Hasta que salga el sol"})
        out, holes = repair_caption_holes(self.lyrics(), 45.0, [], slices, language="es",
                                          music_spans=[(10.0, 40.0)])
        self.assertEqual(texts(out), ["Hola.", "♪ Primera línea ♪", "♪ Bailando toda la noche ♪",
                                      "♪ Segunda línea ♪", "♪ Hasta que salga el sol ♪", "♪ Tercera línea ♪",
                                      "Adiós."])
        self.assertEqual([(h.kind, h.status, h.start, h.end) for h in holes],
                         [("music_gap", "repaired", 13.0, 16.5), ("music_gap", "repaired", 19.0, 24.0)])
        # Each gap is cut with the usual padding and transcribed on its own
        self.assertEqual(slices.calls, [(12.5, 17.0), (18.5, 24.5)])
        self.assertTrue(all(not h.speech and h.lyrics for h in holes))

    def test_gaps_under_min_music_gap_are_left_alone(self):
        slices = FakeSlices()
        _, holes = repair_caption_holes(self.lyrics(), 45.0, [], slices, language="es",
                                        music_spans=[(10.0, 40.0)], min_music_gap=4.0)
        self.assertEqual([(h.start, h.end) for h in holes], [(19.0, 24.0)])

    def test_gaps_outside_music_are_not_music_holes(self):
        slices = FakeSlices()
        _, holes = repair_caption_holes(self.lyrics(), 45.0, [], slices, language="es", music_spans=[])
        self.assertEqual(holes, [])
        self.assertEqual(slices.calls, [])

    def test_no_music_spans_keeps_the_old_behaviour(self):
        slices = FakeSlices()
        _, holes = repair_caption_holes(self.lyrics(), 45.0, [], slices, language="es")
        self.assertEqual(holes, [])

    def test_lyrics_in_another_language_are_kept(self):
        slices = FakeSlices({13.5: "My love, he has got nothing at all"})
        out, _ = repair_caption_holes(self.lyrics(), 45.0, [], slices, language="es",
                                      music_spans=[(10.0, 40.0)])
        self.assertIn("♪ My love, he has got nothing at all ♪", texts(out))

    def test_speech_hole_inside_music_stays_a_speech_hole(self):
        # The voice detector heard 19.5-21.5: that part is dialogue; the rest of the gap is music
        slices = FakeSlices({19.6: "¿Qué estás haciendo?"})
        out, holes = repair_caption_holes(self.lyrics(), 45.0, [(19.5, 21.5)], slices, language="es",
                                          music_spans=[(10.0, 40.0)])
        kinds = [(h.kind, h.start, h.end) for h in holes]
        self.assertIn(("no_cue", 19.5, 21.5), kinds)
        self.assertIn(("music_gap", 13.0, 16.5), kinds)
        # 19.0-19.5 is under 3 s; 21.5-24.0 is 2.5 s: neither is a music hole
        self.assertEqual([k for k in kinds if k[0] == "music_gap"], [("music_gap", 13.0, 16.5)])
        self.assertIn("¿Qué estás haciendo?", texts(out))

    def test_adjacent_holes_do_not_add_the_same_words_twice(self):
        # The speech hole 19.5-21.5 and the music gap 21.5-26.0 touch: both padded slices hear the line
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 10.0, 19.0, "♪ Primera línea ♪"), cue(3, 26.0, 40.0, "♪ Otra ♪")]

        def slices(start, end):
            return [{"start": 20.0, "end": 22.0, "text": "¿Qué estás haciendo?"}]

        out, holes = repair_caption_holes(cues, 45.0, [(19.5, 21.5)], slices, language="es",
                                          music_spans=[(10.0, 40.0)])
        self.assertEqual([h.kind for h in holes], ["no_cue", "music_gap"])
        self.assertEqual(texts(out).count("¿Qué estás haciendo?") + texts(out).count("♪ ¿Qué estás haciendo? ♪"), 1)
        self.assertTrue(all(a.end <= b.start for a, b in zip(out, out[1:])))

    def test_long_gap_inside_music_is_not_transcribed_twice(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 40.0, 42.0, "Adiós.")]
        slices = FakeSlices({10.0: "Bailando toda la noche"})
        out, holes = repair_caption_holes(cues, 42.0, None, slices, language="es", music_spans=[(5.0, 35.0)])
        self.assertEqual([h.kind for h in holes], ["long_gap"])
        self.assertEqual(texts(out).count("♪ Bailando toda la noche ♪"), 1)

    def test_long_music_gap_is_cut_in_windows(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 50.0, 52.0, "Adiós.")]
        slices = FakeSlices()
        repair_caption_holes(cues, 52.0, None, slices, language="es", min_gap=100.0, music_spans=[(2.0, 50.0)])
        self.assertEqual(len(slices.calls), 2)
        self.assertTrue(all(b - a <= video_subtitles.LONG_GAP_WINDOW + 1.0 for a, b in slices.calls))

    def test_instrumental_span_with_an_empty_transcriber_gets_one_cue(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 100.0, 102.0, "Adiós.")]
        slices = FakeSlices()
        out, holes = repair_caption_holes(cues, 102.0, None, slices, language="es", music_spans=[(10.0, 90.0)])
        self.assertEqual(texts(out), ["Hola.", INSTRUMENTAL_TEXT, "Adiós."])
        self.assertEqual(INSTRUMENTAL_TEXT, "♪ instrumental music ♪")
        # One cue for the whole 80 s span, at its start, capped
        self.assertEqual(out[1].start, 10.0)
        self.assertEqual(out[1].end, 10.0 + video_subtitles.INSTRUMENTAL_CUE_SECONDS)
        self.assertEqual([c.index for c in out], [1, 2, 3])
        instrumental = [h for h in holes if h.kind == "instrumental"]
        self.assertEqual(len(instrumental), 1)
        self.assertEqual((instrumental[0].status, instrumental[0].cues), ("instrumental", [out[1]]))

    def test_short_instrumental_cue_fits_the_span(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 9.0, 10.0, "Adiós.")]
        out, _ = repair_caption_holes(cues, 10.0, None, FakeSlices(), language="es", music_spans=[(3.0, 6.0)])
        self.assertEqual((out[1].text, out[1].start, out[1].end), (INSTRUMENTAL_TEXT, 3.0, 6.0))

    def test_span_with_words_gets_no_instrumental_cue(self):
        out, holes = repair_caption_holes(self.lyrics(), 45.0, [], FakeSlices(), language="es",
                                          music_spans=[(10.0, 40.0)])
        self.assertNotIn(INSTRUMENTAL_TEXT, texts(out))
        self.assertEqual([h.status for h in holes], ["empty", "empty"])

    def test_span_whose_retry_found_words_gets_no_instrumental_cue(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 100.0, 102.0, "Adiós.")]
        slices = FakeSlices({30.0: "Bailando toda la noche"})
        out, _ = repair_caption_holes(cues, 102.0, None, slices, language="es", music_spans=[(10.0, 90.0)])
        self.assertNotIn(INSTRUMENTAL_TEXT, texts(out))
        self.assertIn("♪ Bailando toda la noche ♪", texts(out))

    def test_failed_retry_gets_no_instrumental_cue(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 100.0, 102.0, "Adiós.")]
        with self.assertLogs(video_subtitles.logger, "WARNING"):
            out, _ = repair_caption_holes(cues, 102.0, None, FakeSlices(fail=True), language="es",
                                          music_spans=[(10.0, 90.0)])
        self.assertEqual(texts(out), ["Hola.", "Adiós."])

    def test_each_instrumental_span_gets_its_own_cue(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 50.0, 52.0, "¿Qué tal?"), cue(3, 100.0, 102.0, "Adiós.")]
        out, _ = repair_caption_holes(cues, 102.0, None, FakeSlices(), language="es",
                                      music_spans=[(10.0, 40.0), (60.0, 90.0)])
        self.assertEqual(texts(out).count(INSTRUMENTAL_TEXT), 2)

    def test_silence_gets_no_cue(self):
        cues = [cue(1, 0.0, 2.0, "Hola."), cue(2, 100.0, 102.0, "Adiós.")]
        out, holes = repair_caption_holes(cues, 102.0, None, FakeSlices(), language="es", music_spans=[])
        self.assertEqual(texts(out), ["Hola.", "Adiós."])
        self.assertEqual([(h.kind, h.status) for h in holes], [("long_gap", "empty")])

    def test_music_holes_are_not_in_the_speech_report(self):
        out, holes = repair_caption_holes(self.lyrics(), 45.0, [], FakeSlices(), language="es",
                                          music_spans=[(10.0, 40.0)])
        self.assertEqual(hole_report_lines(holes), [])

    def test_log_names_music_holes_and_instrumental_cues(self):
        gap = CaptionHole(13.0, 16.5, "music_gap", speech=False)
        gap.status = "repaired"
        gap.cues = [cue(1, 13.5, 15.0, "♪ Hola ♪")]
        empty = CaptionHole(19.0, 24.0, "music_gap", speech=False)
        empty.status = "empty"
        inst = CaptionHole(60.0, 90.0, "instrumental", speech=False)
        inst.status = "instrumental"
        inst.cues = [cue(2, 60.0, 64.0, INSTRUMENTAL_TEXT)]
        with self.assertLogs(video_subtitles.logger, "INFO") as logs:
            video_subtitles.log_holes([gap, empty, inst], "clip.mkv")
        text = "\n".join(logs.output)
        self.assertIn("00:00:13,000 - 00:00:16,500", text)
        self.assertIn("gap in a song", text)
        self.assertIn("instrumental cue added", text)
        self.assertNotIn("00:00:19", text)
        self.assertIn("2 repaired", text)


class TestTaggerFixture(unittest.TestCase):
    """The generated tone fixture end to end: fake tagger, real WAV, fake lyric cues, fake transcriber."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_music_fixture_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_tone_fixture_gaps_are_filled_and_silence_gets_nothing(self):
        wav = self.temp_dir / "a.wav"
        # 0-10 s silence, 10-40 s music, 40-60 s silence
        write_wav(wav, np.concatenate([silence(10), melody(30), silence(20)]))
        spans = detect_music_spans(wav, tagger=LoudIsMusic())
        cues = [cue(1, 11.0, 14.0, "♪ Primera línea ♪"), cue(2, 18.0, 21.0, "♪ Segunda línea ♪"),
                cue(3, 25.0, 39.0, "♪ Tercera línea ♪")]
        slices = FakeSlices({14.5: "Bailando toda la noche", 21.5: "Hasta que salga el sol"})
        out, _ = repair_caption_holes(cues, 60.0, [], slices, language="es", music_spans=spans, min_gap=100.0)
        self.assertEqual(texts(out), ["♪ Primera línea ♪", "♪ Bailando toda la noche ♪", "♪ Segunda línea ♪",
                                      "♪ Hasta que salga el sol ♪", "♪ Tercera línea ♪"])
        # Nothing was asked of the silent stretches
        self.assertTrue(all(10.0 - 1.5 <= a and b <= 40.0 + 1.5 for a, b in slices.calls))


class TestBuildCuesMusic(unittest.TestCase):
    def run_build(self, spans, **kwargs):
        info = SimpleNamespace(duration=40.0, language="es", language_probability=0.9)
        fake_model = mock.Mock()
        fake_model.transcribe.return_value = (
            iter([SimpleNamespace(start=0.0, end=2.0, text=" Hola.", words=None),
                  SimpleNamespace(start=10.0, end=12.0, text=" Bailando.", words=None),
                  SimpleNamespace(start=16.0, end=18.0, text=" Cantando.", words=None),
                  SimpleNamespace(start=38.0, end=40.0, text=" Adiós.", words=None)]),
            info,
        )
        slices = FakeSlices({12.5: "Toda la noche"})
        detect = mock.patch.object(video_subtitles, "detect_music_spans",
                                   **({"side_effect": spans} if isinstance(spans, Exception) else {"return_value": spans}))
        with mock.patch.object(video_subtitles, "detect_speech_regions", return_value=[]), \
                mock.patch.object(video_subtitles, "make_slice_transcriber", return_value=slices), \
                detect as detected:
            result = video_subtitles.build_cues(Path("unused.wav"), model=fake_model, show_progress=False,
                                                repair_holes=True, **kwargs)
        return result, detected

    def test_gap_inside_music_is_repaired(self):
        result, detected = self.run_build([(10.0, 18.0)])
        detected.assert_called_once_with(Path("unused.wav"))
        self.assertIn("♪ Toda la noche ♪", texts(result.cues))
        self.assertEqual(result.stages["hole_repair"]["music_spans"], 1)

    def test_min_music_gap_is_used(self):
        result, _ = self.run_build([(10.0, 18.0)], min_music_gap=5.0)
        self.assertNotIn("♪ Toda la noche ♪", texts(result.cues))

    def test_tagger_failure_keeps_the_rest_of_hole_repair(self):
        with self.assertLogs(video_subtitles.logger, "WARNING") as logs:
            result, _ = self.run_build(RuntimeError("no network"))
        self.assertIn("Music detection failed", "\n".join(logs.output))
        self.assertIsNone(result.stages["hole_repair"]["music_spans"])
        self.assertIn("hole_repair", result.stages)

    def test_off_without_hole_repair(self):
        with mock.patch.object(video_subtitles, "detect_music_spans") as detected:
            video_subtitles.build_cues(Path("unused.wav"), model=mock.Mock(transcribe=mock.Mock(return_value=(
                iter([]), SimpleNamespace(duration=10.0, language="es", language_probability=0.9)))),
                show_progress=False, vad_filter=False)
        detected.assert_not_called()

    def test_real_loader_is_refused_in_tests(self):
        # conftest.py: the default tagger is never downloaded in the suite
        with self.assertLogs(video_subtitles.logger, "WARNING"):
            self.assertIsNone(video_subtitles.find_music_spans_or_warn(Path("unused.wav")))


class TestMusicMain(unittest.TestCase):
    """The CLI with music spans: --min-music-gap, --skip-hole-repair, --repair-only with an instrumental cue."""

    SOURCE = TestRepairMain.SOURCE
    TARGET = TestRepairMain.TARGET
    REGIONS = TestRepairMain.REGIONS
    HEARD = TestRepairMain.HEARD
    setUp = TestRepairMain.setUp
    tearDown = TestRepairMain.tearDown
    write_pair = TestRepairMain.write_pair
    run_main = TestRepairMain.run_main

    def test_repair_only_adds_an_instrumental_cue_and_translates_it(self):
        self.write_pair()
        with mock.patch.object(video_subtitles, "detect_music_spans", return_value=[(22.5, 29.5)]):
            run = self.run_main(["--language", "es", "--repair-only"], regions=[], heard={})
        self.assertEqual(run.code, 0)
        src = self.src.read_text(encoding="utf-8")
        tgt = self.tgt.read_text(encoding="utf-8")
        self.assertIn(INSTRUMENTAL_TEXT, src)
        self.assertIn("♪ EN instrumental music ♪", tgt)
        self.assertIn("instrumental cue added", run.logs)

    def test_min_music_gap_is_passed_on(self):
        self.src.write_text(video_subtitles.render_srt(self.SOURCE), encoding="utf-8")
        with mock.patch.object(video_subtitles, "detect_music_spans", return_value=[]), \
                mock.patch.object(video_subtitles, "repair_caption_holes",
                                  side_effect=lambda cues, *a, **k: (list(cues), [])) as rep:
            run = self.run_main(["--language", "es", "--min-music-gap", "5"])
        self.assertEqual(run.code, 0)
        self.assertEqual(rep.call_args.kwargs["min_music_gap"], 5.0)
        self.assertEqual(rep.call_args.kwargs["music_spans"], [])

    def test_fresh_run_gets_min_music_gap(self):
        run = self.run_main(["--min-music-gap", "4.5"])
        self.assertEqual(run.code, 0)
        self.assertEqual(run.transcribe.call_args.kwargs["min_music_gap"], 4.5)
        run = self.run_main(["--overwrite"])
        self.assertEqual(run.transcribe.call_args.kwargs["min_music_gap"], video_subtitles.MUSIC_GAP_SECONDS)

    def test_skip_hole_repair_skips_music_detection(self):
        self.src.write_text(video_subtitles.render_srt(self.SOURCE), encoding="utf-8")
        with mock.patch.object(video_subtitles, "detect_music_spans") as detected:
            run = self.run_main(["--language", "es", "--skip-hole-repair"])
        self.assertEqual(run.code, 0)
        detected.assert_not_called()

    def test_min_music_gap_must_be_positive(self):
        for value in ("0", "-2"):
            with self.subTest(value=value), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                video_subtitles.main([str(self.video), "--min-music-gap", value])

    def test_flag_is_in_help(self):
        self.assertIn("--min-music-gap", video_subtitles.build_parser().format_help())


def cached_model_path():
    """The pinned YAMNet file from the local Hugging Face cache, or None. Never downloads."""
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(video_subtitles.MUSIC_TAGGER_REPO, video_subtitles.MUSIC_TAGGER_FILE,
                                    revision=video_subtitles.MUSIC_TAGGER_REVISION, local_files_only=True))
    except Exception:
        return None


class TestLoadMusicTagger(unittest.TestCase):
    """load_music_tagger with the download faked: the pinned file, checked by hash."""

    # conftest.py replaces load_music_tagger in every other test
    real_tagger_loader = True

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_tagger_load_"))
        video_subtitles._MUSIC_TAGGERS.clear()
        self.load = video_subtitles.load_music_tagger

    def tearDown(self):
        video_subtitles._MUSIC_TAGGERS.clear()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def fake_file(self, content):
        path = self.temp_dir / "yamnet.onnx"
        path.write_bytes(content)
        return path

    def test_downloads_the_pinned_revision_and_checks_the_hash(self):
        path = self.fake_file(b"weights")
        digest = hashlib.sha256(b"weights").hexdigest()
        with mock.patch("huggingface_hub.hf_hub_download", return_value=str(path)) as dl, \
                mock.patch.object(video_subtitles, "MUSIC_TAGGER_SHA256", digest), \
                mock.patch.object(video_subtitles, "YamnetTagger", side_effect=lambda p: ("tagger", p)) as make:
            first = self.load()
            second = self.load()
        self.assertEqual(first, ("tagger", path))
        self.assertIs(first, second)  # loaded once per run
        dl.assert_called_once_with(video_subtitles.MUSIC_TAGGER_REPO, video_subtitles.MUSIC_TAGGER_FILE,
                                   revision=video_subtitles.MUSIC_TAGGER_REVISION, local_files_only=False)
        make.assert_called_once()

    def test_wrong_hash_is_refused(self):
        path = self.fake_file(b"something else")
        with mock.patch("huggingface_hub.hf_hub_download", return_value=str(path)), \
                self.assertRaises(RuntimeError) as err:
            self.load()
        self.assertIn("checksum", str(err.exception))

    def test_pinned_revision_is_a_full_commit(self):
        self.assertRegex(video_subtitles.MUSIC_TAGGER_REVISION, r"^[0-9a-f]{40}$")
        self.assertRegex(video_subtitles.MUSIC_TAGGER_SHA256, r"^[0-9a-f]{64}$")


class TestYamnetTagger(unittest.TestCase):
    """YamnetTagger with a fake ONNX session: it reads the music and singing columns."""

    def test_score_is_the_larger_of_music_and_singing(self):
        scores = np.zeros((3, 521), dtype=np.float32)
        scores[0, video_subtitles.YAMNET_MUSIC] = 0.8
        scores[1, video_subtitles.YAMNET_SINGING] = 0.6
        session = mock.Mock()
        session.get_inputs.return_value = [mock.Mock()]
        session.get_inputs.return_value[0].name = "waveform"
        session.run.return_value = [scores, None, None]
        with mock.patch("onnxruntime.InferenceSession", return_value=session) as make:
            tagger = YamnetTagger(Path("model.onnx"))
            out = tagger(np.zeros(SR, dtype=np.float64))
        self.assertEqual(make.call_args.kwargs["providers"], ["CPUExecutionProvider"])
        np.testing.assert_allclose(out, [0.8, 0.6, 0.0])
        feed = session.run.call_args.args[1]["waveform"]
        self.assertEqual(feed.dtype, np.float32)


@unittest.skipUnless(cached_model_path(), "YAMNet weights are not in the local cache (CI downloads none)")
class TestRealTagger(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_real_tagger_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_generated_melody_is_music_and_silence_and_a_plain_tone_are_not(self):
        wav = self.temp_dir / "a.wav"
        write_wav(wav, np.concatenate([silence(10), melody(20), silence(10), tone(10)]))
        spans = detect_music_spans(wav, tagger=YamnetTagger(cached_model_path()))
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 10.0, delta=1.5)
        self.assertAlmostEqual(spans[0][1], 30.0, delta=1.5)


if __name__ == "__main__":
    unittest.main()
