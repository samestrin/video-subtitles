"""
test_hallucinations.py - Whisper hallucinations dropped from hole repair and --fill-gaps,
and lyrics marks decided by evidence (review follow-up).

Fixtures are generated here: cue lists, fake transcribers, fixed speech and singing spans.
"""

from pathlib import Path
import unittest
from unittest import mock

import video_subtitles
from video_subtitles import SubtitleCue, fill_transcript_gaps, find_hallucination, repair_caption_holes


def seg(start, end, text):
    return {"start": start, "end": end, "text": text}


def cue(index, start, end, text):
    return SubtitleCue(index, start, end, [text])


def transcriber(replies):
    return lambda start, end: [seg(t, t + 1.5, text) for t, text in sorted(replies.items()) if start <= t < end]


def texts(cues):
    return [c.text for c in cues]


# Three lines found in an episode of an Italian TV drama, and the credit line from the batch
ITALIAN_TV_LINES = [
    "♪ Grazie a tutti per aver guardato il video. ♪",
    "♪ Grazie per la visione! ♪",
    "♪ Autore dei sottotitoli e revisione a cura di QTSS ♪",
    "Grazie a tutti per aver guardato il video",
]
KNOWN_BAD = [
    ("en", "Thanks for watching!"),
    ("en", "Thank you for watching."),
    ("en", "Please subscribe to the channel"),
    ("en", "Subtitles by the Amara.org community"),
    ("en", "♪ Subtitles by John Smith ♪"),
    ("es", "Gracias por ver el video."),
    ("es", "Suscríbete al canal"),
    ("es", "Subtítulos realizados por la comunidad de Amara.org"),
    ("fr", "Merci d'avoir regardé cette vidéo."),
    ("fr", "Sous-titres réalisés par la communauté d'Amara.org"),
    ("fr", "Abonnez-vous à la chaîne"),
    ("de", "Vielen Dank fürs Zuschauen!"),
    ("de", "Untertitel der Amara.org-Community"),
    ("it", "Sottotitoli a cura di QTSS"),
]
# Short or ordinary dialogue that must stay
KNOWN_GOOD = [
    ("it", "Grazie."), ("it", "Grazie mille!"), ("it", "Grazie per essere venuto."),
    ("it", "Guardi il video, ispettore."), ("it", "Alla prossima."),
    ("en", "Thanks."), ("en", "Thanks for coming."), ("en", "I was watching the video."),
    ("en", "Bye."), ("en", "What are you doing?"),
    ("es", "Gracias."), ("es", "Hasta la próxima."), ("fr", "Merci."), ("fr", "À la prochaine."),
    ("de", "Danke."), ("de", "Bis zum nächsten Mal."),
]


class TestFindHallucination(unittest.TestCase):
    def test_italian_tv_lines_are_hallucinations_in_italian(self):
        for text in ITALIAN_TV_LINES:
            with self.subTest(text=text):
                self.assertIsNotNone(find_hallucination(text, "it"))

    def test_known_bad_phrases_are_caught(self):
        for language, text in KNOWN_BAD:
            with self.subTest(text=text):
                self.assertIsNotNone(find_hallucination(text, language))

    def test_ordinary_dialogue_is_kept(self):
        for language, text in KNOWN_GOOD:
            with self.subTest(text=text):
                self.assertIsNone(find_hallucination(text, language))

    def test_unknown_language_checks_every_list(self):
        self.assertIsNotNone(find_hallucination("Grazie per la visione!", None))
        self.assertIsNotNone(find_hallucination("Grazie per la visione!", "it-IT"))

    def test_phrase_inside_a_longer_line_is_kept(self):
        self.assertIsNone(find_hallucination("Grazie per la visione, ma ora devo andare.", "it"))


class TestHoleRepairDropsHallucinations(unittest.TestCase):
    def test_italian_tv_lines_added_over_music_are_dropped_and_logged(self):
        cues = [cue(1, 0.0, 2.0, "Ciao."), cue(2, 50.0, 52.0, "Addio.")]
        slices = transcriber({10.0: "Grazie a tutti per aver guardato il video.", 30.0: "Grazie per la visione!"})
        with self.assertLogs(video_subtitles.logger, "INFO") as logs:
            out, holes = repair_caption_holes(cues, 52.0, None, slices, language="it")
        self.assertEqual(texts(out), ["Ciao.", "Addio."])
        self.assertEqual(holes[0].status, "empty")
        self.assertEqual(sum("Dropped a Whisper hallucination" in line for line in logs.output), 2)

    def test_real_lyrics_next_to_a_hallucination_are_kept(self):
        cues = [cue(1, 0.0, 2.0, "Ciao."), cue(2, 50.0, 52.0, "Addio.")]
        slices = transcriber({10.0: "Balliamo tutta la notte", 30.0: "Grazie per la visione!"})
        out, _ = repair_caption_holes(cues, 52.0, None, slices, language="it")
        self.assertEqual(texts(out), ["Ciao.", "♪ Balliamo tutta la notte ♪", "Addio."])

    def test_short_real_dialogue_is_kept(self):
        cues = [cue(1, 0.0, 2.0, "Ciao."), cue(2, 10.0, 12.0, "Addio.")]
        out, _ = repair_caption_holes(cues, 12.0, [(4.0, 7.0)], transcriber({4.2: "Grazie."}), language="it")
        self.assertEqual(texts(out), ["Ciao.", "Grazie.", "Addio."])

    def test_primary_cues_are_never_filtered(self):
        cues = [cue(1, 0.0, 2.0, "Grazie per la visione!"), cue(2, 10.0, 12.0, "Addio.")]
        out, _ = repair_caption_holes(cues, 12.0, None, transcriber({}), language="it")
        self.assertEqual(texts(out), ["Grazie per la visione!", "Addio."])


class TestFillGapsDropsHallucinations(unittest.TestCase):
    def test_gap_fill_drops_credit_lines(self):
        main_pass = [{"start": 0.0, "end": 10.0, "text": "ciao"}, {"start": 20.0, "end": 30.0, "text": "addio"}]
        heard = [
            seg(10.5, 12.0, " Autore dei sottotitoli e revisione a cura di QTSS"),
            seg(13.0, 14.0, " Grazie."),
        ]
        with mock.patch.object(video_subtitles, "_transcribe_clip", return_value=heard):
            added = fill_transcript_gaps(Path("unused.wav"), main_pass, 30.0, api_url="http://w", language="it")
        self.assertEqual([s["text"] for s in added], [" Grazie."])


class TestLyricsByEvidence(unittest.TestCase):
    CUES = [cue(1, 0.0, 2.0, "Ciao."), cue(2, 50.0, 52.0, "Addio.")]

    def run_gap(self, speech, singing, text="Che cosa stai facendo?"):
        out, _ = repair_caption_holes(
            self.CUES, 52.0, speech, transcriber({10.0: text}), language="it", singing_spans=singing,
        )
        return texts(out)[1]

    def test_dialogue_under_music_with_no_singing_is_not_marked(self):
        self.assertEqual(self.run_gap(None, []), "Che cosa stai facendo?")

    def test_singing_over_the_cue_marks_lyrics(self):
        self.assertEqual(self.run_gap(None, [(9.0, 14.0)]), "♪ Che cosa stai facendo? ♪")

    def test_singing_elsewhere_does_not_mark(self):
        self.assertEqual(self.run_gap(None, [(30.0, 40.0)]), "Che cosa stai facendo?")

    def test_no_speech_found_by_the_voice_detector_marks_lyrics(self):
        self.assertEqual(self.run_gap([(30.0, 40.0)], []), "♪ Che cosa stai facendo? ♪")

    def test_speech_without_singing_is_dialogue(self):
        self.assertEqual(self.run_gap([(9.0, 14.0)], []), "Che cosa stai facendo?")

    def test_no_detector_output_keeps_the_old_rule(self):
        self.assertEqual(self.run_gap(None, None), "♪ Che cosa stai facendo? ♪")

    def test_dialogue_in_another_language_is_still_dropped_by_the_language_check(self):
        text = "I really do not know what you are talking about at all"
        self.assertEqual(texts(repair_caption_holes(
            self.CUES, 52.0, None, transcriber({10.0: text}), language="it", singing_spans=[],
        )[0]), ["Ciao.", "Addio."])

    def test_singing_in_another_language_is_kept(self):
        text = "I really do not know what you are talking about at all"
        self.assertEqual(self.run_gap(None, [(9.0, 14.0)], text).replace("\n", " "), f"♪ {text} ♪")

    def test_speech_hole_over_singing_is_lyrics(self):
        out, _ = repair_caption_holes(
            [cue(1, 0.0, 2.0, "Ciao."), cue(2, 10.0, 12.0, "Addio.")], 12.0, [(4.0, 7.0)],
            transcriber({4.2: "Balliamo tutta la notte"}), language="it", singing_spans=[(3.0, 8.0)],
        )
        self.assertEqual(texts(out)[1], "♪ Balliamo tutta la notte ♪")


class TestSingingSpans(unittest.TestCase):
    def test_singing_spans_use_the_singing_score_only(self):
        import numpy as np

        class Tagger:
            def __call__(self, audio):
                raise AssertionError("music score must not be used")

            def singing(self, audio):
                seconds = int(len(audio) / 16000)
                return np.array([0.9 if 3 <= i // 2 < 8 else 0.0 for i in range(seconds * 2)])

        tmp_audio = np.zeros(16000 * 12, dtype=np.float32)
        with mock.patch.object(video_subtitles, "_read_wav_16k", return_value=tmp_audio):
            spans = video_subtitles.detect_singing_spans(Path("x.wav"), tagger=Tagger())
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 3.0, delta=1.0)
        self.assertAlmostEqual(spans[0][1], 8.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
