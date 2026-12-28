"""
test_recommend.py - `--recommend VIDEO` (epic 10): the usage errors, the sample clips picked from the
voice detector's speech map, the clip-to-video time map and the temporary clip files.

No ffmpeg and no model: audio extraction is replaced by a silent 16 kHz WAV and the voice detector by
a fake speech map.
"""

import contextlib
import gc
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import wave
import weakref

import video_subtitles
from video_subtitles import (
    EXIT_USAGE,
    NoSpeechError,
    SampleClip,
    SubtitleCue,
    main,
    pick_sample_clips,
    run_engines_on_clips,
    sample_clips,
    shift_clip_cues,
)


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def speech_total(regions):
    return sum(end - start for start, end in regions)


def overlap(regions, start, end):
    return sum(max(0.0, min(e, end) - max(s, start)) for s, e in regions)


def video_time_at_speech(regions, seconds):
    """Video time where the speech heard so far reaches seconds (computed apart from the code)."""
    heard = 0.0
    for start, end in regions:
        if heard + (end - start) >= seconds:
            return start + (seconds - heard)
        heard += end - start
    return regions[-1][1]


# A long video (about 90 minutes): 2 minutes of intro music, then three equal blocks of talk, each
# sparse (4 s in every 20 s) around one dense scene (5.5 s in every 6 s), so each third of the speech
# time is one block with its dense scene in the middle
BLOCK_STARTS = (120.0, 1920.0, 3720.0)
LONG_SPEECH = [
    region
    for base in BLOCK_STARTS
    for region in (
        [(base + 20 * i, base + 4 + 20 * i) for i in range(40)]
        + [(base + 800 + 6 * i, base + 805.5 + 6 * i) for i in range(20)]
        + [(base + 920 + 20 * i, base + 924 + 20 * i) for i in range(40)]
    )
]


class TestPickSampleClips(unittest.TestCase):
    def test_three_clips_spread_over_a_long_speech_map_each_inside_one_third(self):
        clips = pick_sample_clips(LONG_SPEECH, 3, 60)
        self.assertEqual(len(clips), 3)
        total = speech_total(LONG_SPEECH)
        bounds = [video_time_at_speech(LONG_SPEECH, total * k / 3) for k in range(4)]
        bounds[0] = LONG_SPEECH[0][0]
        for k, clip in enumerate(clips):
            with self.subTest(clip=k):
                self.assertEqual(len(clip.pieces), 1)
                self.assertAlmostEqual(clip.end - clip.start, 60.0)
                self.assertGreaterEqual(clip.start, bounds[k] - 1e-6)
                self.assertLessEqual(clip.end, bounds[k + 1] + 1e-6)

    def test_each_clip_is_the_window_of_most_speech_in_its_third(self):
        clips = pick_sample_clips(LONG_SPEECH, 3, 60)
        # Each third holds one dense scene (5.5 s of speech in every 6 s); the clip lands on it
        for clip, base in zip(clips, BLOCK_STARTS):
            # Windows that hold the same speech tie and the earliest wins, so a clip may start up to
            # one gap (0.5 s) before the scene's first region
            self.assertGreaterEqual(clip.start, base + 800 - 0.5 - 1e-6)
            self.assertLessEqual(clip.end, base + 920 + 1e-6)
            self.assertGreaterEqual(overlap(LONG_SPEECH, clip.start, clip.end), 54.0)

    def test_clips_skip_intro_music_and_trailing_silence(self):
        clips = pick_sample_clips(LONG_SPEECH, 3, 60)
        self.assertGreaterEqual(clips[0].start, 120.0)
        self.assertLessEqual(clips[-1].end, LONG_SPEECH[-1][1])

    def test_the_pick_is_deterministic(self):
        first = [clip.pieces for clip in pick_sample_clips(LONG_SPEECH, 4, 45)]
        second = [clip.pieces for clip in pick_sample_clips(list(LONG_SPEECH), 4, 45)]
        self.assertEqual(first, second)

    def test_one_clip_per_part_for_every_clip_count(self):
        for count in range(1, 11):
            with self.subTest(count=count):
                clips = pick_sample_clips(LONG_SPEECH, count, 10)
                self.assertEqual(len(clips), count)
                starts = [clip.start for clip in clips]
                self.assertEqual(starts, sorted(starts))
                for before, after in zip(clips, clips[1:]):
                    self.assertLessEqual(before.end, after.start + 1e-6)

    def test_a_short_video_gives_one_clip_of_all_its_speech(self):
        regions = [(5.0, 20.0), (30.0, 70.0), (90.0, 120.0)]  # 85 s of speech < 3 x 60 s
        clips = pick_sample_clips(regions, 3, 60)
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].pieces, regions)
        self.assertAlmostEqual(clips[0].duration, 85.0)

    def test_exactly_n_times_s_of_speech_still_gives_n_clips(self):
        regions = [(0.0, 60.0), (100.0, 160.0), (200.0, 260.0)]
        clips = pick_sample_clips(regions, 3, 60)
        self.assertEqual([clip.pieces for clip in clips], [[(0.0, 60.0)], [(100.0, 160.0)], [(200.0, 260.0)]])

    def test_no_speech_gives_no_clip(self):
        self.assertEqual(pick_sample_clips([], 3, 60), [])


class TestClipTimeMap(unittest.TestCase):
    def test_a_single_window_shifts_by_its_start(self):
        clip = SampleClip(pieces=[(600.0, 660.0)])
        self.assertAlmostEqual(clip.to_video(0.0), 600.0)
        self.assertAlmostEqual(clip.to_video(12.5), 612.5)
        self.assertAlmostEqual(clip.to_video(60.0, end=True), 660.0)

    def test_a_concatenated_clip_maps_each_piece_back_to_the_video(self):
        clip = SampleClip(pieces=[(5.0, 20.0), (30.0, 70.0), (90.0, 120.0)])
        self.assertAlmostEqual(clip.to_video(0.0), 5.0)
        self.assertAlmostEqual(clip.to_video(10.0), 15.0)
        self.assertAlmostEqual(clip.to_video(15.0), 30.0)           # a start on a seam opens the next piece
        self.assertAlmostEqual(clip.to_video(15.0, end=True), 20.0)  # an end on a seam closes the previous one
        self.assertAlmostEqual(clip.to_video(60.0), 95.0)
        self.assertAlmostEqual(clip.to_video(85.0, end=True), 120.0)

    def test_a_time_past_the_clip_end_runs_on_from_the_last_piece(self):
        # An engine can return a cue end a little past the clip's audio
        clip = SampleClip(pieces=[(5.0, 20.0), (30.0, 70.0)])
        self.assertAlmostEqual(clip.to_video(56.0, end=True), 71.0)

    def test_cues_are_shifted_onto_the_video_clock(self):
        clip = SampleClip(pieces=[(5.0, 20.0), (30.0, 70.0)])
        cues = [SubtitleCue(1, 1.0, 4.0, ["Bonjour"]), SubtitleCue(2, 16.0, 25.0, ["Ça va ?"])]
        shifted = shift_clip_cues(cues, clip)
        self.assertEqual([(c.index, c.start, c.end, c.lines) for c in shifted],
                         [(1, 6.0, 9.0, ["Bonjour"]), (2, 31.0, 40.0, ["Ça va ?"])])
        # The engine's own cues are left on the clip clock
        self.assertEqual((cues[0].start, cues[0].end), (1.0, 4.0))


def write_silent_wav(path, seconds):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * int(seconds * 16000))


API_KEY = "sk-fake-recommend-key-0123456789abcdef"  # "fake" marks it as a placeholder for the key scan
ENGINES = {
    "small": {"type": "local", "model": "small"},
    "large": {"type": "local", "model": "large-v3"},
    "remote": {"type": "api", "url": "http://gpu:8000", "model": "parakeet", "api_key_env": "RECOMMEND_TEST_KEY"},
}


# The real lookup, kept before RecommendCase patches it
SPOKEN_LANGUAGE = video_subtitles.spoken_language


class FakeModel:
    def __init__(self, size):
        self.size = size


class RecommendCase(unittest.TestCase):
    """A fake video, a private temp dir, silent extracted audio and a fake speech map."""

    AUDIO_SECONDS = 400.0
    SPEECH = [(40.0 + 30 * i, 64.0 + 30 * i) for i in range(12)]  # 288 s of speech

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.video = self.root / "ep.mkv"
        self.video.write_bytes(b"not really a video")
        self.temp = self.root / "tmp"
        self.temp.mkdir()
        patcher = mock.patch.object(tempfile, "tempdir", str(self.temp))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.extract_calls = []

        @contextlib.contextmanager
        def fake_extract(video_path, timeout=600.0, temp_dir=None, duration=None):
            self.extract_calls.append((video_path, temp_dir, duration))
            wav = Path(tempfile.mkstemp(suffix=".wav", dir=temp_dir)[1])
            write_silent_wav(wav, self.AUDIO_SECONDS)
            try:
                yield wav
            finally:
                wav.unlink()

        for name, kwargs in (
            ("extract_audio_track", {"side_effect": fake_extract}),
            ("detect_speech_regions", {"side_effect": lambda wav: list(self.SPEECH)}),
            ("spoken_language", {"return_value": ("fr", "audio track")}),
            ("probe_subtitle_streams", {"return_value": []}),
            ("load_whisper_model", {"side_effect": self.fake_load_whisper_model}),
            ("check_remote_api_health", {"return_value": True}),
            ("build_cues", {"new": self.fake_build_cues}),
        ):
            patcher = mock.patch.object(video_subtitles, name, **kwargs)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)

        # The engines file: two local engines and one API engine, found through $VIDEO_SUBTITLES_ENGINES
        self.engines_file = self.write_engines(ENGINES)
        patcher = mock.patch.dict(
            "os.environ", {video_subtitles.ENGINES_CONFIG_ENV: str(self.engines_file), "RECOMMEND_TEST_KEY": API_KEY}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.transcriptions = []  # (engine label, clip WAV name, build_cues options), in call order
        self.live_models = []  # weak references to every local model loaded
        self.failing = {}  # engine label -> exception its build_cues call raises
        self.overlaps = []  # (model loaded, models still alive) for each overlapping load

    def write_engines(self, engines, name="engines.json"):
        path = self.root / name
        path.write_text(json.dumps({"engines": engines, "default": [next(iter(engines))]}), encoding="utf-8")
        return path

    def fake_load_whisper_model(self, model_size, device=None, compute_type=None):
        gc.collect()
        alive = [ref().size for ref in self.live_models if ref() is not None]
        if alive:
            # Kept apart: the run records an exception raised here as a failed engine and goes on
            self.overlaps.append((model_size, alive))
        model = FakeModel(model_size)
        self.live_models.append(weakref.ref(model))
        return model, "cpu", "int8"

    def fake_build_cues(self, wav_path, **options):
        # A plain function, not a Mock: a Mock would keep the model alive in its call list
        model = options.pop("model")
        label = model.size if model is not None else f"api:{options['remote_model']}"
        self.transcriptions.append((label, Path(wav_path).name, options))
        if label in self.failing:
            raise self.failing[label]
        cues = [SubtitleCue(1, 1.0, 3.0, [f"{label} {Path(wav_path).stem}"])]
        return video_subtitles.PipelineResult("fr", 1.0, 60.0, cues, {})

    def temp_files(self):
        return sorted(str(p.relative_to(self.temp)) for p in self.temp.rglob("*"))

    def assert_usage_error(self, argv, *expected):
        with mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: "human"}):
            code, out, err = run_main(argv)
        self.assertEqual(code, EXIT_USAGE, err)
        for text in expected:
            self.assertIn(text, err)
        self.extract_audio_track.assert_not_called()
        return err


class TestSampleClipFiles(RecommendCase):
    def test_clips_are_16k_wavs_of_the_picked_windows_and_are_deleted_after(self):
        with sample_clips(self.video, 3, 60, timeout=600.0) as sample:
            self.assertEqual(sample.speech_regions, self.SPEECH)
            self.assertEqual(len(sample.clips), 3)
            for clip in sample.clips:
                self.assertTrue(clip.wav_path.is_file())
                self.assertEqual(clip.wav_path.parent.parent, self.temp)
                with wave.open(str(clip.wav_path), "rb") as wf:
                    self.assertEqual((wf.getframerate(), wf.getnchannels(), wf.getsampwidth()), (16000, 1, 2))
                    self.assertEqual(wf.getnframes(), 60 * 16000)
        self.assertEqual(self.temp_files(), [])
        self.assertEqual(len(self.extract_calls), 1)

    def test_a_short_video_writes_one_concatenated_clip(self):
        self.SPEECH = [(10.0, 25.0), (50.0, 80.0)]
        with sample_clips(self.video, 3, 60, timeout=600.0) as sample:
            self.assertEqual(len(sample.clips), 1)
            with wave.open(str(sample.clips[0].wav_path), "rb") as wf:
                self.assertEqual(wf.getnframes(), 45 * 16000)
        self.assertEqual(self.temp_files(), [])

    def test_temp_files_are_gone_after_an_exception(self):
        with self.assertRaises(RuntimeError):
            with sample_clips(self.video, 3, 60, timeout=600.0) as sample:
                self.assertTrue(all(clip.wav_path.is_file() for clip in sample.clips))
                raise RuntimeError("engine blew up")
        self.assertEqual(self.temp_files(), [])

    def test_temp_files_are_gone_when_writing_a_clip_fails(self):
        real_write = video_subtitles.write_clip_wav
        calls = []

        def write_then_fail(source, clip, path):
            calls.append(path)
            if len(calls) == 2:
                raise OSError("disk full")
            return real_write(source, clip, path)

        with mock.patch.object(video_subtitles, "write_clip_wav", side_effect=write_then_fail):
            with self.assertRaises(OSError):
                with sample_clips(self.video, 3, 60, timeout=600.0):
                    self.fail("no sample after a failed write")
        self.assertEqual(self.temp_files(), [])

    def test_no_speech_raises_with_the_exact_message(self):
        self.SPEECH = []
        with self.assertRaises(NoSpeechError) as caught:
            with sample_clips(self.video, 3, 60, timeout=600.0):
                self.fail("no sample without speech")
        self.assertEqual(str(caught.exception), f"no speech found in {self.video}; nothing to compare")
        self.assertEqual(self.temp_files(), [])


class TestRecommendMain(RecommendCase):
    def test_a_run_picks_the_clips_logs_the_language_and_cleans_up(self):
        with self.assertLogs("video_subtitles", level="INFO") as logs:
            code, out, err = run_main(["--recommend", str(self.video), "--sample-seconds", "30"])
        self.assertEqual(code, 0, err)
        self.spoken_language.assert_called_once()
        self.assertEqual(self.spoken_language.call_args.args[0], self.video)
        self.assertIsNone(self.spoken_language.call_args.kwargs.get("language"))
        text = "\n".join(logs.output)
        self.assertIn("recommend: spoken language fr (from audio track)", text)
        self.assertEqual(text.count("recommend: clip "), 3)
        self.assertEqual(self.temp_files(), [])

    def test_language_wins_and_is_passed_to_the_lookup(self):
        code, _, err = run_main(["--recommend", str(self.video), "--language", "it"])
        self.assertEqual(code, 0, err)
        self.assertEqual(self.spoken_language.call_args.kwargs.get("language"), "it")

    def test_sample_options_reach_the_clip_picker(self):
        with mock.patch.object(video_subtitles, "pick_sample_clips", wraps=video_subtitles.pick_sample_clips) as pick:
            code, _, err = run_main(
                ["--recommend", str(self.video), "--sample-clips", "5", "--sample-seconds", "20"]
            )
        self.assertEqual(code, 0, err)
        pick.assert_called_once_with(self.SPEECH, 5, 20)

    def probe_untagged_video(self, argv):
        """Runs --recommend with the real spoken-language lookup on a video with an untagged audio track."""
        self.spoken_language.side_effect = SPOKEN_LANGUAGE
        probed = []

        def detect(model, wav_path):
            # A plain function, not a Mock: a Mock would keep the model alive in its call list
            probed.append(model.size)
            return "fr"

        with mock.patch.object(video_subtitles, "probe_audio_streams", return_value=[{"index": 1, "tags": {}}]), \
                mock.patch.object(video_subtitles, "detect_spoken_language", new=detect), \
                self.assertLogs("video_subtitles", level="INFO") as logs:
            code, _, err = run_main(["--recommend", str(self.video), *argv])
        self.assertEqual(code, 0, err)
        return probed, "\n".join(logs.output)

    def test_an_untagged_video_without_language_reaches_the_probe(self):
        probed, text = self.probe_untagged_video([])
        # The default engine's local model runs the 30-second probe, and is released before the engines load
        self.assertEqual(probed, ["small"])
        self.assertEqual(self.extract_calls[0][2], video_subtitles.LANGUAGE_PROBE_SECONDS)
        self.assertIn("recommend: spoken language fr (from detected)", text)
        self.assertEqual(self.overlaps, [])

    def test_language_skips_the_probe(self):
        probed, text = self.probe_untagged_video(["--language", "it"])
        self.assertEqual(probed, [])
        self.assertIn("recommend: spoken language it (from --language)", text)

    def test_a_remote_default_engine_skips_the_probe(self):
        engines = {"remote": ENGINES["remote"], "small": ENGINES["small"]}
        probed, text = self.probe_untagged_video(["--engines-file", str(self.write_engines(engines, "remote.json"))])
        self.assertEqual(probed, [])
        self.assertIn("recommend: spoken language unknown (from unknown)", text)

    def test_no_speech_exits_1_with_the_exact_message(self):
        self.SPEECH = []
        with mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: "human"}), \
                self.assertLogs("video_subtitles", level="ERROR") as logs:
            code, _, _ = run_main(["--recommend", str(self.video)])
        self.assertEqual(code, 1)
        self.assertIn(f"no speech found in {self.video}; nothing to compare", "\n".join(logs.output))
        self.assertEqual(self.temp_files(), [])

    def test_no_speech_in_axi_mode_is_an_error_document(self):
        self.SPEECH = []
        code, out, _ = run_main(["--recommend", str(self.video), "--json"])
        self.assertEqual(code, 1)
        self.assertIn(f'"message": "no speech found in {self.video}; nothing to compare"', out)

    def test_an_extraction_failure_exits_1_and_cleans_up(self):
        self.extract_audio_track.side_effect = RuntimeError("Failed to extract audio track from 'ep.mkv': boom")
        with mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: "human"}), \
                self.assertLogs("video_subtitles", level="ERROR") as logs:
            code, _, _ = run_main(["--recommend", str(self.video)])
        self.assertEqual(code, 1)
        self.assertIn("Failed to extract audio track", "\n".join(logs.output))
        self.assertEqual(self.temp_files(), [])

    def test_an_exception_after_the_clips_are_written_still_cleans_up(self):
        with mock.patch.object(video_subtitles, "log_sample_clips", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                main(["--recommend", str(self.video)])
        self.assertEqual(self.temp_files(), [])


class TestRecommendUsageErrors(RecommendCase):

    def test_each_refused_flag_exits_2_and_is_named(self):
        cases = {
            "--translate-to": ["--translate-to", "en"],
            "--embed": ["--embed"],
            "--overwrite": ["--overwrite"],
            "--repair-only": ["--repair-only"],
            "--check": ["--check"],
            "--task translate": ["--task", "translate"],
            "--from-subs": ["--from-subs", "auto"],
        }
        for flag, extra in cases.items():
            with self.subTest(flag=flag):
                self.assert_usage_error(
                    ["--recommend", str(self.video), *extra], f"--recommend cannot be combined with {flag}"
                )

    def test_each_option_recommend_does_not_use_exits_2_before_any_work(self):
        # Generation, translation and --check options --recommend never reads are usage errors, not ignored
        cases = {
            "--against": ["--against", str(self.video)],
            "--fill-gaps": ["--fill-gaps"],
            "--fill-gaps-url": ["--fill-gaps-url", "http://gpu:8000"],
            "--fill-gaps-model": ["--fill-gaps-model", "small"],
            "--api-key": ["--api-key", "secret"],
            "--output-format": ["--output-format", "vtt"],
            "--output-dir": ["--output-dir", str(self.root)],
            "--sub-lang-tag": ["--sub-lang-tag", "fr"],
            "--skip-lang-check": ["--skip-lang-check"],
            "--lang-check-threshold": ["--lang-check-threshold", "0.2"],
            "--skip-hole-repair": ["--skip-hole-repair"],
            "--min-hole": ["--min-hole", "2"],
            "--min-gap": ["--min-gap", "10"],
            "--min-music-gap": ["--min-music-gap", "5"],
            "--no-engine-fallback": ["--no-engine-fallback"],
            "--min": ["--min"],
        }
        for flag, extra in cases.items():
            for output in ("human", "axi"):
                with self.subTest(flag=flag, output=output), \
                        mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: output}):
                    code, out, err = run_main(["--recommend", str(self.video), *extra])
                    self.assertEqual(code, EXIT_USAGE, err)
                    self.assertIn(f"--recommend cannot be combined with {flag}.", out + err)
        self.extract_audio_track.assert_not_called()
        self.spoken_language.assert_not_called()
        self.load_whisper_model.assert_not_called()
        self.check_remote_api_health.assert_not_called()
        self.assertEqual(self.transcriptions, [])

    def test_several_refused_flags_are_listed_together(self):
        self.assert_usage_error(
            ["--recommend", str(self.video), "--overwrite", "--embed"],
            "--recommend cannot be combined with --embed, --overwrite.",
        )

    def test_task_transcribe_is_allowed(self):
        with mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: "human"}):
            code, _, err = run_main(["--recommend", str(self.video), "--task", "transcribe"])
        self.assertEqual(code, 0, err)

    def test_model_and_api_url_get_the_engines_file_message(self):
        message = "--recommend compares the engines in the engines file; drop --model/--api-url"
        for extra in (["--model", "small"], ["--api-url", "http://gpu:8000"],
                      ["--model", "small", "--api-url", "http://gpu:8000"]):
            with self.subTest(extra=extra):
                self.assert_usage_error(["--recommend", str(self.video), *extra], message)

    def test_show_engines_exits_2(self):
        self.assert_usage_error(
            ["--recommend", str(self.video), "--show-engines"], "--recommend cannot be combined with --show-engines."
        )

    def test_a_directory_exits_2(self):
        self.assert_usage_error(["--recommend", str(self.root)], "--recommend takes one video file", str(self.root))

    def test_a_missing_file_exits_2(self):
        self.assert_usage_error(["--recommend", str(self.root / "nope.mkv")], "--recommend: no such file")

    def test_a_positional_input_too_exits_2(self):
        self.assert_usage_error(["--recommend", str(self.video), str(self.video)], "drop INPUT")

    def test_sample_clips_out_of_range_exits_2(self):
        for value in ("0", "11", "-1"):
            with self.subTest(value=value):
                self.assert_usage_error(
                    ["--recommend", str(self.video), "--sample-clips", value],
                    f"--sample-clips must be between 1 and 10 (got {value}).",
                )

    def test_sample_seconds_out_of_range_exits_2(self):
        for value in ("9", "301"):
            with self.subTest(value=value):
                self.assert_usage_error(
                    ["--recommend", str(self.video), "--sample-seconds", value],
                    f"--sample-seconds must be between 10 and 300 (got {value}).",
                )

    def test_sample_bounds_are_accepted(self):
        for extra in (["--sample-clips", "1", "--sample-seconds", "10"],
                      ["--sample-clips", "10", "--sample-seconds", "300"]):
            with self.subTest(extra=extra), mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: "human"}):
                code, _, err = run_main(["--recommend", str(self.video), *extra])
                self.assertEqual(code, 0, err)

    def test_sample_options_without_recommend_exit_2(self):
        for extra in (["--sample-clips", "3"], ["--sample-seconds", "60"]):
            with self.subTest(extra=extra):
                self.assert_usage_error([str(self.video), *extra], "work only with --recommend")

    def test_check_refuses_the_sample_options(self):
        self.assert_usage_error(
            [str(self.root / "ep.srt"), "--check", "--sample-clips", "3"], "--sample-clips"
        )


NEEDS_TWO = "--recommend needs at least 2 engines; list them in engines.yaml (see docs/engines.md)"


class TestRecommendEngines(RecommendCase):
    def run_human(self, argv):
        with mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: "human"}), \
                self.assertLogs("video_subtitles", level="INFO") as logs:
            code, _, err = run_main(argv)
        return code, err, "\n".join(logs.output)

    def labels(self):
        return [(label, wav) for label, wav, _ in self.transcriptions]

    def test_three_engines_on_three_clips_make_nine_transcriptions(self):
        code, err, _ = self.run_human(["--recommend", str(self.video)])
        self.assertEqual(code, 0, err)
        # Engine by engine, in the order of the engines file, each over every clip
        self.assertEqual(self.labels(), [
            (label, f"clip{n}.wav") for label in ("small", "large-v3", "api:parakeet") for n in (1, 2, 3)
        ])
        self.assertEqual(self.overlaps, [])
        self.assertEqual(self.temp_files(), [])

    def test_each_transcription_has_the_language_and_no_repair_fill_or_fallback(self):
        code, err, _ = self.run_human(["--recommend", str(self.video), "--api-timeout", "42"])
        self.assertEqual(code, 0, err)
        for label, _, options in self.transcriptions:
            with self.subTest(engine=label):
                self.assertEqual(options["language"], "fr")
                self.assertIs(options["repair_holes"], False)
                self.assertIs(options["fill_gaps"], False)
                self.assertIsNone(options["fallback_engines"])
                self.assertEqual(options["api_timeout"], 42.0)
                self.assertEqual(options["task"], "transcribe")
        api = [options for label, _, options in self.transcriptions if label == "api:parakeet"]
        self.assertEqual({(o["api_url"], o["remote_model"], o["api_key"]) for o in api},
                         {("http://gpu:8000", "parakeet", API_KEY)})
        local = [options for label, _, options in self.transcriptions if not label.startswith("api:")]
        self.assertTrue(all(o["api_url"] is None and o["api_key"] is None for o in local))

    def test_the_language_option_reaches_every_engine(self):
        self.spoken_language.return_value = ("it", "--language")
        code, err, _ = self.run_human(["--recommend", str(self.video), "--language", "it"])
        self.assertEqual(code, 0, err)
        self.assertEqual({o["language"] for _, _, o in self.transcriptions}, {"it"})

    def test_an_unknown_language_lets_each_engine_detect_it(self):
        self.spoken_language.return_value = (None, "unknown")
        code, err, _ = self.run_human(["--recommend", str(self.video)])
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.transcriptions), 9)
        self.assertEqual({o["language"] for _, _, o in self.transcriptions}, {None})

    def test_local_engines_are_loaded_one_at_a_time(self):
        engines = dict(ENGINES, tiny={"type": "local", "model": "tiny"})
        self.engines_file.write_text(json.dumps({"engines": engines, "default": ["small"]}), encoding="utf-8")
        code, err, _ = self.run_human(["--recommend", str(self.video)])
        self.assertEqual(code, 0, err)
        # fake_load_whisper_model records any earlier model still alive when the next one loads
        self.assertEqual(self.overlaps, [])
        self.assertEqual(len(self.transcriptions), 12)
        self.assertEqual([c.kwargs["model_size"] for c in self.load_whisper_model.call_args_list],
                         ["small", "large-v3", "tiny"])
        gc.collect()
        self.assertEqual([ref() for ref in self.live_models], [None, None, None])

    def test_one_log_line_per_engine_and_clip_with_the_time(self):
        code, err, logs = self.run_human(["--recommend", str(self.video)])
        self.assertEqual(code, 0, err)
        for engine in ("small", "large", "remote"):
            for n in (1, 2, 3):
                with self.subTest(engine=engine, clip=n):
                    self.assertRegex(logs, rf"recommend: {engine} on clip {n}: 1 cues in \d+\.\d s")

    def test_an_engine_that_raises_is_recorded_as_failed_and_the_others_run(self):
        self.failing["large-v3"] = video_subtitles.InferenceError("CUDA out of memory")
        code, err, logs = self.run_human(["--recommend", str(self.video)])
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.transcriptions), 9)
        for n in (1, 2, 3):
            self.assertRegex(logs, rf"recommend: large on clip {n}: failed: CUDA out of memory \(\d+\.\d s\)")
            self.assertRegex(logs, rf"recommend: remote on clip {n}: 1 cues in")

    def test_an_api_timeout_is_recorded_as_failed(self):
        # What a timed-out API request raises (requests' ReadTimeout is not installed in CI)
        self.failing["api:parakeet"] = TimeoutError("Read timed out. (read timeout=600.0)")
        code, err, logs = self.run_human(["--recommend", str(self.video)])
        self.assertEqual(code, 0, err)
        self.assertEqual(logs.count("recommend: remote on clip"), 3)
        self.assertEqual(logs.count("failed: Read timed out."), 3)

    def test_an_api_key_in_an_error_is_redacted(self):
        self.failing["api:parakeet"] = RuntimeError(f"401 Unauthorized: bad key {API_KEY}")
        code, err, logs = self.run_human(["--recommend", str(self.video)])
        self.assertEqual(code, 0, err)
        self.assertIn("recommend: remote on clip 1: failed: 401 Unauthorized: bad key", logs)
        self.assertNotIn(API_KEY, logs)
        self.assertNotIn(API_KEY, err)

    def test_an_engine_that_does_not_load_fails_every_clip_and_the_others_run(self):
        self.check_remote_api_health.return_value = False
        code, err, logs = self.run_human(["--recommend", str(self.video), "--engines", "remote,small"])
        self.assertEqual(code, 0, err)
        self.assertEqual(self.labels(), [("small", f"clip{n}.wav") for n in (1, 2, 3)])
        for n in (1, 2, 3):
            self.assertIn(f"recommend: remote on clip {n}: failed: Failed to connect to remote Whisper server", logs)

    def test_engines_limits_the_list_in_the_order_given(self):
        code, err, _ = self.run_human(["--recommend", str(self.video), "--engines", "remote, small,remote"])
        self.assertEqual(code, 0, err)
        self.assertEqual([label for label, _ in self.labels()], ["api:parakeet"] * 3 + ["small"] * 3)
        self.assertEqual([c.kwargs["model_size"] for c in self.load_whisper_model.call_args_list], ["small"])

    def test_an_unknown_engine_name_exits_2(self):
        err = self.assert_usage_error(
            ["--recommend", str(self.video), "--engines", "small,nope"],
            "--engines: unknown engine 'nope'", "large, remote, small",
        )
        self.assertEqual(self.transcriptions, [])
        self.assertNotIn(API_KEY, err)

    def test_one_engine_named_exits_2(self):
        self.assert_usage_error(
            ["--recommend", str(self.video), "--engines", "small"], NEEDS_TWO
        )

    def test_a_one_engine_config_exits_2(self):
        self.write_engines({"small": ENGINES["small"]})
        self.assert_usage_error(["--recommend", str(self.video)], NEEDS_TWO)
        self.load_whisper_model.assert_not_called()

    def test_the_built_in_default_has_one_engine_and_exits_2(self):
        with mock.patch.dict("os.environ"), mock.patch.object(video_subtitles, "ENGINES_CONFIG_DIR", self.root / "none"):
            del video_subtitles.os.environ[video_subtitles.ENGINES_CONFIG_ENV]
            self.assert_usage_error(["--recommend", str(self.video)], NEEDS_TWO)

    def test_engines_file_wins_over_the_environment(self):
        other = self.root / "two.json"
        other.write_text(json.dumps({"engines": {"tiny": {"type": "local", "model": "tiny"},
                                                 "base": {"type": "local", "model": "base"}}}), encoding="utf-8")
        code, err, _ = self.run_human(["--recommend", str(self.video), "--engines-file", str(other)])
        self.assertEqual(code, 0, err)
        self.assertEqual([c.kwargs["model_size"] for c in self.load_whisper_model.call_args_list], ["tiny", "base"])

    def test_a_bad_engines_file_exits_2(self):
        self.engines_file.write_text("{not json", encoding="utf-8")
        self.assert_usage_error(["--recommend", str(self.video)], "invalid JSON")

    def test_engines_without_recommend_exits_2(self):
        self.assert_usage_error(
            [str(self.video), "--engines", "small,large"], "--engines works only with --recommend"
        )

    def test_show_engines_refuses_engines(self):
        self.assert_usage_error(["--show-engines", "--engines", "small,large"], "--engines works only with --recommend.")

    def test_check_refuses_engines(self):
        self.assert_usage_error(
            [str(self.root / "ep.srt"), "--check", "--engines", "small,large"], "--engines"
        )


class TestRunEnginesOnClips(RecommendCase):
    def clips(self):
        return [SampleClip(pieces=[(100.0, 160.0)], wav_path=self.root / "clip1.wav"),
                SampleClip(pieces=[(10.0, 20.0), (50.0, 100.0)], wav_path=self.root / "clip2.wav")]

    def runtime(self):
        return video_subtitles.EngineRuntime(video_subtitles.resolve_engines_config(), api_timeout=30.0)

    def test_results_hold_video_clock_cues_and_a_status(self):
        self.failing["api:parakeet"] = RuntimeError(f"boom {API_KEY}")
        results = run_engines_on_clips(self.runtime(), ["small", "remote"], self.clips(), "fr")
        self.assertEqual([(r.engine, r.clip) for r in results],
                         [("small", 1), ("small", 2), ("remote", 1), ("remote", 2)])
        ok = results[:2]
        self.assertEqual([r.status for r in ok], ["ok", "ok"])
        self.assertEqual([(c.start, c.end) for c in ok[0].cues], [(101.0, 103.0)])
        self.assertEqual([(c.start, c.end) for c in ok[1].cues], [(11.0, 13.0)])
        self.assertEqual([r.status for r in results[2:]], ["failed: boom <redacted>"] * 2)
        self.assertEqual([r.cues for r in results[2:]], [[], []])
        self.assertTrue(all(r.seconds >= 0 for r in results))
        self.assertEqual({o["api_timeout"] for _, _, o in self.transcriptions}, {30.0})

    def test_the_runtime_holds_no_engine_after_the_run(self):
        runtime = self.runtime()
        run_engines_on_clips(runtime, ["small", "large"], self.clips(), "fr")
        self.assertEqual(runtime.cache, {})
        self.assertIsNone(runtime.current)

    def test_an_interrupt_still_releases_the_engine(self):
        runtime = self.runtime()
        self.failing["small"] = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            run_engines_on_clips(runtime, ["small", "large"], self.clips(), "fr")
        self.assertEqual(runtime.cache, {})


SCORE_CLIPS = [SampleClip(pieces=[(100.0, 160.0)]), SampleClip(pieces=[(200.0, 260.0)]),
               SampleClip(pieces=[(300.0, 360.0)])]
FRENCH = [
    "le chat dort sur le canapé depuis ce matin",
    "nous irons au marché demain avec ma sœur",
    "il fait très froid dans cette vieille maison",
]
ENGLISH = [
    "the cat has been sleeping on the sofa since this morning",
    "we will go to the market tomorrow with my sister",
    "it is very cold in this old house tonight",
]


def clip_results(engine, texts, clips=SCORE_CLIPS, seconds=2.0):
    """One ClipTranscription per clip: a cue covering the whole clip per text (a list of texts = several cues)."""
    results = []
    for number, (clip, text) in enumerate(zip(clips, texts), 1):
        lines = text if isinstance(text, list) else [text]
        step = (clip.end - clip.start) / len(lines)
        cues = [SubtitleCue(i + 1, clip.start + i * step, clip.start + (i + 1) * step, [line])
                for i, line in enumerate(lines)]
        results.append(video_subtitles.ClipTranscription(engine, number, seconds, cues))
    return results


def score(engines, reference=None, language="fr", speech=None):
    """score_engines over {name: texts} in dict order, the clips fully spoken unless speech is given."""
    transcriptions = [r for name, texts in engines.items() for r in clip_results(name, texts)]
    scores, _ = video_subtitles.score_engines(
        list(engines), transcriptions, SCORE_CLIPS,
        speech if speech is not None else [clip.pieces[0] for clip in SCORE_CLIPS], language, reference,
    )
    return scores


def write_srt(path, cues):
    path.write_text(video_subtitles.render_srt([SubtitleCue(i, a, b, [t]) for i, (a, b, t) in enumerate(cues, 1)]),
                    encoding="utf-8")
    return path


class TestWordErrorRate(unittest.TestCase):
    def test_text_is_lowercased_nfkc_without_punctuation_and_single_spaced(self):
        self.assertEqual(video_subtitles.normalize_words("  Le CHAT, dort…  «ici» ! ﬁn  "),
                         ["le", "chat", "dort", "ici", "fin"])

    def test_wer_is_one_minus_matched_over_reference_words(self):
        # 3 of the 4 reference words are matched
        self.assertAlmostEqual(video_subtitles.word_error_rate(["a", "b", "x", "d"], ["a", "b", "c", "d"]), 0.25)
        self.assertEqual(video_subtitles.word_error_rate(["a", "b"], ["a", "b"]), 0.0)
        self.assertEqual(video_subtitles.word_error_rate([], ["a", "b"]), 1.0)

    def test_an_empty_reference_has_no_wer(self):
        self.assertIsNone(video_subtitles.word_error_rate(["a"], []))


class TestReferenceWindows(unittest.TestCase):
    def test_reference_text_is_cut_to_each_clips_window(self):
        reference = [
            SubtitleCue(1, 90.0, 99.0, ["avant le premier clip"]),
            SubtitleCue(2, 101.0, 104.0, ["Dans le clip un,"]),
            SubtitleCue(3, 158.0, 170.0, ["à cheval mais surtout dehors"]),  # middle at 164 s: outside
            SubtitleCue(4, 150.0, 162.0, ["à cheval surtout dedans"]),  # middle at 156 s: inside
            SubtitleCue(5, 180.0, 190.0, ["entre deux clips"]),
            SubtitleCue(6, 250.0, 255.0, ["dans le clip deux"]),
        ]
        self.assertEqual(video_subtitles.clip_reference_texts(reference, SCORE_CLIPS),
                         ["Dans le clip un, à cheval surtout dedans", "dans le clip deux", ""])

    def test_a_piecewise_clip_takes_the_cues_of_each_piece(self):
        clip = SampleClip(pieces=[(10.0, 20.0), (50.0, 60.0)])
        reference = [SubtitleCue(1, 12.0, 14.0, ["un"]), SubtitleCue(2, 30.0, 32.0, ["trou"]),
                     SubtitleCue(3, 55.0, 57.0, ["deux"])]
        self.assertEqual(video_subtitles.clip_reference_texts(reference, [clip]), ["un deux"])


class TestScoreEngines(unittest.TestCase):
    def ranking(self, scores):
        return [s.engine for s in scores]

    def test_an_engine_with_a_ten_cue_loop_ranks_last_even_with_the_best_agreement(self):
        tail = " ".join(["merci"] * 10)
        consensus = [f"{FRENCH[0]} {tail}", FRENCH[1], FRENCH[2]]
        engines = {
            # The same words as the consensus, but "merci" is ten identical cues: a loop
            "loop": [[FRENCH[0]] + ["merci"] * 10, FRENCH[1], FRENCH[2]],
            "b": [consensus[0], FRENCH[1].replace("demain", "hier"), FRENCH[2]],
            "c": [consensus[0], FRENCH[1], FRENCH[2].replace("froid", "chaud")],
        }
        scores = score(engines)
        by_name = {s.engine: s for s in scores}
        self.assertLess(by_name["loop"].agreement_wer, by_name["b"].agreement_wer)
        self.assertLess(by_name["loop"].agreement_wer, by_name["c"].agreement_wer)
        self.assertEqual(self.ranking(scores), ["b", "c", "loop"])
        self.assertFalse(by_name["loop"].passed)
        self.assertEqual(by_name["loop"].failures, ["loop"])
        self.assertEqual(by_name["loop"].checks, "fails checks: loop")
        self.assertEqual([s.rank for s in scores], [1, 2, 3])

    def test_a_short_repeat_is_reported_but_is_not_a_loop(self):
        scores = score({"a": [[FRENCH[0]] + ["oui"] * 3, FRENCH[1], FRENCH[2]], "b": FRENCH})
        by_name = {s.engine: s for s in scores}
        self.assertTrue(by_name["a"].passed)
        self.assertIn("repeated_cues", [f["check"] for f in by_name["a"].findings])

    def test_an_engine_in_the_wrong_language_is_marked(self):
        scores = score({"english": ENGLISH, "a": FRENCH, "b": FRENCH})
        by_name = {s.engine: s for s in scores}
        self.assertEqual(by_name["english"].failures, ["language"])
        self.assertEqual(by_name["english"].checks, "fails checks: language")
        self.assertIn(video_subtitles.LANGUAGE_DRIFT_CHECK, [f["check"] for f in by_name["english"].findings])
        self.assertEqual(self.ranking(scores), ["a", "b", "english"])
        self.assertEqual(by_name["a"].checks, "passes")

    def test_an_unknown_language_skips_the_language_check(self):
        scores = score({"english": ENGLISH, "a": FRENCH}, language=None)
        self.assertTrue(all(s.passed for s in scores))
        self.assertEqual({s.language_check for s in scores}, {video_subtitles.LANGUAGE_UNKNOWN})

    def test_with_three_engines_where_two_agree_the_third_ranks_last(self):
        odd = ["un chien court dans le jardin vert", "les enfants jouent au ballon", "la pluie tombe enfin ce soir"]
        scores = score({"odd": odd, "a": FRENCH, "b": FRENCH})
        self.assertEqual(self.ranking(scores), ["a", "b", "odd"])
        by_name = {s.engine: s for s in scores}
        self.assertTrue(by_name["odd"].passed)
        self.assertLess(by_name["a"].agreement_wer, by_name["odd"].agreement_wer)

    def test_agreement_is_the_mean_of_both_directions(self):
        # Clip 1: "a" has 2 words, "b" 4 words with those 2 inside: a->b WER 0.5, b->a WER 0
        engines = {"a": ["chat noir", FRENCH[1], FRENCH[2]], "b": ["le chat noir dort", FRENCH[1], FRENCH[2]]}
        scores = score(engines, language=None)
        self.assertEqual([s.agreement_wer for s in scores], [0.25 / 3, 0.25 / 3])

    def test_a_clip_with_empty_text_is_skipped_in_that_direction(self):
        engines = {"a": ["", FRENCH[1], FRENCH[2]], "b": FRENCH}
        scores = score(engines, language=None)
        # Clip 1: only a against b counts (WER 1.0); clips 2 and 3 agree (0.0)
        self.assertEqual([s.agreement_wer for s in scores], [1 / 3, 1 / 3])

    def test_a_failed_clip_fails_the_engine(self):
        transcriptions = clip_results("a", FRENCH) + clip_results("b", FRENCH) + clip_results("c", FRENCH)
        transcriptions[1] = video_subtitles.ClipTranscription("a", 2, 1.0, [], "CUDA out of memory")
        scores, _ = video_subtitles.score_engines(
            ["a", "b", "c"], transcriptions, SCORE_CLIPS, [c.pieces[0] for c in SCORE_CLIPS], "fr"
        )
        self.assertEqual(self.ranking(scores), ["b", "c", "a"])
        self.assertEqual(scores[-1].failures, ["failed clip"])
        # The failed clip's missing cues are not speech holes
        self.assertNotIn(video_subtitles.SPEECH_HOLE_CHECK, [f["check"] for f in scores[-1].findings])
        self.assertEqual(scores[-1].hole_seconds, 0.0)

    def test_transcriptions_of_engines_not_named_are_ignored(self):
        transcriptions = clip_results("a", FRENCH) + clip_results("stray", ENGLISH) + clip_results("b", FRENCH)
        scores, _ = video_subtitles.score_engines(
            ["a", "b"], transcriptions, SCORE_CLIPS, [c.pieces[0] for c in SCORE_CLIPS], "fr"
        )
        self.assertEqual(self.ranking(scores), ["a", "b"])
        self.assertEqual([s.agreement_wer for s in scores], [0.0, 0.0])

    def test_the_log_names_the_reference_when_one_is_used(self):
        scores = score({"a": FRENCH, "b": FRENCH})
        with self.assertLogs("video_subtitles", level="INFO") as logs:
            video_subtitles.log_engine_scores(scores, True)
        text = "\n".join(logs.output)
        self.assertIn("recommend: ranking by WER against the reference subtitles", text)
        self.assertNotIn("no reference subtitles", text)

    def test_one_passing_engine_has_no_agreement_and_ranks_above_the_failing(self):
        transcriptions = clip_results("a", FRENCH) + clip_results("b", ENGLISH)
        transcriptions += [video_subtitles.ClipTranscription("c", n, 0.5, [], "boom") for n in (1, 2, 3)]
        scores, _ = video_subtitles.score_engines(
            ["c", "b", "a"], transcriptions, SCORE_CLIPS, [c.pieces[0] for c in SCORE_CLIPS], "fr"
        )
        self.assertEqual(self.ranking(scores), ["a", "c", "b"])  # failing engines keep the config order
        self.assertIsNone(scores[0].agreement_wer)
        self.assertEqual(scores[0].agreement, "-")
        self.assertTrue(scores[0].passed)
        self.assertEqual(scores[1].failures, ["failed clip"])

    def test_speech_holes_are_reported_and_scored_but_never_fail(self):
        # Every clip is speech from end to end; a's only cue on clip 1 starts 30 s after the speech does
        speech = [(100.0, 160.0), (200.0, 260.0), (300.0, 360.0)]
        transcriptions = clip_results("a", FRENCH) + clip_results("b", FRENCH)
        transcriptions[0].cues = [SubtitleCue(1, 130.0, 160.0, [FRENCH[0]])]
        scores, _ = video_subtitles.score_engines(["a", "b"], transcriptions, SCORE_CLIPS, speech, "fr")
        by_name = {s.engine: s for s in scores}
        self.assertTrue(by_name["a"].passed)
        self.assertAlmostEqual(by_name["a"].hole_seconds, 30.0)
        self.assertIn(video_subtitles.SPEECH_HOLE_CHECK, [f["check"] for f in by_name["a"].findings])
        self.assertEqual(by_name["b"].hole_seconds, 0.0)

    def test_speech_outside_the_clips_is_not_a_hole(self):
        scores = score({"a": FRENCH, "b": FRENCH}, speech=[(0.0, 400.0)])
        self.assertEqual([s.hole_seconds for s in scores], [0.0, 0.0])

    def test_the_engine_closest_to_the_reference_ranks_first_against_agreement(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        truth = ["Un chien court dans le jardin.", "Les enfants jouent au ballon !", "La pluie tombe enfin."]
        path = write_srt(root / "ep.fr.srt", [(105.0, 110.0, truth[0]), (205.0, 210.0, truth[1]),
                                              (305.0, 310.0, truth[2])])
        reference = video_subtitles.read_source_subtitles(path)
        engines = {"a": FRENCH, "b": FRENCH, "close": [t.lower() for t in truth]}
        self.assertEqual(self.ranking(score(engines)), ["a", "b", "close"])  # agreement alone
        scores = score(engines, reference=reference)
        self.assertEqual(self.ranking(scores), ["close", "a", "b"])
        self.assertEqual(scores[0].reference_wer, 0.0)
        self.assertGreater(scores[1].reference_wer, 0.0)

    def test_a_reference_with_no_text_in_any_clip_falls_back_to_agreement(self):
        reference = [SubtitleCue(1, 10.0, 20.0, ["loin des clips"])]
        odd = ["un chien court dans le jardin vert", "les enfants jouent au ballon", "la pluie tombe enfin ce soir"]
        scores = score({"odd": odd, "a": FRENCH, "b": FRENCH}, reference=reference)
        self.assertEqual(self.ranking(scores), ["a", "b", "odd"])
        self.assertEqual({s.reference_wer for s in scores}, {None})

    def test_reference_cues_of_only_punctuation_do_not_rank_by_the_reference(self):
        reference = [SubtitleCue(i, start + 5.0, start + 10.0, [text])
                     for i, (start, text) in enumerate(((100.0, "..."), (200.0, "-"), (300.0, "...")), 1)]
        transcriptions = [r for name in ("a", "b") for r in clip_results(name, FRENCH)]
        scores, use_reference = video_subtitles.score_engines(
            ["a", "b"], transcriptions, SCORE_CLIPS, [c.pieces[0] for c in SCORE_CLIPS], "fr", reference
        )
        self.assertIs(use_reference, False)
        self.assertEqual({s.reference_wer for s in scores}, {None})

    def test_equal_scores_keep_the_config_order(self):
        self.assertEqual(self.ranking(score({"z": FRENCH, "m": FRENCH, "a": FRENCH})), ["z", "m", "a"])

    def test_scores_are_stable_across_two_runs(self):
        odd = ["un chien court dans le jardin vert", "les enfants jouent au ballon", "la pluie tombe enfin ce soir"]
        engines = {"english": ENGLISH, "odd": odd, "a": FRENCH, "b": [FRENCH[0], FRENCH[1].upper(), FRENCH[2]]}
        first, second = score(engines), score(engines)
        self.assertEqual(first, second)
        self.assertEqual(self.ranking(first), ["a", "b", "odd", "english"])

    def test_seconds_per_clip_is_the_mean_time(self):
        transcriptions = clip_results("a", FRENCH, seconds=3.0) + clip_results("b", FRENCH, seconds=1.0)
        scores, _ = video_subtitles.score_engines(["a", "b"], transcriptions, SCORE_CLIPS, [], "fr")
        self.assertEqual([s.seconds_per_clip for s in scores], [3.0, 1.0])


class TestRecommendScoresInMain(RecommendCase):
    def test_the_run_logs_each_engine_with_its_rank_and_checks(self):
        with mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: "human"}), \
                self.assertLogs("video_subtitles", level="INFO") as logs:
            self.failing["large-v3"] = RuntimeError("boom")
            code, _, err = run_main(["--recommend", str(self.video)])
        self.assertEqual(code, 0, err)
        text = "\n".join(logs.output)
        self.assertIn("recommend: no reference subtitles; ranking by agreement", text)
        self.assertRegex(text, r"recommend: #1 small: passes, agreement WER \d\.\d{3}, reference WER -")
        self.assertRegex(text, r"recommend: #2 remote: passes")
        self.assertRegex(text, r"recommend: #3 large: fails checks: failed clip")


class TestRecommendReferenceLookup(RecommendCase):
    """The reference: the first spoken-language sidecar with text, read with read_source_subtitles."""

    def run_json(self):
        # The report as print_recommend_report gets it (the --json keys); --json would quiet the log
        with mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: "human"}), \
                mock.patch.object(video_subtitles, "print_recommend_report") as printed, \
                self.assertLogs("video_subtitles", level="INFO") as logs:
            code, _, err = run_main(["--recommend", str(self.video)])
        self.assertEqual(code, 0, err)
        return printed.call_args.args[0], "\n".join(logs.output)

    def reference_cues(self, text_for_clip):
        """One cue in the middle of each clip's first piece (the clips pick_sample_clips gives the run)."""
        cues = []
        for n, clip in enumerate(pick_sample_clips(self.SPEECH, 3, 60), 1):
            start, end = clip.pieces[0]
            middle = (start + end) / 2
            cues.append((middle - 1.0, middle + 1.0, text_for_clip(n)))
        return cues

    def test_the_engine_closest_to_the_sidecar_ranks_first_against_agreement(self):
        agreement = [e["name"] for e in self.run_json()[0]["engines"]]
        self.assertEqual(agreement[-1], "remote")  # last by agreement alone
        self.transcriptions.clear()
        # The remote engine says exactly what the sidecar says
        sidecar = write_srt(self.root / "ep.fr.srt", self.reference_cues(lambda n: f"api:parakeet clip{n}"))
        report, logs = self.run_json()
        self.assertIs(report["reference"], True)
        self.assertEqual([e["name"] for e in report["engines"]][0], "remote")
        self.assertEqual(report["engines"][0]["reference_wer"], 0.0)
        for engine in report["engines"]:
            self.assertIsNotNone(engine["reference_wer"], engine["name"])
        self.assertIn(f"recommend: reference subtitles '{sidecar}'", logs)

    def test_no_sidecar_ranks_by_agreement_as_before(self):
        report, logs = self.run_json()
        self.assertIs(report["reference"], False)
        self.assertEqual({e["reference_wer"] for e in report["engines"]}, {None})
        self.assertIn("recommend: no \"fr\" reference subtitles", logs)

    def test_a_sidecar_with_no_text_is_not_used(self):
        write_srt(self.root / "ep.fr.srt", self.reference_cues(lambda n: "<i></i>"))
        report, logs = self.run_json()
        self.assertIs(report["reference"], False)
        self.assertEqual({e["reference_wer"] for e in report["engines"]}, {None})
        self.assertNotIn("recommend: reference subtitles '", logs)

    def test_reference_cues_with_no_words_in_the_clips_rank_by_agreement_and_say_so(self):
        # The sidecar has text, but inside the clips only punctuation: no words to score against
        write_srt(self.root / "ep.fr.srt", self.reference_cues(lambda n: "..." if n % 2 else "-"))
        report, logs = self.run_json()
        self.assertIs(report["reference"], False)
        self.assertEqual({e["reference_wer"] for e in report["engines"]}, {None})
        self.assertIn("reference: none; ranked by agreement between the engines",
                      video_subtitles.recommend_report_lines(report))
        self.assertIn("recommend: no reference subtitles; ranking by agreement", logs)

    def test_the_first_sidecar_with_text_is_used(self):
        write_srt(self.root / "ep.fr.srt", self.reference_cues(lambda n: "<i></i>"))
        vtt = self.root / "ep.fr.vtt"
        vtt.write_text(video_subtitles.render_vtt(
            [SubtitleCue(i, a, b, [t]) for i, (a, b, t) in
             enumerate(self.reference_cues(lambda n: f"api:parakeet clip{n}"), 1)]), encoding="utf-8")
        report, logs = self.run_json()
        self.assertIs(report["reference"], True)
        self.assertEqual(report["engines"][0]["name"], "remote")
        self.assertIn(f"recommend: reference subtitles '{vtt}'", logs)

    def test_a_sidecar_in_another_language_is_not_used(self):
        write_srt(self.root / "ep.en.srt", self.reference_cues(lambda n: f"api:parakeet clip{n}"))
        report, _ = self.run_json()
        self.assertIs(report["reference"], False)

    def test_an_unknown_language_uses_no_sidecar(self):
        self.spoken_language.return_value = (None, "unknown")
        write_srt(self.root / "ep.fr.srt", self.reference_cues(lambda n: f"api:parakeet clip{n}"))
        report, _ = self.run_json()
        self.assertIs(report["reference"], False)

    def test_an_unknown_language_looks_for_no_sidecar(self):
        write_srt(self.root / "ep.fr.srt", self.reference_cues(lambda n: f"api:parakeet clip{n}"))
        with mock.patch.object(video_subtitles, "find_source_sidecars", wraps=video_subtitles.find_source_sidecars) as find, \
                mock.patch.object(video_subtitles, "read_source_subtitles") as read:
            self.assertIsNone(video_subtitles.recommend_reference(self.video, None))
        find.assert_not_called()
        read.assert_not_called()
        self.probe_subtitle_streams.assert_not_called()

    def track_cues(self, text_for_clip):
        return [SubtitleCue(i, a, b, [t]) for i, (a, b, t) in enumerate(self.reference_cues(text_for_clip), 1)]

    def test_an_embedded_text_track_is_the_reference_when_no_sidecar_exists(self):
        self.probe_subtitle_streams.return_value = [
            {"index": 2, "codec_name": "subrip", "tags": {"language": "eng"}},
            {"index": 3, "codec_name": "subrip", "tags": {"language": "fre"}},
        ]
        cues = self.track_cues(lambda n: f"api:parakeet clip{n}")
        with mock.patch.object(video_subtitles, "extract_subtitle_track", return_value=cues) as extract:
            report, logs = self.run_json()
        extract.assert_called_once_with(self.video, 3)  # the French track only, by its stream index
        self.assertIs(report["reference"], True)
        self.assertEqual(report["engines"][0]["name"], "remote")
        self.assertEqual(report["engines"][0]["reference_wer"], 0.0)
        self.assertIn("recommend: reference subtitles: embedded track #2 (counting subtitle streams from 1; ffprobe stream index 3), subrip,", logs)

    def test_track_messages_name_the_track_number_and_the_stream_index(self):
        # Epic 17 T2: the second subtitle stream, at ffprobe index 4, is track #2 with index 4
        self.probe_subtitle_streams.return_value = [
            {"index": 2, "codec_name": "hdmv_pgs_subtitle", "tags": {"language": "fr"}},
            {"index": 4, "codec_name": "subrip", "tags": {"language": "fr"}},
        ]
        cues = self.track_cues(lambda n: f"api:parakeet clip{n}")
        with mock.patch.object(video_subtitles, "extract_subtitle_track", return_value=cues):
            _, logs = self.run_json()
        self.assertIn(
            "recommend: embedded track #1 (counting subtitle streams from 1; ffprobe stream index 2) "
            "is not a usable text track (hdmv_pgs_subtitle)",
            logs,
        )
        self.assertIn(
            "recommend: reference subtitles: embedded track #2 (counting subtitle streams from 1; "
            "ffprobe stream index 4), subrip,",
            logs,
        )

    def test_a_sidecar_comes_before_an_embedded_track(self):
        sidecar = write_srt(self.root / "ep.fr.srt", self.reference_cues(lambda n: f"api:parakeet clip{n}"))
        self.probe_subtitle_streams.return_value = [{"index": 2, "codec_name": "subrip", "tags": {"language": "fr"}}]
        with mock.patch.object(video_subtitles, "extract_subtitle_track") as extract:
            report, logs = self.run_json()
        extract.assert_not_called()
        self.assertIs(report["reference"], True)
        self.assertIn(f"recommend: reference subtitles '{sidecar}'", logs)

    def test_an_image_track_is_skipped_and_the_next_text_track_used(self):
        self.probe_subtitle_streams.return_value = [
            {"index": 2, "codec_name": "hdmv_pgs_subtitle", "tags": {"language": "fr"}},
            {"index": 3, "codec_name": "ass", "tags": {"language": "fr"}},
        ]
        cues = self.track_cues(lambda n: f"api:parakeet clip{n}")
        with mock.patch.object(video_subtitles, "extract_subtitle_track", return_value=cues) as extract:
            report, logs = self.run_json()
        extract.assert_called_once_with(self.video, 3)
        self.assertIs(report["reference"], True)
        self.assertIn("embedded track #1 (counting subtitle streams from 1; ffprobe stream index 2) is not a usable text track (hdmv_pgs_subtitle)", logs)

    def test_an_image_track_alone_gives_no_reference(self):
        self.probe_subtitle_streams.return_value = [
            {"index": 2, "codec_name": "hdmv_pgs_subtitle", "tags": {"language": "fr"}}]
        with mock.patch.object(video_subtitles, "extract_subtitle_track") as extract:
            report, _ = self.run_json()
        extract.assert_not_called()
        self.assertIs(report["reference"], False)

    def test_a_track_with_no_text_is_skipped(self):
        self.probe_subtitle_streams.return_value = [
            {"index": 2, "codec_name": "subrip", "tags": {"language": "fr"}},
            {"index": 3, "codec_name": "subrip", "tags": {"language": "fr"}},
        ]
        cues = self.track_cues(lambda n: f"api:parakeet clip{n}")
        with mock.patch.object(video_subtitles, "extract_subtitle_track", side_effect=[[], cues]):
            report, logs = self.run_json()
        self.assertIs(report["reference"], True)
        self.assertIn("embedded track #1 (counting subtitle streams from 1; ffprobe stream index 2) has no text", logs)
        self.assertIn("recommend: reference subtitles: embedded track #2 (counting subtitle streams from 1; ffprobe stream index 3)", logs)

    def test_an_extraction_failure_falls_back_to_no_reference(self):
        self.probe_subtitle_streams.return_value = [{"index": 2, "codec_name": "subrip", "tags": {"language": "fr"}}]
        with mock.patch.object(video_subtitles, "extract_subtitle_track", side_effect=RuntimeError("ffmpeg broke")):
            report, logs = self.run_json()
        self.assertIs(report["reference"], False)
        self.assertIn("ffmpeg broke", logs)

    def test_a_probe_failure_falls_back_to_no_reference(self):
        self.probe_subtitle_streams.side_effect = RuntimeError("ffprobe could not run")
        report, logs = self.run_json()
        self.assertIs(report["reference"], False)
        self.assertIn("ffprobe could not run", logs)

    def test_an_untagged_track_is_skipped_without_a_crash(self):
        # ffprobe leaves out "tags" for an untagged track
        self.probe_subtitle_streams.return_value = [{"index": 2, "codec_name": "subrip"}]
        with mock.patch.object(video_subtitles, "extract_subtitle_track") as extract:
            report, _ = self.run_json()
        extract.assert_not_called()
        self.assertIs(report["reference"], False)

    def test_a_track_with_no_usable_stream_index_is_skipped(self):
        for stream in ({"codec_name": "subrip", "tags": {"language": "fr"}},
                       {"index": "2", "codec_name": "subrip", "tags": {"language": "fr"}}):
            with self.subTest(stream=stream):
                self.probe_subtitle_streams.return_value = [stream]
                with mock.patch.object(video_subtitles, "extract_subtitle_track") as extract:
                    report, logs = self.run_json()
                extract.assert_not_called()
                self.assertIs(report["reference"], False)
                self.assertIn("embedded track #1 (counting subtitle streams from 1; no ffprobe stream index) is not a usable text track (subrip)", logs)

    def test_an_embedded_track_in_another_language_is_not_used(self):
        self.probe_subtitle_streams.return_value = [{"index": 2, "codec_name": "subrip", "tags": {"language": "en"}}]
        with mock.patch.object(video_subtitles, "extract_subtitle_track") as extract:
            report, _ = self.run_json()
        extract.assert_not_called()
        self.assertIs(report["reference"], False)

    def test_an_unreadable_sidecar_is_a_warning_and_the_run_goes_on(self):
        write_srt(self.root / "ep.fr.srt", self.reference_cues(lambda n: f"api:parakeet clip{n}"))
        with mock.patch.object(video_subtitles, "read_source_subtitles", side_effect=OSError("denied")):
            report, logs = self.run_json()
        self.assertIs(report["reference"], False)
        self.assertIn("denied", logs)


LLM_KEY = "sk-fake-llm-key-for-tie-break-0123456789"  # "fake" marks it as a placeholder for the key scan
LLM_OPTIONS = {"llm_url": "http://chat:4000", "model": "judge", "api_key": LLM_KEY, "timeout": 30.0}


def engine_score(name, wer, failures=(), reference_wer=None):
    return video_subtitles.EngineScore(name, list(failures), [], 0.0, None, wer, reference_wer, 1.0)


def ranked(*scores):
    for rank, s in enumerate(scores, 1):
        s.rank = rank
    return list(scores)


def texts_for(names):
    return [r for name in names for r in clip_results(name, [f"{name} un", f"{name} deux", f"{name} trois"])]


def llm_reply(labels, order, reasons=None):
    """A reply ranking the engines in order (names), with the labels the request gave them."""
    label_of = {engine: label for label, engine in labels.items()}
    ranking = [label_of[name] for name in order]
    return {"ranking": ranking, "reasons": reasons or {label: f"reason {labels[label]}" for label in ranking}}


class TestLlmLabels(unittest.TestCase):
    def test_labels_are_shuffled_the_same_way_on_two_runs(self):
        names = ["a", "b", "c", "d", "e", "f"]
        first = video_subtitles.llm_labels(names, "ep.mkv")
        second = video_subtitles.llm_labels(list(names), "ep.mkv")
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["A", "B", "C", "D", "E", "F"])
        self.assertEqual(sorted(first.values()), names)

    def test_the_order_is_shuffled_and_depends_on_the_video_name(self):
        names = [f"engine{i}" for i in range(8)]
        orders = {tuple(video_subtitles.llm_labels(names, f"video{i}.mkv").values()) for i in range(5)}
        self.assertGreater(len(orders), 1)
        self.assertTrue(any(order != tuple(names) for order in orders))


class TestValidatedLlmRanking(unittest.TestCase):
    LABELS = ["A", "B", "C"]

    def check(self, reply):
        return video_subtitles.validated_llm_ranking(reply, self.LABELS)

    def test_a_valid_reply_gives_the_ranking_and_reasons(self):
        ranking, reasons = self.check({"ranking": ["B", "A", "C"],
                                       "reasons": {"A": " ok ", "B": "best\n  one", "C": "drops words"}})
        self.assertEqual(ranking, ["B", "A", "C"])
        self.assertEqual(reasons, {"A": "ok", "B": "best one", "C": "drops words"})

    def test_bad_replies_raise(self):
        reasons = {"A": "x", "B": "y", "C": "z"}
        for reply in (
            None,
            ["B", "A", "C"],
            {"reasons": reasons},
            {"ranking": "BAC", "reasons": reasons},
            {"ranking": ["B", "A"], "reasons": reasons},  # a missing label
            {"ranking": ["B", "A", "C", "D"], "reasons": reasons},  # an extra label
            {"ranking": ["B", "A", "A"], "reasons": reasons},  # a label twice
            {"ranking": ["B", "A", 3], "reasons": reasons},
            {"ranking": ["B", "A", ["C"]], "reasons": reasons},  # unhashable entries
            {"ranking": ["B", "A", {"C": 1}], "reasons": reasons},
            {"ranking": ["B", "A", "C"]},
            {"ranking": ["B", "A", "C"], "reasons": {"A": "x", "B": "y"}},
            {"ranking": ["B", "A", "C"], "reasons": {**reasons, "D": "w"}},
            {"ranking": ["B", "A", "C"], "reasons": {**reasons, "C": "  "}},
            {"ranking": ["B", "A", "C"], "reasons": {**reasons, "C": 1}},
        ):
            with self.subTest(reply=reply), self.assertRaises(video_subtitles.TranslationError):
                self.check(reply)


class TestApplyLlmRanking(unittest.TestCase):
    def order(self, scores, llm_order, use_reference=False):
        result = video_subtitles.apply_llm_ranking(scores, llm_order, {}, use_reference)
        self.assertEqual([s.rank for s in result], list(range(1, len(result) + 1)))
        return [s.engine for s in result]

    def test_two_engines_within_002_are_swapped_and_a_clearly_better_engine_stays_first(self):
        scores = ranked(engine_score("best", 0.10), engine_score("b", 0.20), engine_score("c", 0.21))
        self.assertEqual(self.order(scores, ["c", "b", "best"]), ["best", "c", "b"])

    def test_a_chain_is_a_group_of_two_and_a_group_of_one(self):
        # 0.00 / 0.015 / 0.03: the group anchored at 0.00 holds 0.015, not 0.03
        scores = ranked(engine_score("a", 0.0), engine_score("b", 0.015), engine_score("c", 0.03))
        self.assertEqual(self.order(scores, ["c", "b", "a"]), ["b", "a", "c"])

    def test_exactly_002_apart_is_a_near_tie(self):
        scores = ranked(engine_score("a", 0.10), engine_score("b", 0.12))
        self.assertEqual(self.order(scores, ["b", "a"]), ["b", "a"])

    def test_it_never_lifts_a_failing_engine(self):
        scores = ranked(engine_score("a", 0.10), engine_score("b", 0.11),
                        engine_score("loop", 0.0, failures=["loop"]))
        self.assertEqual(self.order(scores, ["loop", "b", "a"]), ["b", "a", "loop"])

    def test_engines_with_no_agreement_are_not_reordered(self):
        scores = ranked(engine_score("a", None), engine_score("b", None))
        self.assertEqual(self.order(scores, ["b", "a"]), ["a", "b"])

    def test_it_never_overrides_a_reference_ranking(self):
        scores = ranked(engine_score("a", 0.10, reference_wer=0.20), engine_score("b", 0.10, reference_wer=0.205))
        self.assertEqual(self.order(scores, ["b", "a"], use_reference=True), ["a", "b"])

    def test_reasons_are_attached_to_the_passing_engines(self):
        scores = ranked(engine_score("a", 0.1), engine_score("x", None, failures=["loop"]))
        result = video_subtitles.apply_llm_ranking(scores, ["a"], {"a": "reads well"}, False)
        self.assertEqual([s.reason for s in result], ["reads well", None])


class TestLlmTieBreak(unittest.TestCase):
    def setUp(self):
        self.scores = ranked(engine_score("best", 0.10), engine_score("b", 0.20), engine_score("c", 0.21),
                             engine_score("loop", 0.0, failures=["loop"]))
        self.transcriptions = texts_for(["best", "b", "c", "loop"])

    def tie_break(self, reply=None, side_effect=None, use_reference=False):
        sent = []

        def fake_request(**kwargs):
            sent.append(kwargs)
            if side_effect is not None:
                raise side_effect
            return reply(kwargs) if callable(reply) else reply

        with mock.patch.object(video_subtitles, "request_llm_json", side_effect=fake_request):
            result = video_subtitles.llm_tie_break(
                self.scores, self.transcriptions, 3, "fr", "ep.mkv", use_reference, LLM_OPTIONS
            )
        return result, sent

    def labels(self):
        return video_subtitles.llm_labels(["best", "b", "c"], "ep.mkv")

    def test_one_request_with_each_clips_text_from_each_passing_engine(self):
        labels = self.labels()
        result, sent = self.tie_break(reply=llm_reply(labels, ["c", "b", "best"]))
        self.assertEqual(len(sent), 1)
        self.assertEqual({k: sent[0][k] for k in LLM_OPTIONS}, LLM_OPTIONS)
        payload = sent[0]["payload"]
        self.assertEqual(payload["language"], "French")
        self.assertEqual([clip["clip"] for clip in payload["clips"]], [1, 2, 3])
        self.assertEqual(payload["clips"][1]["texts"], {label: f"{name} deux" for label, name in labels.items()})
        self.assertNotIn("loop", json.dumps(payload))  # a failing engine is not sent
        self.assertIn('"ranking"', sent[0]["system_prompt"])
        self.assertIn("French", sent[0]["system_prompt"])

    def test_a_valid_reply_swaps_two_engines_within_002_and_leaves_the_better_one_first(self):
        result, _ = self.tie_break(reply=llm_reply(self.labels(), ["c", "b", "best"]))
        self.assertEqual([s.engine for s in result], ["best", "c", "b", "loop"])
        self.assertEqual([s.rank for s in result], [1, 2, 3, 4])
        self.assertEqual([s.reason for s in result], ["reason best", "reason c", "reason b", None])

    def test_a_missing_or_an_extra_label_is_a_warning_and_keeps_the_order(self):
        labels = self.labels()
        good = llm_reply(labels, ["c", "b", "best"])
        for reply in ({**good, "ranking": good["ranking"][:2]}, {**good, "ranking": good["ranking"] + ["Z"]}):
            with self.subTest(reply=reply), self.assertLogs("video_subtitles", level="WARNING") as logs:
                result, _ = self.tie_break(reply=reply)
            self.assertEqual([s.engine for s in result], ["best", "b", "c", "loop"])
            self.assertEqual({s.reason for s in result}, {None})
            self.assertIn("recommend: LLM tie-break skipped", "\n".join(logs.output))

    def test_an_api_error_is_a_warning_with_the_key_redacted(self):
        error = video_subtitles.TranslationError(f"Chat API request failed [401]: bad key {LLM_KEY}")
        with self.assertLogs("video_subtitles", level="WARNING") as logs:
            result, _ = self.tie_break(side_effect=error)
        self.assertEqual([s.engine for s in result], ["best", "b", "c", "loop"])
        text = "\n".join(logs.output)
        self.assertIn("[401]", text)
        self.assertNotIn(LLM_KEY, text)

    def test_a_ranking_of_lists_is_a_warning_not_a_crash(self):
        reply = {"ranking": [["A"], ["B"], ["C"]], "reasons": {"A": "x", "B": "y", "C": "z"}}
        with self.assertLogs("video_subtitles", level="WARNING") as logs:
            result, _ = self.tie_break(reply=reply)
        self.assertEqual([s.engine for s in result], ["best", "b", "c", "loop"])
        self.assertIn("recommend: LLM tie-break skipped", "\n".join(logs.output))

    def test_a_timeout_is_a_warning(self):
        with self.assertLogs("video_subtitles", level="WARNING"):
            result, _ = self.tie_break(side_effect=video_subtitles.TranslationTimeout("timed out"))
        self.assertEqual([s.engine for s in result], ["best", "b", "c", "loop"])

    def test_with_a_reference_the_order_stays_and_reasons_are_added(self):
        self.scores = ranked(engine_score("best", 0.10, reference_wer=0.30), engine_score("b", 0.20, reference_wer=0.31),
                             engine_score("c", 0.21, reference_wer=0.311))
        result, _ = self.tie_break(reply=llm_reply(self.labels(), ["c", "b", "best"]), use_reference=True)
        self.assertEqual([s.engine for s in result], ["best", "b", "c"])
        self.assertEqual(result[2].reason, "reason c")

    def test_fewer_than_two_passing_engines_sends_no_request(self):
        self.scores = ranked(engine_score("best", None), engine_score("loop", 0.0, failures=["loop"]))
        with self.assertLogs("video_subtitles", level="INFO") as logs:
            result, sent = self.tie_break(reply={})
        self.assertEqual(sent, [])
        self.assertEqual([s.engine for s in result], ["best", "loop"])
        self.assertIn("fewer than 2 engines pass", "\n".join(logs.output))


class TestLlmTieBreakInMain(RecommendCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict("os.environ", {video_subtitles.OUTPUT_ENV: "human"})
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("VIDEO_SUBTITLES_LLM_URL", "VIDEO_SUBTITLES_LLM_MODEL", "VIDEO_SUBTITLES_LLM_API_KEY"):
            patcher = mock.patch.dict("os.environ")
            patcher.start()
            self.addCleanup(patcher.stop)
            os.environ.pop(name, None)

    def test_no_llm_flags_send_no_request(self):
        for extra in ([], ["--llm-url", "http://chat:4000"], ["--llm-model", "judge"]):
            with self.subTest(extra=extra), \
                    mock.patch.object(video_subtitles, "request_llm_json") as request, \
                    self.assertLogs("video_subtitles", level="INFO") as logs:
                code, _, err = run_main(["--recommend", str(self.video)] + extra)
            self.assertEqual(code, 0, err)
            request.assert_not_called()
            self.assertIn("recommend: no --llm-url and --llm-model; skipping the LLM tie-break",
                          "\n".join(logs.output))

    def test_the_request_goes_out_with_the_key_and_the_logs_have_none(self):
        posts = []

        def fake_post(url, **kwargs):
            posts.append((url, kwargs["json"], kwargs["headers"], kwargs["timeout"]))
            labels = {}
            for clip in json.loads(kwargs["json"]["messages"][1]["content"])["clips"]:
                for label, text in clip["texts"].items():
                    labels[label] = text.split()[0]
            reply = {"ranking": sorted(labels), "reasons": {label: f"{name} reads well" for label, name in labels.items()}}
            return mock.Mock(status_code=200, text="", json=lambda: {
                "choices": [{"message": {"content": json.dumps(reply)}}]})

        argv = ["--recommend", str(self.video), "--llm-url", "http://chat:4000", "--llm-model", "judge",
                "--llm-api-key", LLM_KEY, "--api-timeout", "42"]
        with mock.patch.object(video_subtitles.httpx, "post", side_effect=fake_post), \
                self.assertLogs("video_subtitles", level="DEBUG") as logs:
            code, out, err = run_main(argv)
        self.assertEqual(code, 0, err)
        self.assertEqual(len(posts), 1)
        url, body, headers, timeout = posts[0]
        self.assertEqual(url, "http://chat:4000/v1/chat/completions")
        self.assertEqual(headers, {"Authorization": f"Bearer {LLM_KEY}"})
        self.assertEqual(timeout, 42.0)
        self.assertEqual(body["model"], "judge")
        text = "\n".join(logs.output)
        self.assertNotIn(LLM_KEY, text + out + err)
        self.assertIn("recommend: asking judge to break near-ties among 3 engines", text)
        self.assertRegex(text, r"recommend: #1 \S+: passes, .*, LLM: \S+ reads well")


class TestEngineRuntimeLoadRelease(unittest.TestCase):
    def test_release_drops_the_engine_and_its_model(self):
        config = video_subtitles.parse_engines_config({"engines": ENGINES}, "test")
        runtime = video_subtitles.EngineRuntime(config)
        with mock.patch.object(video_subtitles, "load_whisper_model", return_value=(FakeModel("small"), "cpu", "int8")):
            loaded = runtime.load("small")
        self.assertIs(runtime.load("small"), loaded)  # cached until released
        runtime.current = loaded
        runtime.release("small")
        self.assertIsNone(loaded.model)
        self.assertEqual(runtime.cache, {})
        self.assertIsNone(runtime.current)
        runtime.release("small")  # releasing twice is harmless


class TestRecommendReport(RecommendCase):
    """The report: a table in a terminal, TOON off one, JSON with --json; no file written."""

    def run_output(self, argv, output="human"):
        env = {video_subtitles.OUTPUT_ENV: output} if output else {}
        with mock.patch.dict("os.environ", env):
            return run_main(["--recommend", str(self.video)] + argv)

    def run_json(self, argv=()):
        code, out, err = self.run_output(["--json"] + list(argv), output=None)
        return code, json.loads(out), err

    def table_rows(self, out):
        lines = out.splitlines()
        header = next(i for i, line in enumerate(lines) if line.startswith("rank"))
        rows = []
        for line in lines[header + 1:]:
            if not line.strip():
                break
            rows.append(line.split())
        return lines[header], rows

    def test_the_table_has_one_row_per_engine_in_rank_order(self):
        code, report, _ = self.run_json()
        self.assertEqual(code, 0)
        code, out, err = self.run_output([])
        self.assertEqual(code, 0, err)
        header, rows = self.table_rows(out)
        for column in ("rank", "engine", "model", "checks", "agreement WER", "reference WER",
                       "time per clip", "LLM reason"):
            self.assertIn(column, header)
        self.assertEqual(len(rows), 3)
        self.assertEqual([row[0] for row in rows], ["1", "2", "3"])
        self.assertEqual([row[1] for row in rows], [e["name"] for e in report["engines"]])
        models = {"small": "small", "large": "large-v3", "remote": "parakeet"}
        for row in rows:
            self.assertEqual(row[2], models[row[1]])
            self.assertEqual(row[3], "passes")
            self.assertRegex(row[4], r"^\d\.\d{3}$")
            self.assertEqual(row[5], "-")  # no reference
            self.assertEqual(row[-1], "-")  # no LLM reason

    def test_the_table_is_followed_by_the_clips_language_reference_and_copy_line(self):
        self.spoken_language.return_value = ("it", "--language")
        code, out, err = self.run_output(["--language", "it"])
        self.assertEqual(code, 0, err)
        lines = out.splitlines()
        self.assertEqual(sum(line.startswith("clip ") for line in lines), 3)
        self.assertRegex(out, r"clip 1: \d\d:\d\d:\d\d\.\d{3}-\d\d:\d\d:\d\d\.\d{3}")
        self.assertIn("spoken language: it (from --language)", out)
        self.assertIn("reference: none; ranked by agreement between the engines", out)
        self.assertRegex(lines[-1], r'^"it": \[\w+, \w+, \w+\]$')

    def test_the_copy_line_has_only_passing_engines_in_rank_order(self):
        self.failing["large-v3"] = RuntimeError("boom")
        code, out, err = self.run_output([])
        self.assertEqual(code, 0, err)
        _, rows = self.table_rows(out)
        self.assertEqual(rows[-1][1:4], ["large", "large-v3", "fails"])
        passing = [row[1] for row in rows if row[3] == "passes"]
        self.assertEqual(passing, [name for name in ("small", "remote") if name in passing])
        self.assertEqual(out.splitlines()[-1], f"\"fr\": [{', '.join(passing)}]")
        self.assertNotIn("large", out.splitlines()[-1])

    def test_an_unknown_language_gives_a_default_copy_line(self):
        self.spoken_language.return_value = (None, "unknown")
        code, out, err = self.run_output([])
        self.assertEqual(code, 0, err)
        self.assertIn("spoken language: unknown", out)
        self.assertRegex(out.splitlines()[-1], r"^default: \[\w+, \w+, \w+\]$")
        code, report, _ = self.run_json()
        self.assertIsNone(report["language"])
        self.assertEqual(report["language_source"], "unknown")
        self.assertTrue(report["copy_line"].startswith("default: ["))

    def test_the_norwegian_copy_line_works_when_pasted_into_engines_yaml(self):
        # YAML 1.1 reads an unquoted no as False, so the pasted line would never match a video
        self.spoken_language.return_value = ("no", "audio track")
        code, report, err = self.run_json()
        self.assertEqual(code, 0, err)
        names = [e["name"] for e in report["engines"]]
        self.assertEqual(report["copy_line"], f'"no": [{", ".join(names)}]')
        code, out, err = self.run_output([])
        self.assertEqual(code, 0, err)
        pasted = self.video.parent / "pasted.yaml"
        for line in (report["copy_line"], out.splitlines()[-1]):
            with self.subTest(line=line):
                engines = "".join(f"  {name}: {{type: local}}\n" for name in names)
                pasted.write_text(f"engines:\n{engines}languages:\n  {line}\n", encoding="utf-8")
                self.assertEqual(video_subtitles.load_engines_file(pasted).languages, {"no": names})

    def test_json_parses_and_has_the_documented_keys(self):
        code, report, err = self.run_json()
        self.assertEqual(code, 0, err)
        self.assertEqual(list(report), list(video_subtitles.RECOMMEND_JSON_KEYS))
        for engine in report["engines"]:
            self.assertEqual(list(engine), list(video_subtitles.RECOMMEND_JSON_KEYS["engines"]))
        self.assertEqual(report["version"], video_subtitles.RECOMMEND_JSON_VERSION)
        self.assertEqual(report["video"], str(self.video))
        self.assertEqual((report["language"], report["language_source"]), ("fr", "audio track"))
        self.assertIs(report["reference"], False)
        self.assertEqual(len(report["clips"]), 3)
        for clip in report["clips"]:
            self.assertEqual(list(clip), ["start", "end"])
            self.assertLess(clip["start"], clip["end"])
        self.assertEqual([e["rank"] for e in report["engines"]], [1, 2, 3])
        first = report["engines"][0]
        self.assertIs(first["passed"], True)
        self.assertEqual(first["checks"], "passes")
        self.assertIsInstance(first["agreement_wer"], float)
        self.assertIsNone(first["reference_wer"])
        self.assertIsInstance(first["seconds_per_clip"], float)
        self.assertIsNone(first["reason"])
        names = ", ".join(e["name"] for e in report["engines"])
        self.assertEqual(report["copy_line"], f'"fr": [{names}]')

    def test_the_documented_keys_are_one_constant(self):
        self.assertEqual(list(video_subtitles.RECOMMEND_JSON_KEYS), [
            "version", "video", "language", "language_source", "clips", "reference", "engines", "copy_line",
        ])
        self.assertEqual(list(video_subtitles.RECOMMEND_JSON_KEYS["engines"]), [
            "rank", "name", "model", "passed", "checks", "agreement_wer", "reference_wer",
            "seconds_per_clip", "reason",
        ])

    def test_json_stdout_holds_only_the_object_and_logs_go_to_stderr(self):
        with self.assertLogs("video_subtitles", level="INFO") as logs:
            code, out, err = self.run_output(["--json", "--verbose"], output=None)
        self.assertEqual(code, 0, err)
        json.loads(out)  # the whole of stdout is one object, though the run logged
        self.assertIn("recommend: #1", "\n".join(logs.output))
        self.assertNotIn("recommend:", out)

    def test_off_a_terminal_it_prints_toon_of_the_same_object(self):
        code, report, _ = self.run_json()
        with mock.patch.object(video_subtitles, "_stdout_is_terminal", return_value=False):
            code, out, err = self.run_output([], output=None)
        self.assertEqual(code, 0, err)
        self.assertNotIn("rank  engine", out)
        self.assertEqual(out.strip(), video_subtitles.encode_toon(report))

    def test_output_human_keeps_the_table_off_a_terminal(self):
        with mock.patch.object(video_subtitles, "_stdout_is_terminal", return_value=False):
            code, out, _ = self.run_output([], output="human")
        self.assertEqual(code, 0)
        self.assertIn("rank", out.splitlines()[0])

    def test_the_llm_reason_is_in_its_column(self):
        def fake_request(system_prompt, payload, **options):
            labels = sorted(payload["clips"][0]["texts"])
            return {"ranking": labels, "reasons": {label: f"reads well {label}" for label in labels}}

        with mock.patch.object(video_subtitles, "request_llm_json", side_effect=fake_request):
            code, out, err = self.run_output(["--llm-url", "http://chat:4000", "--llm-model", "judge"])
            self.assertEqual(code, 0, err)
            code, report, _ = self.run_json(["--llm-url", "http://chat:4000", "--llm-model", "judge"])
        _, rows = self.table_rows(out)
        for row in rows:
            self.assertEqual(row[-3:-1], ["reads", "well"])
        self.assertTrue(all(e["reason"].startswith("reads well") for e in report["engines"]))

    def test_no_file_is_written(self):
        before = sorted(p for p in self.root.rglob("*"))
        cwd = Path(tempfile.mkdtemp(dir=self.root))
        old = os.getcwd()
        os.chdir(cwd)
        self.addCleanup(os.chdir, old)
        for output, argv in (("human", []), (None, []), (None, ["--json"])):
            with self.subTest(output=output, argv=argv), \
                    mock.patch.object(video_subtitles, "_stdout_is_terminal", return_value=output == "human"):
                code, _, err = self.run_output(argv, output=output)
                self.assertEqual(code, 0, err)
                self.assertEqual(sorted(p for p in self.root.rglob("*") if p != cwd), before)
                self.assertEqual(list(cwd.iterdir()), [])
                self.assertEqual(self.temp_files(), [])

    def test_exit_1_when_no_engine_passes(self):
        for label in ("small", "large-v3", "api:parakeet"):
            self.failing[label] = RuntimeError("boom")
        with self.assertLogs("video_subtitles", level="ERROR") as logs:
            code, out, err = self.run_output([])
        self.assertEqual(code, 1)
        self.assertIn(f"no engine passed the checks on {self.video}", "\n".join(logs.output))
        _, rows = self.table_rows(out)
        self.assertEqual(len(rows), 3)
        self.assertFalse(any(line.startswith(("fr:", "default:")) for line in out.splitlines()))
        code, report, _ = self.run_json()
        self.assertEqual(code, 1)
        self.assertIsNone(report["copy_line"])
        self.assertFalse(any(e["passed"] for e in report["engines"]))

    def test_a_reference_ranking_shows_the_reference_wer_and_says_so(self):
        config = video_subtitles.parse_engines_config({"engines": ENGINES}, "test")
        scores = ranked(engine_score("large", 0.2, reference_wer=0.1), engine_score("small", 0.1, reference_wer=0.3))
        report = video_subtitles.recommend_report(
            self.video, "fr", "audio track", [SampleClip(pieces=[(60.0, 120.0)])], True, scores, config
        )
        self.assertIs(report["reference"], True)
        self.assertEqual([e["reference_wer"] for e in report["engines"]], [0.1, 0.3])
        lines = video_subtitles.recommend_report_lines(report)
        self.assertIn("reference: spoken-language subtitles; ranked by WER against them", lines)
        self.assertIn("clip 1: 00:01:00.000-00:02:00.000", lines)
        self.assertEqual(lines[-1], '"fr": [large, small]')

    def test_exit_0_when_one_engine_passes(self):
        for label in ("small", "large-v3"):
            self.failing[label] = RuntimeError("boom")
        code, out, err = self.run_output([])
        self.assertEqual(code, 0, err)
        self.assertEqual(out.splitlines()[-1], '"fr": [remote]')


if __name__ == "__main__":
    unittest.main()
