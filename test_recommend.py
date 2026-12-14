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
    RECOMMEND_REFUSED,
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
        }
        if any("--from-subs" in a.option_strings for a in video_subtitles.build_parser()._actions):
            cases["--from-subs"] = ["--from-subs", "auto"]
        for flag, extra in cases.items():
            with self.subTest(flag=flag):
                self.assert_usage_error(
                    ["--recommend", str(self.video), *extra], f"--recommend cannot be combined with {flag}"
                )

    def test_from_subs_is_on_the_refused_list(self):
        # Epic 09 T3 adds --from-subs; the refusal is in place for it
        self.assertIn("from_subs", RECOMMEND_REFUSED)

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


if __name__ == "__main__":
    unittest.main()
