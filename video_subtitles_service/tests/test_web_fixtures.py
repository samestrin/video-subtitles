"""
video_subtitles_service/tests/test_web_fixtures.py - the web tests' recorded responses still match the API (epic 03 T1).

The browser tests answer the page's requests from web/tests/fixtures/subtitles/,
listed in its manifest.json. A fixture that drifts from what the service really
answers would let the web tests pass against an API that no longer exists, so
each one is checked here against the service's own models and wording:

- every fixture file is listed in the manifest, and every listed file exists;
- a `subtitles` fixture validates as SubtitlesResponse with no unknown keys,
  carries the seven stages in order, and its srt/vtt are what the service
  renders from its cues;
- an `error` fixture validates as ErrorResponse, uses the service's wording for
  its code and a status the route declares;
- a `presets` fixture equals what GET /v1/presets answers.

check_fixtures takes the directory so the tests can plant bad copies.
"""

import json
import re
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

import video_subtitles_service.main as main
from video_subtitles_service.credentials import public_presets
from video_subtitles_service.errors import ERROR_MESSAGES
from video_subtitles_service.schemas import STAGE_IDS, ErrorResponse, SubtitlesResponse
from video_subtitles_service.tests.fake_stt import FakeSTT
from video_subtitles_service.tests import test_subtitles
from video_subtitles import SubtitleCue, render_srt, render_vtt

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "web" / "tests" / "fixtures" / "subtitles"
MANIFEST = "manifest.json"

# The statuses POST /v1/subtitles declares for an ErrorResponse (video_subtitles_service/main.py).
ERROR_STATUSES = {400, 401, 413, 422, 500, 502, 503, 504}
KINDS = {"subtitles", "error", "presets"}


def unknown_keys(model, data, path="$"):
    """Keys in ``data`` that ``model`` does not declare, at any depth."""
    if not isinstance(data, dict):
        return []
    found = [f"{path}.{key}" for key in data if key not in model.model_fields]
    for name, field in model.model_fields.items():
        value = data.get(name)
        inner = field.annotation
        # Optional[X] and List[X]: look through to X.
        for arg in getattr(inner, "__args__", ()) or ():
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                inner = arg
        if not (isinstance(inner, type) and issubclass(inner, BaseModel)):
            continue
        items = value if isinstance(value, list) else [value]
        for i, item in enumerate(items):
            sub = f"{path}.{name}[{i}]" if isinstance(value, list) else f"{path}.{name}"
            found.extend(unknown_keys(inner, item, sub))
    return found


def rendered(cues):
    objs = [SubtitleCue(i + 1, c["start"], c["end"], c["text"].split("\n")) for i, c in enumerate(cues)]
    return render_srt(objs), render_vtt(objs)


def wording_matches(code, message):
    template = ERROR_MESSAGES.get(code)
    if template is None:
        return False
    # Cap messages carry numbers in their {placeholders}.
    pattern = "".join(
        r"\S+" if part.startswith("{") else re.escape(part)
        for part in re.split(r"(\{\w+\})", template)
    )
    return re.fullmatch(pattern, message) is not None


def check_subtitles(body):
    try:
        SubtitlesResponse.model_validate(body)
    except ValidationError as exc:
        return [f"not a SubtitlesResponse: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}"]
    problems = [f"unknown key {key}" for key in unknown_keys(SubtitlesResponse, body)]
    ids = [stage["id"] for stage in body["stages"]]
    if ids != list(STAGE_IDS):
        problems.append(f"stages are {ids}, the service sends {list(STAGE_IDS)}")
    srt, vtt = rendered(body["cues"])
    if body["srt"] != srt or body["vtt"] != vtt:
        problems.append("srt/vtt are not what the service renders from cues")
    translation = body.get("translation")
    if translation is not None:
        srt, vtt = rendered(translation["cues"])
        if body.get("translated_srt") != srt or body.get("translated_vtt") != vtt:
            problems.append("translated_srt/translated_vtt are not what the service renders from translation.cues")
    elif body.get("translated_srt") is not None or body.get("translated_vtt") is not None:
        problems.append("translated_srt/translated_vtt without a translation")
    return problems


def check_error(body, status):
    try:
        ErrorResponse.model_validate(body)
    except ValidationError as exc:
        return [f"not an ErrorResponse: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}"]
    problems = [f"unknown key {key}" for key in unknown_keys(ErrorResponse, body)]
    if not wording_matches(body["error"], body["message"]):
        problems.append(f"message is not the service's wording for {body['error']}")
    if status not in ERROR_STATUSES:
        problems.append(f"status {status} is not one POST /v1/subtitles declares")
    return problems


def check_fixtures(directory):
    """Return a list of problems with the fixtures in ``directory`` (empty = OK)."""
    directory = Path(directory)
    manifest_path = directory / MANIFEST
    if not manifest_path.is_file():
        return [f"{MANIFEST} is missing"]
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["fixtures"]
    listed = [entry["file"] for entry in entries]
    problems = []
    on_disk = sorted(p.name for p in directory.iterdir() if p.is_file() and p.name != MANIFEST)
    problems += [f"{name}: not listed in {MANIFEST}" for name in on_disk if name not in listed]
    problems += [f"{name}: listed twice in {MANIFEST}" for name in set(listed) if listed.count(name) > 1]
    for entry in entries:
        name, kind, status = entry["file"], entry.get("kind"), entry.get("status")
        path = directory / name
        if not path.is_file():
            problems.append(f"{name}: listed in {MANIFEST} but missing")
            continue
        if kind not in KINDS:
            problems.append(f"{name}: unknown kind {kind!r}")
            continue
        body = json.loads(path.read_text(encoding="utf-8"))
        if kind == "subtitles":
            found = check_subtitles(body) + ([] if status == 200 else [f"status {status}, expected 200"])
        elif kind == "error":
            found = check_error(body, status)
        else:
            found = ([] if body == {"presets": public_presets()} else ["not what GET /v1/presets answers"])
            found += [] if status == 200 else [f"status {status}, expected 200"]
        problems += [f"{name}: {problem}" for problem in found]
    return problems


@pytest.fixture
def copy(tmp_path):
    target = tmp_path / "subtitles"
    shutil.copytree(FIXTURE_DIR, target)
    return target


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def entries(directory, kind):
    return [e for e in load(directory / MANIFEST)["fixtures"] if e["kind"] == kind]


def test_committed_fixtures_match_the_api():
    assert check_fixtures(FIXTURE_DIR) == []


@pytest.fixture
def service_answer(tmp_path, monkeypatch):
    """POST /v1/subtitles for real, against the fake STT, set up as in test_subtitles.py."""
    root = tmp_path / "jobs"
    root.mkdir()
    monkeypatch.setenv(main.TMPDIR_ENV, str(root))
    monkeypatch.setattr(main, "probe_duration", lambda path: 2.0)
    monkeypatch.setattr(main, "prepare_wav",
                        lambda stack, job_dir, path: test_subtitles.write_silence(job_dir / "voice.wav"))
    audio = test_subtitles.write_silence(tmp_path / "clip.wav")

    with TestClient(main.app) as client:
        def answer(headers=test_subtitles.DEMO):
            with FakeSTT(test_subtitles.STT_REPLY) as fake:
                test_subtitles.use(monkeypatch, fake)
                return test_subtitles.post(client, audio, headers=headers)
        yield answer


def test_a_real_service_answer_passes(service_answer):
    # Known good: what the route really sends must never be flagged.
    r = service_answer()
    assert r.status_code == 200, r.text
    assert check_subtitles(r.json()) == []


def test_a_real_service_error_passes(service_answer):
    r = service_answer(headers={})
    assert r.status_code == 401
    assert check_error(r.json(), r.status_code) == []


def test_every_kind_has_a_fixture():
    kinds = {e["kind"] for e in load(FIXTURE_DIR / MANIFEST)["fixtures"]}
    assert kinds == KINDS
    # One answer with a translation and one where it failed, for the player's switch.
    bodies = [load(FIXTURE_DIR / e["file"]) for e in entries(FIXTURE_DIR, "subtitles")]
    assert any(b.get("translation") for b in bodies)
    assert any(b.get("translation_error") for b in bodies)


def test_fixture_missing_from_the_manifest_fails(copy):
    shutil.copy(copy / entries(copy, "subtitles")[0]["file"], copy / "unlisted.json")
    assert check_fixtures(copy) == [f"unlisted.json: not listed in {MANIFEST}"]


def test_listed_fixture_missing_on_disk_fails(copy):
    name = entries(copy, "error")[0]["file"]
    (copy / name).unlink()
    assert check_fixtures(copy) == [f"{name}: listed in {MANIFEST} but missing"]


def test_missing_manifest_fails(copy):
    (copy / MANIFEST).unlink()
    assert check_fixtures(copy) == [f"{MANIFEST} is missing"]


def test_duplicate_manifest_entry_fails(copy):
    manifest = load(copy / MANIFEST)
    manifest["fixtures"].append(dict(manifest["fixtures"][0]))
    save(copy / MANIFEST, manifest)
    assert check_fixtures(copy) == [f"{manifest['fixtures'][0]['file']}: listed twice in {MANIFEST}"]


def plant(copy, kind, change):
    name = entries(copy, kind)[0]["file"]
    body = load(copy / name)
    change(body)
    save(copy / name, body)
    problems = check_fixtures(copy)
    assert problems and all(p.startswith(f"{name}: ") for p in problems), problems
    return problems


def test_stale_field_name_fails(copy):
    # An old field name: the service renamed or dropped it, the fixture kept it.
    def rename(body):
        body["subtitles_srt"] = body.pop("srt")
    plant(copy, "subtitles", rename)


def test_unknown_extra_key_fails(copy):
    def extra(body):
        body["cues"][0]["speaker"] = "A"
    problems = plant(copy, "subtitles", extra)
    assert any("$.cues[0].speaker" in p for p in problems)


def test_stage_out_of_order_fails(copy):
    def swap(body):
        body["stages"][0], body["stages"][1] = body["stages"][1], body["stages"][0]
    plant(copy, "subtitles", swap)


def test_stage_with_unknown_id_fails(copy):
    def rename(body):
        body["stages"][-1]["id"] = "wrapped"
    plant(copy, "subtitles", rename)


def test_srt_that_does_not_match_the_cues_fails(copy):
    def edit(body):
        body["cues"][0]["text"] = "Something else"
    assert plant(copy, "subtitles", edit) == [
        f"{entries(copy, 'subtitles')[0]['file']}: srt/vtt are not what the service renders from cues"
    ]


def test_translated_vtt_that_does_not_match_fails(copy):
    name = next(e["file"] for e in entries(copy, "subtitles") if load(copy / e["file"]).get("translation"))
    body = load(copy / name)
    body["translation"]["cues"][0]["end"] += 1
    save(copy / name, body)
    assert check_fixtures(copy) == [
        f"{name}: translated_srt/translated_vtt are not what the service renders from translation.cues"
    ]


def test_translated_text_without_translation_fails(copy):
    name = next(e["file"] for e in entries(copy, "subtitles") if load(copy / e["file"]).get("translation"))
    body = load(copy / name)
    body["translation"] = None
    save(copy / name, body)
    assert check_fixtures(copy) == [f"{name}: translated_srt/translated_vtt without a translation"]


def test_stale_error_code_fails(copy):
    def stale(body):
        body["error"] = "key_rejected"
    plant(copy, "error", stale)


def test_reworded_error_message_fails(copy):
    def reword(body):
        body["message"] = "Nope."
    plant(copy, "error", reword)


def test_undeclared_error_status_fails(copy):
    manifest = load(copy / MANIFEST)
    entry = next(e for e in manifest["fixtures"] if e["kind"] == "error")
    entry["status"] = 418
    save(copy / MANIFEST, manifest)
    assert check_fixtures(copy) == [f"{entry['file']}: status 418 is not one POST /v1/subtitles declares"]


def test_stale_presets_fail(copy):
    def drop(body):
        body["presets"].pop()
    plant(copy, "presets", drop)


def test_unknown_kind_fails(copy):
    manifest = load(copy / MANIFEST)
    manifest["fixtures"][0]["kind"] = "transcript"
    save(copy / MANIFEST, manifest)
    assert check_fixtures(copy) == [f"{manifest['fixtures'][0]['file']}: unknown kind 'transcript'"]


def test_capped_error_message_matches_with_numbers():
    assert wording_matches("audio_too_long", ERROR_MESSAGES["audio_too_long"].format(seconds=180))
    assert not wording_matches("audio_too_long", "The audio is too long.")
    assert not wording_matches("not_a_code", "anything")
