"""
video_subtitles_service/tests/test_credentials.py - credentials and presets (epic 02 T3).

The key comes from the request headers only, the base URL from the presets
file only, and a planted key never leaves in a response, an error or a log.
"""

import json
import logging
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import video_subtitles_service.credentials as credentials
import video_subtitles_service.limits as limits
import video_subtitles_service.main as main
from video_subtitles_service.credentials import Credentials, require_credentials
from video_subtitles_service.limits import BODY_SIZE_CAP, DEMO_DURATION_CAP, LimitError, VISITOR_DURATION_CAP
from video_subtitles_service.tests.support import GATEWAY_URL

KEY = "sk-planted-FAKE-key-7f3a9c1e5b"
CODE = "sk-planted-FAKE-demo-code-42d8"
PLANTED = (KEY, CODE)

# Keys the server's own environment might hold; no model route may use them.
ENV_KEYS = [
    "VIDEO_SUBTITLES_API_KEY", "VIDEO_SUBTITLES_LLM_API_KEY",
    "OPENAI_API_KEY", "GROQ_API_KEY", "GROQ_DEMO_API_KEY", "LITELLM_MASTER_KEY",
]
ENV_KEY_VALUE = "sk-server-env-key-must-not-be-used"

# Routes that never call a model and so need no credentials.
PUBLIC_ROUTES = {"/healthz", "/v1/presets"}

PRESETS = json.loads(Path(credentials.PRESETS_PATH).read_text())


@pytest.fixture
def job_root(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    root.mkdir()
    monkeypatch.setenv(main.TMPDIR_ENV, str(root))
    return root


@pytest.fixture
def client(job_root):
    # raise_server_exceptions=True: an exception escaping the app would reach
    # the server's error log with its text, so it must fail the test.
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def fake_job(monkeypatch):
    """Skip ffprobe and ffmpeg; record the credentials the job is given."""
    seen = []
    monkeypatch.setattr(main, "probe_duration", lambda path: 1.0)
    monkeypatch.setattr(main, "prepare_wav", lambda stack, job_dir, path: path)

    def spy(job):
        seen.append(job)
        return {"duration": job.duration}

    monkeypatch.setattr(main, "run_job", spy)
    return seen


def visitor(preset="openai", key=KEY):
    return {"X-Model-Key": key, "X-Model-Preset": preset}


def post(client, headers, files=None, data=None):
    return client.post(
        "/v1/subtitles",
        files=files if files is not None else {"audio": ("a.mp3", b"abc", "audio/mpeg")},
        data=data,
        headers=headers,
    )


# ----------------------------------------------------------------------
# Resolving the headers
# ----------------------------------------------------------------------

@pytest.mark.parametrize("preset", ["openai", "groq"])
def test_visitor_key_resolves_to_the_preset(client, fake_job, preset):
    r = post(client, visitor(preset))
    assert r.status_code == 200, r.text
    creds = fake_job[0].credentials
    assert creds.kind == "model_key"
    assert creds.preset == preset
    assert creds.api_key == KEY
    assert creds.base_url == PRESETS[preset]["base_url"]
    assert creds.stt_model == PRESETS[preset]["stt_model"]
    assert creds.chat_model == PRESETS[preset]["chat_model"]
    assert creds.duration_cap == VISITOR_DURATION_CAP


def test_demo_code_resolves_to_the_gateway(client, fake_job):
    r = post(client, {"X-Demo-Code": CODE})
    assert r.status_code == 200, r.text
    creds = fake_job[0].credentials
    assert creds.kind == "demo_code"
    assert creds.preset == "demo"
    assert creds.api_key == CODE
    assert creds.base_url == GATEWAY_URL
    assert creds.stt_model == PRESETS["demo"]["stt_model"] == "demo-stt"
    assert creds.chat_model == PRESETS["demo"]["chat_model"]
    assert creds.duration_cap == DEMO_DURATION_CAP
    assert fake_job[0].duration_cap == DEMO_DURATION_CAP


def test_demo_code_ignores_a_preset_header(client, fake_job):
    r = post(client, {"X-Demo-Code": CODE, "X-Model-Preset": "groq"})
    assert r.status_code == 200, r.text
    assert fake_job[0].credentials.base_url == GATEWAY_URL


def test_unknown_preset_is_400(client, fake_job, job_root):
    r = post(client, visitor("mistral"))
    assert r.status_code == 400
    assert r.json()["error"] == "unknown_preset"
    assert "mistral" not in r.text  # the header value is never echoed
    assert fake_job == []
    assert list(job_root.iterdir()) == []  # refused before the upload was read


def test_demo_preset_needs_a_demo_code(client, fake_job):
    """A visitor key cannot be sent to the gateway by naming the demo preset."""
    r = post(client, visitor("demo"))
    assert r.status_code == 400
    assert r.json()["error"] == "unknown_preset"
    assert fake_job == []


def test_key_without_preset_is_400(client, fake_job):
    r = post(client, {"X-Model-Key": KEY})
    assert r.status_code == 400
    assert r.json()["error"] == "missing_preset"
    assert fake_job == []


def test_key_and_demo_code_together_is_400(client, fake_job):
    r = post(client, {"X-Demo-Code": CODE, **visitor()})
    assert r.status_code == 400
    assert r.json()["error"] == "ambiguous_credentials"
    assert fake_job == []


@pytest.mark.parametrize("headers", [{}, {"X-Model-Key": ""}, {"X-Demo-Code": "  "}, {"X-Model-Preset": "openai"}])
def test_no_credentials_is_401(client, fake_job, job_root, headers):
    r = post(client, headers)
    assert r.status_code == 401
    assert r.json()["error"] == "missing_credentials"
    assert fake_job == []
    assert list(job_root.iterdir()) == []


def test_demo_code_without_gateway_fails_closed(client, fake_job, monkeypatch):
    monkeypatch.delenv("DEMO_GATEWAY_URL")
    for name in ENV_KEYS:
        monkeypatch.setenv(name, ENV_KEY_VALUE)
    r = post(client, {"X-Demo-Code": CODE})
    assert r.status_code == 503
    assert r.json()["error"] == "demo_unavailable"
    assert fake_job == []


@pytest.mark.parametrize("url", [
    "not a URL",
    "https:///missing-host",
    "https://gateway.example:not-a-port/v1",
    "https://gateway.example:99999/v1",
    "http://gateway.example/v1",
    "http://8.8.8.8/v1",
    "http://134744072/v1",      # legacy numeric forms of 8.8.8.8: getaddrinfo resolves them
    "http://0x08080808/v1",
    "http://8.8.2056/v1",
    "http://010.0.0.1/v1",      # octal: 8.0.0.1, not 10.0.0.1
    "http://0xzz/v1",           # numeric form that cannot be decoded: not proof of a LAN host
    "http://99999999999/v1",
    "http://[::1",
])
def test_invalid_gateway_fails_closed_without_echoing_it(client, fake_job, monkeypatch, caplog, url):
    caplog.set_level(logging.WARNING)
    monkeypatch.setenv("DEMO_GATEWAY_URL", url)
    r = post(client, {"X-Demo-Code": CODE})
    assert r.status_code == 503
    assert r.json()["error"] == "demo_unavailable"
    assert fake_job == []
    warnings = [rec for rec in caplog.records if rec.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].getMessage() == credentials.INVALID_GATEWAY_URL_WARNING
    assert url not in caplog.text


def test_invalid_gateway_warning_names_the_rule():
    # The operator sees which URLs are accepted, not just that this one was not
    for part in ("https", "plain http", "LAN host", "private IP", "localhost", ".lan", ".local", ".internal"):
        assert part in credentials.INVALID_GATEWAY_URL_WARNING


@pytest.mark.parametrize("url", [
    "https://gateway.example/v1",
    "http://127.0.0.1:8000/v1",
    "http://nas.lan/v1",
    "http://2130706433/v1",     # legacy numeric forms of private addresses
    "http://0x7f000001/v1",
    "http://127.1:4000/v1",
    "http://192.168.258/v1",
    "http://0xa9fe0101/v1",
])
def test_valid_gateway_still_resolves(monkeypatch, caplog, url):
    caplog.set_level(logging.WARNING)
    monkeypatch.setenv("DEMO_GATEWAY_URL", url)
    assert credentials._gateway_url() == url
    assert caplog.records == []


def test_credentials_repr_hides_the_key():
    creds = Credentials(
        kind="model_key", preset="openai", base_url="https://x.test/v1", api_key=KEY,
        stt_model="s", chat_model="c",
    )
    assert KEY not in repr(creds) and KEY not in str(creds)


# ----------------------------------------------------------------------
# No base URL from the request
# ----------------------------------------------------------------------

URL_HEADERS = ["X-Model-Base-Url", "X-Base-Url", "X-Api-Url", "X-Model-Url", "X-Gateway-Url", "X-Demo-Gateway-Url"]
EVIL = "http://169.254.169.254/latest"


def test_no_base_url_header_or_field_is_used(client, fake_job):
    headers = {**visitor("groq"), **{h: EVIL for h in URL_HEADERS}}
    data = {"base_url": EVIL, "api_url": EVIL, "url": EVIL}
    r = post(client, headers, data=data)
    assert r.status_code == 200, r.text
    assert fake_job[0].credentials.base_url == PRESETS["groq"]["base_url"]

    r = post(client, {"X-Demo-Code": CODE, **{h: EVIL for h in URL_HEADERS}}, data=data)
    assert r.status_code == 200, r.text
    assert fake_job[1].credentials.base_url == GATEWAY_URL


@pytest.mark.parametrize("preset", [EVIL, "https://api.openai.com/v1", "openai/../groq", "OPENAI", " openai"])
def test_preset_header_is_an_id_never_a_url(client, fake_job, preset):
    r = post(client, visitor(preset))
    assert r.status_code == 400
    assert r.json()["error"] == "unknown_preset"
    assert fake_job == []


def test_dependency_takes_no_url_parameter():
    """The only inputs the dependency reads are the three credential headers."""
    route = next(r for r in main.app.routes if isinstance(r, APIRoute) and r.path == "/v1/subtitles")
    dep = next(d for d in route.dependant.dependencies if d.call is require_credentials)
    names = sorted(p.alias for p in dep.header_params)
    assert names == ["x-demo-code", "x-model-key", "x-model-preset"]
    assert not dep.query_params and not dep.body_params and not dep.cookie_params


def test_presets_file_has_public_https_urls_only():
    assert set(PRESETS) == {"demo", "openai", "groq"}
    for pid, p in PRESETS.items():
        assert {"label", "credential", "stt_model", "chat_model"} <= set(p), pid
        if pid == "demo":
            assert p["credential"] == "demo_code"
            assert "base_url" not in p  # the gateway URL comes from DEMO_GATEWAY_URL
        else:
            assert p["credential"] == "model_key"
            assert p["base_url"].startswith("https://"), pid


def test_bad_presets_file_is_refused(tmp_path):
    bad = [
        {"openai": {"label": "x", "credential": "model_key", "base_url": "http://api.test/v1",
                    "stt_model": "s", "chat_model": "c"}},
        {"openai": {"label": "x", "credential": "model_key", "stt_model": "s", "chat_model": "c"}},
        {"x": {"label": "x", "credential": "other", "base_url": "https://a.test", "stt_model": "s",
               "chat_model": "c"}},
        {"demo": {"label": "x", "credential": "demo_code", "base_url": "https://a.test",
                  "stt_model": "s", "chat_model": "c"}},
        {"openai": {"label": "x", "credential": "model_key", "base_url": "https://a.test"}},
    ]
    for i, presets in enumerate(bad):
        path = tmp_path / f"bad{i}.json"
        path.write_text(json.dumps(presets))
        with pytest.raises(ValueError):
            credentials.load_presets(path)
    assert set(credentials.load_presets(credentials.PRESETS_PATH)) == {"demo", "openai", "groq"}


# ----------------------------------------------------------------------
# No LAN address in presets (epic 04 T2)
# ----------------------------------------------------------------------

LAN_URLS = [
    "https://127.0.0.1/v1",
    "https://10.0.0.5/v1",
    "https://192.168.1.2/v1",
    "https://169.254.1.1/v1",
    "https://[::1]/v1",
    "https://nas.lan/v1",
    "https://host.local/v1",
    "https://x.internal/v1",
    "https://localhost/v1",
    "https://172.16.0.1/v1",
    "https://0.0.0.0/v1",
    "https://[fd00::1]/v1",            # IPv6 unique-local
    "https://[fe80::1]/v1",            # IPv6 link-local
    "https://[::ffff:127.0.0.1]/v1",   # IPv4-mapped loopback
    "https://NAS.LAN/v1",              # host names are case-insensitive
    "https://nas.lan./v1",             # trailing dot is the same host
    "https://sub.host.internal/v1",
    "https://2130706433/v1",           # legacy numeric forms of 127.0.0.1
    "https://127.1/v1",
    "https://0x7f000001/v1",
    "https://134744072/v1",            # legacy numeric forms stay refused, public or undecodable too
    "https://0x08080808/v1",
    "https://8.8.2056/v1",
    "https://0xzz/v1",
    "https:///v1",                     # no host at all: fail closed
    "https://user@nas.lan:8443/v1",    # userinfo and port do not hide the host
]


@pytest.mark.parametrize("url", LAN_URLS)
def test_lan_base_url_is_refused(tmp_path, url):
    presets = {"x": {"label": "x", "credential": "model_key", "base_url": url,
                     "stt_model": "s", "chat_model": "c"}}
    path = tmp_path / "lan.json"
    path.write_text(json.dumps(presets))
    with pytest.raises(ValueError) as info:
        credentials.load_presets(path)
    assert url not in str(info.value)  # fixed wording, no echo of the file's URL


PUBLIC_URLS = [
    "https://api.openai.com/v1",
    "https://api.groq.com/openai/v1",
    "https://8.8.8.8/v1",                  # public IP literals stay allowed
    "https://[2606:4700:4700::1111]/v1",   # public IPv6
    "https://123.com/v1",                  # a numeric label is not a numeric host
    "https://provider.example/v1",
]


@pytest.mark.parametrize("url", PUBLIC_URLS)
def test_public_base_url_still_loads(tmp_path, url):
    presets = {"x": {"label": "x", "credential": "model_key", "base_url": url,
                     "stt_model": "s", "chat_model": "c"}}
    path = tmp_path / "public.json"
    path.write_text(json.dumps(presets))
    loaded = credentials.load_presets(path)
    assert loaded["x"].base_url == url


def test_shipped_presets_still_load():
    loaded = credentials.load_presets(credentials.PRESETS_PATH)
    assert set(loaded) == {"demo", "openai", "groq"}
    assert loaded["openai"].base_url == "https://api.openai.com/v1"
    assert loaded["groq"].base_url == "https://api.groq.com/openai/v1"


# ----------------------------------------------------------------------
# GET /v1/presets
# ----------------------------------------------------------------------

def test_presets_route_lists_ids_without_urls_or_keys(client, monkeypatch):
    for name in ENV_KEYS:
        monkeypatch.setenv(name, ENV_KEY_VALUE)
    r = client.get("/v1/presets")
    assert r.status_code == 200
    body = r.json()
    assert [p["id"] for p in body["presets"]] == ["demo", "openai", "groq"]
    for p in body["presets"]:
        assert set(p) == {"id", "label", "credential", "stt_model", "chat_model"}
    text = r.text.lower()
    assert "http" not in text and "url" not in text and "gateway.test" not in text
    assert ENV_KEY_VALUE not in r.text


# ----------------------------------------------------------------------
# No model route runs on the server's own env key
# ----------------------------------------------------------------------

def _calls(dependant):
    for dep in dependant.dependencies:
        yield dep.call
        yield from _calls(dep)


def unguarded_model_routes(app):
    """Every API route outside PUBLIC_ROUTES that does not depend on require_credentials."""
    return [
        r.path for r in app.routes
        if isinstance(r, APIRoute) and r.path not in PUBLIC_ROUTES
        and require_credentials not in set(_calls(r.dependant))
    ]


def test_route_walk_catches_an_unguarded_route():
    """The walker itself, both ways: it flags a route without the dependency."""
    from fastapi import Depends

    bad = FastAPI()

    @bad.post("/v1/subtitles")
    async def guarded(creds: Credentials = Depends(require_credentials)):
        return {}

    @bad.get("/healthz")
    async def health():
        return {}

    assert unguarded_model_routes(bad) == []

    @bad.post("/v1/translate")
    async def on_env_key():
        return {}

    assert unguarded_model_routes(bad) == ["/v1/translate"]


def test_every_model_route_needs_request_credentials(client, fake_job, job_root, monkeypatch):
    for name in ENV_KEYS:
        monkeypatch.setenv(name, ENV_KEY_VALUE)
    api_routes = [r for r in main.app.routes if isinstance(r, APIRoute)]
    model_routes = [r for r in api_routes if r.path not in PUBLIC_ROUTES]
    assert "/v1/subtitles" in [r.path for r in model_routes]
    assert unguarded_model_routes(main.app) == []
    for route in model_routes:
        for method in route.methods:
            r = client.request(method, route.path, files={"audio": ("a.mp3", b"abc")})
            assert r.status_code == 401, (method, route.path, r.text)
            assert r.json()["error"] == "missing_credentials"
            assert ENV_KEY_VALUE not in r.text
    assert fake_job == []
    assert list(job_root.iterdir()) == []


def test_dependency_ignores_env_keys(monkeypatch):
    for name in ENV_KEYS:
        monkeypatch.setenv(name, ENV_KEY_VALUE)
    with pytest.raises(LimitError) as info:
        require_credentials(x_demo_code=None, x_model_key=None, x_model_preset="openai")
    assert info.value.status == 401
    creds = require_credentials(x_demo_code=None, x_model_key=KEY, x_model_preset="openai")
    assert creds.api_key == KEY


# ----------------------------------------------------------------------
# A planted key never leaves: responses, error bodies, logs
# ----------------------------------------------------------------------

def _boom(job):
    raise RuntimeError(f"upstream said: invalid key {job.credentials.api_key}")


LEAK_CASES = {
    # name: (headers, run_job override or None, body override or None, expected status)
    "success_visitor": (visitor("openai"), None, None, 200),
    "success_groq": (visitor("groq"), None, None, 200),
    "success_demo": ({"X-Demo-Code": CODE}, None, None, 200),
    "unknown_preset": (visitor("nope"), None, None, 400),
    "key_as_preset": (visitor(preset=KEY), None, None, 400),
    "missing_preset": ({"X-Model-Key": KEY}, None, None, 400),
    "ambiguous": ({"X-Demo-Code": CODE, **visitor()}, None, None, 400),
    "demo_unavailable": ({"X-Demo-Code": CODE}, None, None, 503),
    "not_multipart": (visitor(), None, "json", 400),
    "missing_audio": (visitor(), None, "no_audio", 422),
    "too_large": (visitor(), None, "too_large", 413),
    "too_long_demo": ({"X-Demo-Code": CODE}, None, "long", 422),
    "unreadable": (visitor(), None, "unreadable", 422),
    "job_raises": (visitor(), _boom, None, 500),
    "job_raises_demo": ({"X-Demo-Code": CODE}, _boom, None, 500),
}


@pytest.mark.parametrize("case", sorted(LEAK_CASES))
def test_planted_key_never_leaves(case, client, fake_job, job_root, monkeypatch, caplog, capfd):
    headers, run, body, expected = LEAK_CASES[case]
    caplog.set_level(logging.DEBUG)
    if case == "demo_unavailable":
        monkeypatch.delenv("DEMO_GATEWAY_URL")
    if run is not None:
        monkeypatch.setattr(main, "run_job", run)
    if body == "long":
        monkeypatch.setattr(main, "probe_duration", lambda path: DEMO_DURATION_CAP + 1)
    if body == "unreadable":
        def unreadable(path):
            raise limits.audio_unreadable()
        monkeypatch.setattr(main, "probe_duration", unreadable)

    if body == "json":
        r = client.post("/v1/subtitles", content=b"{}", headers={**headers, "content-type": "application/json"})
    elif body == "no_audio":
        r = client.post("/v1/subtitles", files={"other": ("x", b"x")}, headers=headers)
    elif body == "too_large":
        r = client.post("/v1/subtitles", content=b"x" * (BODY_SIZE_CAP + 1),
                        headers={**headers, "content-type": "multipart/form-data; boundary=x"})
    else:
        r = post(client, headers)

    assert r.status_code == expected, r.text
    if expected == 200 and run is None:
        assert fake_job[-1].credentials.api_key in PLANTED  # the key did reach the job
    out = capfd.readouterr()
    for secret in PLANTED:
        assert secret not in r.text
        assert all(secret not in v for v in r.headers.values())
        assert secret not in caplog.text
        assert all(secret not in str(rec.args) for rec in caplog.records)
        assert secret not in out.out and secret not in out.err
    assert list(job_root.iterdir()) == []


def test_unexpected_error_is_logged_with_fixed_wording_only(client, fake_job, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(main, "run_job", _boom)
    r = post(client, visitor())
    assert r.status_code == 500
    assert r.json() == {"error": "internal_error", "message": main.GENERIC_ERROR}
    errors = [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert errors, "the failure is still logged"
    for rec in errors:
        assert rec.exc_info is None  # a traceback would carry the exception text
        assert KEY not in rec.getMessage()
        assert "upstream said" not in rec.getMessage()


def test_validation_errors_never_echo_the_input():
    """FastAPI's default 422 body repeats the input; ours is fixed wording."""
    import asyncio

    from fastapi.exceptions import RequestValidationError

    exc = RequestValidationError([{"loc": ["header", "x-model-key"], "msg": "bad", "input": KEY}])
    r = asyncio.run(main.validation_error_handler(None, exc))
    assert r.status_code == 400
    assert KEY not in r.body.decode()
    assert json.loads(r.body)["error"] == "bad_request"


def test_catch_all_after_the_response_started(caplog):
    """An error mid-response is stopped and logged; no second response is sent."""
    import asyncio

    caplog.set_level(logging.DEBUG)
    sent = []

    async def half(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError(f"stream broke {KEY}")

    async def receive():  # pragma: no cover - never read
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(main.CatchAllMiddleware(half)({"type": "http", "method": "GET", "path": "/x"}, receive, send))
    assert [m["type"] for m in sent] == ["http.response.start"]
    assert "unexpected RuntimeError in GET /x" in caplog.text
    assert KEY not in caplog.text


def test_catch_all_send_failure_cannot_leak_key_text(caplog, capfd):
    """A broken send cannot carry either exception's secret into a server traceback."""
    import asyncio

    caplog.set_level(logging.DEBUG)

    async def broken_app(scope, receive, send):
        raise RuntimeError(f"upstream rejected {KEY}")

    async def broken_send(message):
        raise RuntimeError(f"send failed for {KEY}")

    async def receive():  # pragma: no cover - never read
        return {"type": "http.request", "body": b"", "more_body": False}

    asyncio.run(main.CatchAllMiddleware(broken_app)(
        {"type": "http", "method": "GET", "path": "/x"}, receive, broken_send,
    ))
    out = capfd.readouterr()
    assert "unexpected RuntimeError in GET /x" in caplog.text
    assert KEY not in caplog.text
    assert KEY not in out.out and KEY not in out.err
