"""
video_subtitles_service/credentials.py - per-request credentials for every model route.

A model route never runs on a key from the server's environment. It depends on
`require_credentials`, which reads two ways in, from the headers only:

- X-Demo-Code: the gateway's virtual key, sent to DEMO_GATEWAY_URL with the
  `demo` preset's models. A missing or invalid gateway URL means demo codes are refused.
- X-Model-Key plus X-Model-Preset: the visitor's own key, sent to the base URL
  of that preset in presets.json. The preset is an id, never a URL, so the
  request cannot choose where the key (or the audio) goes.

The key is kept out of repr(), and no error message repeats a header value.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlsplit

from fastapi import Header

from video_subtitles_service.errors import ERROR_MESSAGES
from video_subtitles_service.limits import LimitError, duration_cap_for

PRESETS_PATH = Path(__file__).with_name("presets.json")
GATEWAY_ENV = "DEMO_GATEWAY_URL"
INVALID_GATEWAY_URL_WARNING = (
    "DEMO_GATEWAY_URL is invalid; demo codes are unavailable. It must be an https URL, or plain http "
    "only for a LAN host (a private IP, localhost, or a name ending .lan, .local, .internal or .localhost)"
)
DEMO_PRESET = "demo"
DEMO_CODE = "demo_code"
MODEL_KEY = "model_key"
GATEWAY_ERROR_PREFIXES = (
    "remote whisper api request failed [",
    "chat api request failed [",
)
log = logging.getLogger("video_subtitles.service")

DEMO_CODE_ERROR_MARKERS = (
    "budget has been exceeded",
    "budget_exceeded",
    "expired key",
    "key has expired",
    "invalid key",
    "invalid api key",
    "key is invalid",
    "api key not found",
    "token_not_found_in_db",
)


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    credential: str  # DEMO_CODE or MODEL_KEY
    stt_model: str
    chat_model: str
    base_url: Optional[str] = None  # None for the demo preset: the URL comes from GATEWAY_ENV

    def public(self) -> Dict[str, str]:
        """What GET /v1/presets shows: no URL."""
        return {"id": self.id, "label": self.label, "credential": self.credential,
                "stt_model": self.stt_model, "chat_model": self.chat_model}


@dataclass(frozen=True)
class Credentials:
    """Where a request's model calls go, and the key they carry."""

    kind: str  # DEMO_CODE or MODEL_KEY
    preset: str
    base_url: str
    api_key: str = field(repr=False)
    stt_model: str = ""
    chat_model: str = ""

    @property
    def duration_cap(self) -> float:
        return duration_cap_for(self.kind)


def _is_legacy_numeric_host(host: Optional[str]) -> bool:
    """True for a numeric host that is not an IP literal: `2130706433`, `0x7f000001`, `127.1`.

    getaddrinfo resolves these to an IPv4 address even though they are not dotted-quad literals.
    """
    host = (host or "").rstrip(".").lower()
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return all(p.isdigit() or p.startswith("0x") for p in host.split("."))
    return False


def _is_lan_host(host: Optional[str]) -> bool:
    """True for a host that only resolves inside a private network.

    Loopback, private and link-local IP addresses, `localhost`, and names ending
    `.lan`, `.local` or `.internal`. Host names are case-insensitive and a
    trailing dot names the same host. A legacy numeric form counts as the
    address it resolves to; one that cannot be decoded is not a LAN host.
    """
    host = (host or "").rstrip(".").lower()
    if not host:
        return True
    if host == "localhost" or host.endswith((".lan", ".local", ".internal", ".localhost")):
        return True
    try:
        if _is_legacy_numeric_host(host):
            addr = ipaddress.ip_address(socket.inet_aton(host))
        else:
            addr = ipaddress.ip_address(host)
    except (ValueError, OSError):
        return False
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    return addr.is_loopback or addr.is_private or addr.is_link_local


def load_presets(path: Path = PRESETS_PATH) -> Dict[str, Preset]:
    """Read and check the presets file; a bad file stops the service at import."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    presets: Dict[str, Preset] = {}
    for pid, entry in raw.items():
        missing = {"label", "credential", "stt_model", "chat_model"} - set(entry)
        if missing:
            raise ValueError(f"preset {pid!r} is missing {sorted(missing)}")
        credential = entry["credential"]
        base_url = entry.get("base_url")
        if credential == DEMO_CODE:
            if pid != DEMO_PRESET or base_url is not None:
                raise ValueError(f"preset {pid!r}: only {DEMO_PRESET!r} takes a demo code, with no base_url")
        elif credential == MODEL_KEY:
            if not isinstance(base_url, str) or not base_url.startswith("https://"):
                raise ValueError(f"preset {pid!r} needs an https base_url")
            host = urlsplit(base_url).hostname
            if _is_lan_host(host) or _is_legacy_numeric_host(host):
                raise ValueError(f"preset {pid!r} needs a public base_url, not a LAN address")
        else:
            raise ValueError(f"preset {pid!r} has an unknown credential {credential!r}")
        presets[pid] = Preset(id=pid, label=entry["label"], credential=credential,
                              stt_model=entry["stt_model"], chat_model=entry["chat_model"],
                              base_url=base_url)
    return presets


PRESETS = load_presets()


def public_presets() -> List[Dict[str, str]]:
    return [p.public() for p in PRESETS.values()]


def missing_credentials() -> LimitError:
    return LimitError(401, "missing_credentials", ERROR_MESSAGES["missing_credentials"])


def ambiguous_credentials() -> LimitError:
    return LimitError(400, "ambiguous_credentials", ERROR_MESSAGES["ambiguous_credentials"])


def missing_preset() -> LimitError:
    return LimitError(400, "missing_preset", ERROR_MESSAGES["missing_preset"])


def unknown_preset() -> LimitError:
    return LimitError(400, "unknown_preset", ERROR_MESSAGES["unknown_preset"])


def demo_unavailable() -> LimitError:
    return LimitError(503, "demo_unavailable", ERROR_MESSAGES["demo_unavailable"])


def demo_code_error(exc: RuntimeError, creds: Credentials) -> Optional[LimitError]:
    """Recognise LiteLLM's spent/expired/invalid key answers, for demo codes only."""
    if creds.kind != DEMO_CODE:
        return None
    upstream = str(exc).casefold()
    if not any(prefix in upstream for prefix in GATEWAY_ERROR_PREFIXES):
        return None
    if any(marker in upstream for marker in DEMO_CODE_ERROR_MARKERS):
        return LimitError(401, "demo_code_used_up", ERROR_MESSAGES["demo_code_used_up"])
    return None


def _gateway_url() -> str:
    value = (os.environ.get(GATEWAY_ENV) or "").strip()
    if not value:
        return ""
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        _ = parsed.port
    except ValueError:
        parsed = None
        host = None
    if host and (parsed.scheme == "https" or (parsed.scheme == "http" and _is_lan_host(host))):
        return value
    log.warning(INVALID_GATEWAY_URL_WARNING)
    return ""


def _clean(value: Optional[str]) -> str:
    return (value or "").strip()


def require_credentials(
    x_demo_code: Optional[str] = Header(None),
    x_model_key: Optional[str] = Header(None),
    x_model_preset: Optional[str] = Header(None),
) -> Credentials:
    """The dependency of every model route: headers -> (base URL, key, models)."""
    code = _clean(x_demo_code)
    key = _clean(x_model_key)
    if code and key:
        raise ambiguous_credentials()
    if code:
        gateway = _gateway_url()
        if not gateway:
            raise demo_unavailable()  # fail closed: never fall back to a server key
        demo = PRESETS[DEMO_PRESET]
        return Credentials(kind=DEMO_CODE, preset=demo.id, base_url=gateway, api_key=code,
                           stt_model=demo.stt_model, chat_model=demo.chat_model)
    if not key:
        raise missing_credentials()
    preset_id = x_model_preset or ""
    if not preset_id.strip():
        raise missing_preset()
    preset = PRESETS.get(preset_id)
    if preset is None or preset.credential != MODEL_KEY:
        raise unknown_preset()
    return Credentials(kind=MODEL_KEY, preset=preset.id, base_url=preset.base_url, api_key=key,
                       stt_model=preset.stt_model, chat_model=preset.chat_model)
