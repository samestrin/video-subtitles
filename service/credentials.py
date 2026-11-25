"""
service/credentials.py - per-request credentials for every model route.

A model route never runs on a key from the server's environment. It depends on
`require_credentials`, which reads two ways in, from the headers only:

- X-Demo-Code: the gateway's virtual key, sent to DEMO_GATEWAY_URL with the
  `demo` preset's models. No gateway URL set means demo codes are refused.
- X-Model-Key plus X-Model-Preset: the visitor's own key, sent to the base URL
  of that preset in presets.json. The preset is an id, never a URL, so the
  request cannot choose where the key (or the audio) goes.

The key is kept out of repr(), and no error message repeats a header value.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import Header

from service.limits import LimitError, duration_cap_for

PRESETS_PATH = Path(__file__).with_name("presets.json")
GATEWAY_ENV = "DEMO_GATEWAY_URL"
DEMO_PRESET = "demo"
DEMO_CODE = "demo_code"
MODEL_KEY = "model_key"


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
    return LimitError(401, "missing_credentials",
                      "Send a demo code in X-Demo-Code, or your key in X-Model-Key with X-Model-Preset.")


def ambiguous_credentials() -> LimitError:
    return LimitError(400, "ambiguous_credentials", "Send either a demo code or a key, not both.")


def missing_preset() -> LimitError:
    return LimitError(400, "missing_preset", "Name the provider of your key in X-Model-Preset.")


def unknown_preset() -> LimitError:
    return LimitError(400, "unknown_preset", "Unknown model preset. GET /v1/presets lists the presets.")


def demo_unavailable() -> LimitError:
    return LimitError(503, "demo_unavailable", "Demo codes are not available on this server.")


def _gateway_url() -> str:
    return (os.environ.get(GATEWAY_ENV) or "").strip()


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
