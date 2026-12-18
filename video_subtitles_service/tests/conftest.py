"""Shared settings for the service tests."""

import pytest

from video_subtitles_service.tests.support import GATEWAY_URL


@pytest.fixture(autouse=True)
def demo_gateway(monkeypatch):
    """Demo codes need a gateway; tests that check the fail-closed path unset it."""
    monkeypatch.setenv("DEMO_GATEWAY_URL", GATEWAY_URL)
    return GATEWAY_URL
