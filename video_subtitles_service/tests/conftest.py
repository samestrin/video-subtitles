"""Shared settings for the service tests."""

import pytest

GATEWAY_URL = "https://gateway.test/v1"


@pytest.fixture(autouse=True)
def demo_gateway(monkeypatch):
    """Demo codes need a gateway; tests that check the fail-closed path unset it."""
    monkeypatch.setenv("DEMO_GATEWAY_URL", GATEWAY_URL)
    return GATEWAY_URL
