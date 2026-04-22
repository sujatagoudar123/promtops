"""Tests for the Gemini provider adapter (mocked HTTP)."""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock

from llm_gateway.core.exceptions import ProviderError, ProviderTimeoutError
from llm_gateway.core.models import ProviderRequest
from llm_gateway.providers.gemini_provider import GeminiProvider


def _mock_response(status_code: int, json_data: dict | None = None, text: str = "") -> MagicMock:
    m = MagicMock()
    m.status_code = status_code
    m.text = text or (str(json_data) if json_data else "")
    m.json = MagicMock(return_value=json_data or {})
    return m


@pytest.mark.asyncio
async def test_gemini_successful_response():
    provider = GeminiProvider(api_key="fake-key")
    fake_resp = _mock_response(200, {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Hello from Gemini"}],
                    "role": "model",
                },
                "finishReason": "STOP",
                "safetyRatings": [],
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 3,
            "totalTokenCount": 8,
        },
    })
    provider._client.post = AsyncMock(return_value=fake_resp)

    req = ProviderRequest(prompt="Hi", model="gemini-2.5-flash", max_tokens=100)
    resp = await provider.complete(req)

    assert resp.completion == "Hello from Gemini"
    assert resp.provider == "gemini"
    assert resp.model == "gemini-2.5-flash"
    assert resp.completion_tokens == 3
    provider._client.post.assert_called_once()
    call = provider._client.post.call_args
    assert "/v1beta/models/gemini-2.5-flash:generateContent" in call.args[0]
    assert call.kwargs["json"]["contents"][0]["parts"][0]["text"] == "Hi"
    assert call.kwargs["json"]["generationConfig"]["maxOutputTokens"] == 100
    await provider.aclose()


@pytest.mark.asyncio
async def test_gemini_missing_api_key():
    with pytest.raises(ProviderError) as exc:
        GeminiProvider(api_key="")
    assert "API key" in exc.value.message


@pytest.mark.asyncio
async def test_gemini_safety_block():
    provider = GeminiProvider(api_key="fake-key")
    fake_resp = _mock_response(200, {
        "candidates": [],
        "promptFeedback": {
            "blockReason": "SAFETY",
            "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH"}],
        },
    })
    provider._client.post = AsyncMock(return_value=fake_resp)
    req = ProviderRequest(prompt="bad prompt", model="gemini-2.5-flash")
    with pytest.raises(ProviderError) as exc:
        await provider.complete(req)
    assert "SAFETY" in exc.value.message or "block" in exc.value.message.lower()
    await provider.aclose()


@pytest.mark.asyncio
async def test_gemini_4xx_error():
    provider = GeminiProvider(api_key="fake-key")
    fake_resp = _mock_response(400, text="Invalid request")
    provider._client.post = AsyncMock(return_value=fake_resp)
    req = ProviderRequest(prompt="Hi", model="gemini-2.5-flash")
    with pytest.raises(ProviderError) as exc:
        await provider.complete(req)
    assert "400" in exc.value.message
    await provider.aclose()


@pytest.mark.asyncio
async def test_gemini_timeout():
    import httpx
    provider = GeminiProvider(api_key="fake-key")
    provider._client.post = AsyncMock(
        side_effect=httpx.TimeoutException("read timeout")
    )
    req = ProviderRequest(prompt="Hi", model="gemini-2.5-flash")
    with pytest.raises(ProviderTimeoutError):
        await provider.complete(req)
    await provider.aclose()


def test_gemini_registered_in_registry():
    """The provider registry must build a Gemini provider from config."""
    from llm_gateway.config.settings import Settings
    from llm_gateway.providers.registry import build_providers

    s = Settings(
        provider_chain="gemini",
        gemini_api_key="fake-key-for-test",
        default_model="gemini-2.5-flash",
    )
    providers = build_providers(s)
    assert len(providers) == 1
    assert providers[0].name == "gemini"
