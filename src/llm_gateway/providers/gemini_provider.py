"""Google Gemini provider adapter.

Calls the Gemini generateContent REST endpoint directly via httpx.

Endpoint: https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
Auth:     x-goog-api-key header

See https://ai.google.dev/api/generate-content
"""
from __future__ import annotations

import httpx

from ..core.exceptions import ProviderError, ProviderTimeoutError
from ..core.models import ProviderRequest, ProviderResponse
from .base import LLMProvider


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key:
            raise ProviderError(
                "Gemini provider requires an API key.",
                detail="Set LLMGW_GEMINI_API_KEY.",
            )
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            timeout=timeout_seconds,
        )

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        # Gemini's request shape: contents[].parts[].text
        generation_config: dict = {}
        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature

        payload: dict = {
            "contents": [
                {"role": "user", "parts": [{"text": request.prompt}]}
            ]
        }
        if generation_config:
            payload["generationConfig"] = generation_config

        url = f"/v1beta/models/{request.model}:generateContent"

        try:
            resp = await self._client.post(url, json=payload)
        except httpx.TimeoutException as e:
            raise ProviderTimeoutError(
                "Gemini request timed out.", detail=str(e)
            ) from e
        except httpx.HTTPError as e:
            raise ProviderError("Gemini HTTP error.", detail=str(e)) from e

        if resp.status_code >= 500:
            raise ProviderError(
                f"Gemini returned {resp.status_code}.",
                detail=resp.text[:500],
            )
        if resp.status_code >= 400:
            raise ProviderError(
                f"Gemini rejected request (HTTP {resp.status_code}).",
                detail=resp.text[:500],
            )

        data = resp.json()

        # Parse response. Gemini returns candidates[].content.parts[].text
        try:
            candidates = data.get("candidates") or []
            if not candidates:
                # Possible safety block — Gemini returns promptFeedback instead.
                feedback = data.get("promptFeedback", {})
                block_reason = feedback.get("blockReason")
                if block_reason:
                    raise ProviderError(
                        f"Gemini blocked the request: {block_reason}",
                        detail=str(feedback)[:500],
                    )
                raise ProviderError(
                    "Gemini returned no candidates.",
                    detail=str(data)[:500],
                )

            content = candidates[0].get("content") or {}
            parts = content.get("parts") or []
            completion = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(
                "Unexpected Gemini response shape.", detail=str(data)[:500]
            ) from e

        usage = data.get("usageMetadata", {}) or {}

        return ProviderResponse(
            completion=completion,
            provider=self.name,
            model=request.model,
            completion_tokens=usage.get("candidatesTokenCount"),
            raw={
                "usage": usage,
                "finish_reason": candidates[0].get("finishReason"),
                "safety_ratings": candidates[0].get("safetyRatings", []),
            },
        )

    async def aclose(self) -> None:
        await self._client.aclose()
