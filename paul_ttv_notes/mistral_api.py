from __future__ import annotations

import asyncio
import json
import random
from typing import Any

import httpx

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class MistralError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class MistralClient:
    def __init__(
        self,
        api_key: str,
        *,
        transcription_model: str = "voxtral-mini-transcribe-3",
        chat_model: str = "mistral-small-latest",
        base_url: str = "https://api.mistral.ai/v1",
        client: httpx.AsyncClient | None = None,
        max_attempts: int = 3,
        timeout: float = 180.0,
    ) -> None:
        self.api_key = api_key
        self.transcription_model = transcription_model
        self.chat_model = chat_model
        self.base_url = base_url.rstrip("/")
        self._client = client
        self._owns_client = client is None
        self._max_attempts = max_attempts
        self._timeout = timeout

    async def __aenter__(self) -> "MistralClient":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self._timeout,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        if self._owns_client:
            self._client = None

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        last_error: MistralError | None = None

        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await self.client.request(method, path, **kwargs)
            except httpx.HTTPError as exc:
                last_error = MistralError(f"{method} {path} failed: {exc}")
            else:
                if response.status_code < 400:
                    return response

                detail = _error_detail(response)
                last_error = MistralError(
                    f"{method} {path} returned {response.status_code}: {detail}",
                    status=response.status_code,
                )
                if response.status_code not in RETRYABLE_STATUS:
                    raise last_error

            if attempt == self._max_attempts:
                break
            await asyncio.sleep(min(2**attempt * 0.5, 8.0) + random.random() * 0.5)

        assert last_error is not None
        raise last_error

    async def transcribe(
        self,
        pcm: bytes,
        *,
        filename: str,
        context_bias: tuple[str, ...] = (),
        language: str | None = "en",
    ) -> dict[str, Any]:
        fields: dict[str, object] = {
            "model": self.transcription_model,
            "timestamp_granularities": ["segment"],
        }
        if language:
            fields["language"] = language
        if context_bias:
            fields["context_bias"] = list(context_bias)

        response = await self._request(
            "POST",
            "/audio/transcriptions",
            data=fields,
            files={"file": (filename, pcm, "audio/wav")},
        )
        return response.json()

    async def chat_json(self, *, system: str, user: str) -> dict[str, Any]:
        response = await self._request(
            "POST",
            "/chat/completions",
            json={
                "model": self.chat_model,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        payload = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise MistralError(f"unexpected chat response: {payload}") from exc
        return parse_json_object(content)

    async def list_models(self) -> list[str]:
        response = await self._request("GET", "/models")
        payload = response.json()
        return [item["id"] for item in payload.get("data", [])]


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:500]
    if isinstance(payload, dict):
        return str(payload.get("message") or payload.get("detail") or payload)[:500]
    return str(payload)[:500]


def parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise MistralError(f"model did not return JSON: {content[:300]}")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise MistralError(f"model returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MistralError("model returned JSON that is not an object")
    return parsed
