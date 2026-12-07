from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from paul_ttv_notes.mistral_api import MistralClient, MistralError


def run(coro):
    return asyncio.run(coro)


def make_client(handler, **kwargs) -> tuple[MistralClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    async def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return await handler(request)

    transport = httpx.MockTransport(wrapped)
    client = httpx.AsyncClient(transport=transport, base_url="https://api.mistral.ai/v1")
    return MistralClient("test-key", client=client, **kwargs), seen


def test_transcribe_posts_multipart_with_expected_fields() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path.endswith("/audio/transcriptions")
        body = request.read()
        assert b'name="model"' in body and b"voxtral-mini-transcribe-3" in body
        assert b'name="timestamp_granularities"' in body and b"segment" in body
        assert b'name="language"' in body and b"en" in body
        assert body.count(b'name="context_bias"') == 2
        assert b'name="file"; filename="batch.wav"' in body
        return httpx.Response(
            200,
            json={
                "text": " ok i died",
                "segments": [{"start": 0.5, "end": 1.5, "text": " ok i died", "speaker_id": None}],
            },
        )

    client, seen = make_client(handler)

    async def go():
        try:
            return await client.transcribe(b"RIFFwav", filename="batch.wav", context_bias=("GG", "wipe"))
        finally:
            await client.aclose()

    payload = run(go())

    assert payload["segments"][0]["text"] == " ok i died"
    assert len(seen) == 1


def test_missing_language_and_bias_still_works() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        assert b'name="language"' not in body
        assert b'name="context_bias"' not in body
        return httpx.Response(200, json={"text": "", "segments": []})

    client, _ = make_client(handler)

    async def go():
        try:
            return await client.transcribe(b"RIFF", filename="x.wav", language=None)
        finally:
            await client.aclose()

    assert run(go())["segments"] == []


def test_rate_limit_is_retried() -> None:
    calls = {"count": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, json={"message": "slow down"})
        return httpx.Response(200, json={"text": "hi", "segments": []})

    client, _ = make_client(handler)

    async def go():
        try:
            return await client.transcribe(b"RIFF", filename="x.wav")
        finally:
            await client.aclose()

    assert run(go())["text"] == "hi"
    assert calls["count"] == 2


def test_client_error_is_not_retried() -> None:
    calls = {"count": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(422, json={"message": "Invalid language alpha2 code"})

    client, _ = make_client(handler)

    async def go():
        try:
            await client.transcribe(b"RIFF", filename="x.wav")
        finally:
            await client.aclose()

    with pytest.raises(MistralError) as excinfo:
        run(go())

    assert excinfo.value.status == 422
    assert "Invalid language" in str(excinfo.value)
    assert calls["count"] == 1


def test_chat_json_sends_json_object_format() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        payload = json.loads(request.read())
        assert payload["model"] == "mistral-small-latest"
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["messages"][0]["role"] == "system"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '```json\n{"summary": ["a"]}\n```'}}]},
        )

    client, _ = make_client(handler)

    async def go():
        try:
            return await client.chat_json(system="sys", user="usr")
        finally:
            await client.aclose()

    assert run(go()) == {"summary": ["a"]}


def test_chat_json_reports_unexpected_shape() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    client, _ = make_client(handler)

    async def go():
        try:
            return await client.chat_json(system="s", user="u")
        finally:
            await client.aclose()

    with pytest.raises(MistralError):
        run(go())


def test_list_models_reads_ids() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models")
        return httpx.Response(200, json={"data": [{"id": "mistral-small-latest"}, {"id": "voxtral-mini-transcribe-3"}]})

    client, _ = make_client(handler)

    async def go():
        try:
            return await client.list_models()
        finally:
            await client.aclose()

    assert run(go()) == ["mistral-small-latest", "voxtral-mini-transcribe-3"]


def test_network_error_is_retried_then_raised() -> None:
    calls = {"count": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        raise httpx.ConnectError("boom", request=request)

    client, _ = make_client(handler, max_attempts=2)

    async def go():
        try:
            await client.list_models()
        finally:
            await client.aclose()

    with pytest.raises(MistralError):
        run(go())

    assert calls["count"] == 2
