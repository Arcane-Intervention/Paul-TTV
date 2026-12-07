from __future__ import annotations

import asyncio
import json

import httpx

from paul_ttv_notes.audio import silence, write_wav
from paul_ttv_notes.config import Config
from paul_ttv_notes.mistral_api import MistralClient
from paul_ttv_notes.pipeline import process_session

SEGMENTS = [
    {"start": 0.4, "end": 1.6, "text": " ok i died"},
    {"start": 2.0, "end": 3.0, "text": " we're dead, we're so dead"},
]

NOTES = {
    "summary": ["Both players died immediately."],
    "flags": [{"time": "0:00:09", "speaker": "Arcane", "quote": "we are cooked", "why": "gave up"}],
    "decisions": ["Queue again."],
    "actions": [{"owner": "Paul", "action": "stop pushing alone"}],
    "plain_language": ["You died at the start and the team gave up."],
}


def build_manifest(tmp_path, speakers, audio_seconds: float = 1.0):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    entries = []
    for index, (user_id, name, start) in enumerate(speakers):
        path = audio_dir / f"{index:03d}-{user_id}.wav"
        write_wav(path, silence(audio_seconds))
        entries.append(
            {"path": path.name, "user_id": user_id, "name": name, "start": start, "duration": audio_seconds}
        )
    (tmp_path / "manifest.json").write_text(json.dumps({"utterances": entries, "dropped": 0}), encoding="utf-8")


def test_full_pipeline_over_http(tmp_path) -> None:
    build_manifest(tmp_path, [(1, "Paul", 0.0), (2, "Arcane", 8.0)])
    calls = {"transcribe": 0, "chat": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/audio/transcriptions"):
            calls["transcribe"] += 1
            body = request.read()
            assert b"voxtral-mini-transcribe-3" in body
            assert b"segment" in body
            return httpx.Response(200, json={"text": "", "segments": SEGMENTS})

        calls["chat"] += 1
        payload = json.loads(request.read())
        prompt = payload["messages"][1]["content"]
        assert "AUDIO" not in prompt
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(NOTES)}}]})

    async def go():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="https://api.mistral.ai/v1") as http:
            client = MistralClient("key", client=http)
            return await process_session(tmp_path, Config(discord_token="t", mistral_api_key="key"), client)

    result = asyncio.run(go())

    assert calls == {"transcribe": 2, "chat": 1}
    assert "[0:00:00] Paul: ok i died we're dead, we're so dead" in result.transcript_markdown
    assert "[0:00:08] Arcane: ok i died we're dead, we're so dead" in result.transcript_markdown

    quotes = [flag["quote"] for flag in result.flags]
    assert "ok i died we're dead, we're so dead" in quotes[0]
    assert "we are cooked" in quotes
    assert "## Flagged moments (3)" in result.notes_markdown
    assert (tmp_path / "notes.md").read_text(encoding="utf-8") == result.notes_markdown
    assert (tmp_path / "transcript.md").exists()
