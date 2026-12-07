from __future__ import annotations

import asyncio
import json

import pytest

from paul_ttv_notes.audio import Utterance, silence, write_wav
from paul_ttv_notes.config import Config
from paul_ttv_notes.mistral_api import MistralError
from paul_ttv_notes.pipeline import EmptySession, format_duration, load_utterances, process_session


def config() -> Config:
    return Config(discord_token="token", mistral_api_key="key")


def build_session(tmp_path, speakers, *, audio_seconds: float = 1.0):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    entries = []
    utterances = []

    for index, (user_id, name, start) in enumerate(speakers):
        path = audio_dir / f"{index:03d}-{user_id}.wav"
        write_wav(path, silence(audio_seconds))
        entries.append(
            {"path": path.name, "user_id": user_id, "name": name, "start": start, "duration": audio_seconds}
        )
        utterances.append(
            Utterance(path=path, user_id=user_id, name=name, start=start, duration=audio_seconds)
        )

    (tmp_path / "manifest.json").write_text(json.dumps({"utterances": entries, "dropped": 0}), encoding="utf-8")
    return utterances


class FakeClient:
    def __init__(self, *, segments=None, notes=None, chat_error: MistralError | None = None, fail_first: bool = False):
        self.segments = segments or [{"start": 0.0, "end": 0.8, "text": " ok i died"}]
        self.notes = notes or {
            "summary": ["They played badly."],
            "flags": [],
            "decisions": [],
            "actions": [{"owner": "Paul", "action": "queue again"}],
            "plain_language": ["Paul died right away."],
        }
        self.chat_error = chat_error
        self.fail_first = fail_first
        self.calls = {"transcribe": 0, "chat": 0}

    async def transcribe(self, pcm, *, filename, context_bias=(), language="en"):
        self.calls["transcribe"] += 1
        if self.fail_first and self.calls["transcribe"] == 1:
            raise MistralError("boom", status=500)
        return {"text": "", "segments": self.segments}

    async def chat_json(self, *, system, user):
        self.calls["chat"] += 1
        if self.chat_error is not None:
            raise self.chat_error
        return self.notes


def run(coro):
    return asyncio.run(coro)


def test_load_utterances_skips_missing_files(tmp_path) -> None:
    build_session(tmp_path, [(1, "Paul", 0.0)])
    (tmp_path / "audio" / "000-1.wav").unlink()

    assert load_utterances(tmp_path) == []


def test_format_duration() -> None:
    assert format_duration(5) == "5s"
    assert format_duration(125) == "2m 05s"
    assert format_duration(3_725) == "1h 02m"


def test_session_produces_speaker_attributed_transcript(tmp_path) -> None:
    build_session(tmp_path, [(1, "Paul", 0.0), (2, "Arcane", 5.0)])

    result = run(process_session(tmp_path, config(), FakeClient()))

    assert "[0:00:00] Paul: ok i died" in result.transcript_markdown
    assert "[0:00:05] Arcane: ok i died" in result.transcript_markdown
    assert result.participants == ["Paul", "Arcane"]
    assert result.transcript_path.exists()
    assert result.notes_path.exists()


def test_detected_flag_survives_failed_summarisation(tmp_path) -> None:
    build_session(tmp_path, [(1, "Paul", 0.0)])

    result = run(
        process_session(tmp_path, config(), FakeClient(chat_error=MistralError("model down", status=503)))
    )

    assert len(result.flags) == 1
    assert result.flags[0]["quote"] == "ok i died"
    assert "Summary unavailable" in result.notes_markdown
    assert "Flagged moments (1)" in result.notes_markdown


def test_model_flags_are_merged_with_detected_flags(tmp_path) -> None:
    build_session(tmp_path, [(1, "Paul", 0.0)])
    client = FakeClient(
        notes={
            "summary": [],
            "flags": [{"time": "0:00:30", "speaker": "Arcane", "quote": "we are cooked", "why": "loss"}],
            "decisions": [],
            "actions": [],
            "plain_language": [],
        }
    )

    result = run(process_session(tmp_path, config(), client))

    assert len(result.flags) == 2
    assert [flag["quote"] for flag in result.flags] == ["ok i died", "we are cooked"]


def test_summary_sections_are_rendered(tmp_path) -> None:
    build_session(tmp_path, [(1, "Paul", 0.0)])

    result = run(process_session(tmp_path, config(), FakeClient()))

    assert "## TL;DR" in result.notes_markdown
    assert "## Plain English (what happened / what you owe)" in result.notes_markdown
    assert "**Paul** — queue again" in result.notes_markdown


def test_partial_transcription_failures_are_counted(tmp_path) -> None:
    build_session(tmp_path, [(1, "Paul", 0.0), (2, "Arcane", 5.0)])

    result = run(process_session(tmp_path, config(), FakeClient(fail_first=True)))

    assert result.failures == 1
    assert "Failed audio batches: 1" in result.transcript_markdown
    assert len(result.flags) == 1


def test_empty_session_raises(tmp_path) -> None:
    with pytest.raises(EmptySession):
        run(process_session(tmp_path, config(), FakeClient()))


def test_all_transcriptions_failing_raises(tmp_path) -> None:
    build_session(tmp_path, [(1, "Paul", 0.0)])

    class Broken(FakeClient):
        async def transcribe(self, pcm, *, filename, context_bias=(), language="en"):
            raise MistralError("nope", status=500)

    with pytest.raises(EmptySession):
        run(process_session(tmp_path, config(), Broken()))
