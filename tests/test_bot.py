from __future__ import annotations

from pathlib import Path

import discord

from paul_ttv_notes.bot import NotesBot, build_embed
from paul_ttv_notes.config import Config
from paul_ttv_notes.pipeline import SessionResult


def config() -> Config:
    return Config(discord_token="token", mistral_api_key="key")


def test_bot_registers_notes_group_with_three_commands() -> None:
    bot = NotesBot(config())

    group = bot.tree.get_command("notes")

    assert group is not None
    assert {command.name for command in group.commands} == {"start", "stop", "status"}


def test_bot_requests_member_and_voice_intents() -> None:
    bot = NotesBot(config())

    assert bot.intents.voice_states is True
    assert bot.intents.members is True
    assert bot.intents.message_content is False


def test_embed_is_truncated_and_reports_flags(tmp_path: Path) -> None:
    result = SessionResult(
        notes_markdown="# Title\n" + ("x" * 9000),
        transcript_markdown="",
        notes_path=tmp_path / "notes.md",
        transcript_path=tmp_path / "transcript.md",
        flags=[{"start": 1.0}, {"start": 2.0}],
        participants=["Paul"],
        duration="1m 05s",
        failures=2,
    )

    embed = build_embed(result)

    assert isinstance(embed, discord.Embed)
    assert len(embed.description) == 4000
    assert embed.description.endswith("…")
    assert embed.footer.text == "2 flagged moments · 1m 05s · 2 audio batch(es) failed"


def test_embed_without_failures(tmp_path: Path) -> None:
    result = SessionResult(
        notes_markdown="short",
        transcript_markdown="",
        notes_path=tmp_path / "notes.md",
        transcript_path=tmp_path / "transcript.md",
        flags=[],
        participants=[],
        duration="9s",
        failures=0,
    )

    embed = build_embed(result)

    assert embed.description == "short"
    assert embed.footer.text == "0 flagged moments · 9s"
