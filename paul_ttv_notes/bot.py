from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import discord
from discord import app_commands
from discord.ext import voice_recv

from .config import Config
from .mistral_api import MistralClient
from .pipeline import EmptySession, SessionResult, process_session
from .recorder import SessionSink

log = logging.getLogger(__name__)

EMPTY_CHANNEL_GRACE_SECONDS = 120.0
EMBED_DESCRIPTION_LIMIT = 4000


@dataclass
class ActiveSession:
    voice_channel_id: int
    text_channel: discord.abc.Messageable
    started_at: datetime
    sink: SessionSink
    voice: voice_recv.VoiceRecvClient


class NotesBot(discord.Client):
    def __init__(self, config: Config) -> None:
        intents = discord.Intents.default()
        intents.voice_states = True
        intents.members = True
        super().__init__(intents=intents)

        self.config = config
        self.tree = app_commands.CommandTree(self)
        self.mistral = MistralClient(
            config.mistral_api_key,
            transcription_model=config.transcription_model,
            chat_model=config.chat_model,
        )
        self.session: ActiveSession | None = None
        self._lock = asyncio.Lock()
        self._timers: set[asyncio.Task] = set()
        self._empty_timer: asyncio.Task | None = None
        self._register_commands()

    async def setup_hook(self) -> None:
        if self.config.guild_id:
            guild = discord.Object(id=self.config.guild_id)
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)
            log.info("synced commands to guild %s", self.config.guild_id)
        else:
            await self.tree.sync()
            log.info("synced global commands")

    async def close(self) -> None:
        await super().close()
        await self.mistral.aclose()

    async def on_ready(self) -> None:
        log.info("logged in as %s", self.user)

    def _register_commands(self) -> None:
        notes = app_commands.Group(name="notes", description="Record this call and write notes from it")

        @notes.command(name="start", description="Join your voice channel and start recording")
        async def start(interaction: discord.Interaction) -> None:
            await self._start(interaction)

        @notes.command(name="stop", description="Stop recording and post the notes")
        async def stop(interaction: discord.Interaction) -> None:
            await self._stop(interaction)

        @notes.command(name="status", description="Check whether a call is being recorded")
        async def status(interaction: discord.Interaction) -> None:
            await self._status(interaction)

        self.tree.add_command(notes)

    def _target_channel(self, interaction: discord.Interaction) -> discord.abc.Messageable:
        if self.config.notes_channel_id:
            channel = self.get_channel(self.config.notes_channel_id)
            if channel is not None:
                return channel
        return interaction.channel  # type: ignore[return-value]

    async def _start(self, interaction: discord.Interaction) -> None:
        if self.session is not None:
            await interaction.response.send_message(
                "Already recording. Use `/notes stop` first.", ephemeral=True
            )
            return

        voice_state = getattr(interaction.user, "voice", None)
        voice_channel = voice_state.channel if voice_state else None
        if voice_channel is None:
            await interaction.response.send_message(
                "Join a voice channel first, then run `/notes start`.", ephemeral=True
            )
            return

        await interaction.response.defer(thinking=True)

        try:
            voice = await voice_channel.connect(
                cls=voice_recv.VoiceRecvClient,
                self_deaf=False,
                self_mute=True,
                timeout=30.0,
            )
        except Exception as exc:
            log.exception("could not join voice")
            await interaction.followup.send(f"Could not join {voice_channel.mention}: {exc}")
            return

        session_dir = Path(self.config.data_dir) / f"{datetime.now(timezone.utc):%Y-%m-%dT%H-%M-%S}-{voice_channel.id}"
        sink = SessionSink(session_dir)
        voice.listen(sink, after=self._on_listener_done)

        text_channel = self._target_channel(interaction)
        self.session = ActiveSession(
            voice_channel_id=voice_channel.id,
            text_channel=text_channel,
            started_at=datetime.now(timezone.utc),
            sink=sink,
            voice=voice,
        )
        self._cancel_empty_timer()
        self._schedule(self._max_duration_watchdog(self.config.max_session_minutes * 60))

        await interaction.followup.send(
            f"Recording {voice_channel.mention}. Notes will land here when you run `/notes stop`."
        )

    async def _stop(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(thinking=True)
        session = await self._take_session()
        if session is None:
            await interaction.followup.send("Nothing is being recorded.")
            return

        channel = interaction.channel or session.text_channel
        await interaction.followup.send("Stopped. Transcribing with Mistral and writing notes…")
        await self._deliver(session, channel)

    async def _status(self, interaction: discord.Interaction) -> None:
        session = self.session
        if session is None:
            await interaction.response.send_message("Not recording.", ephemeral=True)
            return
        elapsed = datetime.now(timezone.utc) - session.started_at
        minutes = int(elapsed.total_seconds() // 60)
        await interaction.response.send_message(
            f"Recording <#{session.voice_channel_id}> for {minutes}m. "
            f"{len(session.sink.utterances)} segments so far.",
            ephemeral=True,
        )

    async def _take_session(self) -> ActiveSession | None:
        async with self._lock:
            session = self.session
            if session is None:
                return None
            self.session = None
            self._cancel_all_timers()

        try:
            session.voice.stop_listening()
        except Exception:
            log.warning("stop_listening failed", exc_info=True)

        finished = await asyncio.to_thread(session.sink.wait, 10.0)
        if not finished:
            session.sink.cleanup()

        try:
            await session.voice.disconnect(force=True)
        except Exception:
            log.warning("disconnect failed", exc_info=True)

        return session

    async def _deliver(self, session: ActiveSession, channel: discord.abc.Messageable) -> None:
        try:
            result = await process_session(session.sink.session_dir, self.config, self.mistral)
        except EmptySession as exc:
            await channel.send(f"No notes: {exc}.")
            return
        except Exception as exc:
            log.exception("failed to build notes")
            await channel.send(f"Could not build notes: {exc}. Audio is kept in `{session.sink.session_dir}`.")
            return

        await channel.send(
            embed=build_embed(result),
            files=[
                discord.File(result.notes_path, filename="notes.md"),
                discord.File(result.transcript_path, filename="transcript.md"),
            ],
        )

    def _on_listener_done(self, error: Exception | None) -> None:
        if error is not None:
            log.warning("voice receiver stopped with error: %s", error)

    def _schedule(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._timers.add(task)
        task.add_done_callback(self._timers.discard)

    def _cancel_all_timers(self) -> None:
        current = asyncio.current_task()
        for task in list(self._timers):
            if task is not current:
                task.cancel()
        self._timers.clear()
        self._empty_timer = None

    def _cancel_empty_timer(self) -> None:
        if self._empty_timer is not None:
            self._empty_timer.cancel()
            self._timers.discard(self._empty_timer)
            self._empty_timer = None

    async def _max_duration_watchdog(self, seconds: float) -> None:
        await asyncio.sleep(seconds)
        await self._auto_stop(f"hit the {int(seconds // 60)} minute cap")

    async def _auto_stop(self, reason: str) -> None:
        session = await self._take_session()
        if session is None:
            return
        await session.text_channel.send(f"Recording stopped ({reason}).")
        await self._deliver(session, session.text_channel)

    async def on_voice_state_update(
        self, member: discord.Member, before: discord.VoiceState, after: discord.VoiceState
    ) -> None:
        session = self.session
        if session is None or member.bot:
            return

        channel = self.get_channel(session.voice_channel_id)
        members = getattr(channel, "members", []) if channel is not None else []
        if any(not member.bot for member in members):
            self._cancel_empty_timer()
            return

        if self._empty_timer is None:
            self._empty_timer = asyncio.create_task(self._empty_channel_watchdog())
            self._timers.add(self._empty_timer)
            self._empty_timer.add_done_callback(self._timers.discard)

    async def _empty_channel_watchdog(self) -> None:
        await asyncio.sleep(EMPTY_CHANNEL_GRACE_SECONDS)
        self._empty_timer = None
        session = self.session
        if session is None:
            return
        channel = self.get_channel(session.voice_channel_id)
        members = getattr(channel, "members", []) if channel is not None else []
        if any(not member.bot for member in members):
            return
        await self._auto_stop("everyone left the channel")


def build_embed(result: SessionResult) -> discord.Embed:
    body = result.notes_markdown
    if len(body) > EMBED_DESCRIPTION_LIMIT:
        body = f"{body[: EMBED_DESCRIPTION_LIMIT - 1]}…"

    footer = f"{len(result.flags)} flagged moments · {result.duration}"
    if result.failures:
        footer += f" · {result.failures} audio batch(es) failed"

    return discord.Embed(title="Call notes", description=body, colour=0xE5484D).set_footer(text=footer)


def run(config: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    bot = NotesBot(config)
    bot.run(config.discord_token, log_handler=None)
