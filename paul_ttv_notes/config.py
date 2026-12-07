from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_CONTEXT_BIAS = (
    "Discord",
    "GG",
    "we're dead",
    "I died",
    "respawn",
    "wipe",
    "clutch",
    "heals",
)


def _env_int(name: str, default: int | None = None) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"{name} must be an integer, got {raw!r}") from exc


def _env_list(name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return tuple(part.strip() for part in raw.split(",") if part.strip())


@dataclass(frozen=True)
class Config:
    discord_token: str
    mistral_api_key: str
    notes_channel_id: int | None = None
    guild_id: int | None = None
    transcription_model: str = "voxtral-mini-transcribe-3"
    chat_model: str = "mistral-small-latest"
    language: str | None = "en"
    context_bias: tuple[str, ...] = DEFAULT_CONTEXT_BIAS
    extra_flags: tuple[str, ...] = ()
    max_session_minutes: int = 120
    data_dir: str = "sessions"

    @classmethod
    def from_env(cls, *, require_discord: bool = True, require_mistral: bool = True) -> "Config":
        token = os.getenv("DISCORD_TOKEN", "").strip()
        api_key = os.getenv("MISTRAL_API_KEY", "").strip()
        if require_discord and not token:
            raise SystemExit("DISCORD_TOKEN is not set")
        if require_mistral and not api_key:
            raise SystemExit("MISTRAL_API_KEY is not set")

        language = os.getenv("TRANSCRIPT_LANGUAGE", "en").strip() or None

        return cls(
            discord_token=token,
            mistral_api_key=api_key,
            notes_channel_id=_env_int("NOTES_CHANNEL_ID"),
            guild_id=_env_int("GUILD_ID"),
            transcription_model=os.getenv("MISTRAL_TRANSCRIBE_MODEL", "voxtral-mini-transcribe-3").strip(),
            chat_model=os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest").strip(),
            language=language,
            context_bias=_env_list("CONTEXT_BIAS", DEFAULT_CONTEXT_BIAS),
            extra_flags=_env_list("EXTRA_FLAGS"),
            max_session_minutes=_env_int("MAX_SESSION_MINUTES", 120) or 120,
            data_dir=os.getenv("DATA_DIR", "sessions").strip() or "sessions",
        )
