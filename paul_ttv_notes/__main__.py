from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .config import Config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="paul-ttv-notes",
        description="Discord call notes: per-speaker recording, Mistral transcription, death flags.",
    )
    parser.add_argument("command", choices=["run", "doctor", "notes"], nargs="?", default="run")
    parser.add_argument("session_dir", nargs="?", help="session directory for the 'notes' command")
    args = parser.parse_args(argv)

    if args.command == "doctor":
        return doctor()
    if args.command == "notes":
        return rebuild(args.session_dir)
    return run_bot()


def run_bot() -> int:
    from .bot import run

    run(Config.from_env())
    return 0


def rebuild(session_dir: str | None) -> int:
    if not session_dir:
        print("usage: python -m paul_ttv_notes notes <session-dir>")
        return 2

    from .mistral_api import MistralClient
    from .pipeline import EmptySession, process_session

    config = Config.from_env(require_discord=False)
    path = Path(session_dir)

    async def go():
        async with MistralClient(
            config.mistral_api_key,
            transcription_model=config.transcription_model,
            chat_model=config.chat_model,
        ) as client:
            return await process_session(path, config, client)

    try:
        result = asyncio.run(go())
    except EmptySession as exc:
        print(f"no notes: {exc}")
        return 1

    print(result.notes_markdown)
    print(f"\nwritten to {result.notes_path} and {result.transcript_path}")
    return 0


def doctor() -> int:
    problems: list[str] = []

    try:
        import discord
        import davey
        from discord.ext import voice_recv

        print(f"discord.py {discord.__version__}")
        print(f"davey {getattr(davey, '__version__', 'unknown')}")
        print(f"voice_recv {voice_recv.__version__}")
    except Exception as exc:
        problems.append(f"imports failed: {exc}")

    try:
        import discord.opus

        if not discord.opus.is_loaded():
            loader = getattr(discord.opus, "_load_default", None)
            if loader is not None:
                loader()
        if discord.opus.is_loaded():
            print("opus loaded: True")
        else:
            problems.append("libopus not loaded: install libopus0 (Debian/Ubuntu) or opus (brew install opus)")
    except Exception as exc:
        problems.append(f"opus unavailable: {exc}")

    try:
        config = Config.from_env(require_discord=False)
        models = asyncio.run(_check_mistral(config))
        print(f"mistral key ok, {len(models)} models visible")
        for wanted in (config.transcription_model, config.chat_model):
            if wanted in models:
                print(f"model available: {wanted}")
            else:
                problems.append(f"model not listed for this key: {wanted}")
    except SystemExit as exc:
        problems.append(str(exc))
    except Exception as exc:
        problems.append(f"mistral check failed: {exc}")

    if problems:
        print("\nproblems:")
        for problem in problems:
            print(f"- {problem}")
        return 1

    print("\nall checks passed")
    return 0


async def _check_mistral(config: Config) -> list[str]:
    from .mistral_api import MistralClient

    async with MistralClient(config.mistral_api_key) as client:
        return await client.list_models()


if __name__ == "__main__":
    sys.exit(main())
