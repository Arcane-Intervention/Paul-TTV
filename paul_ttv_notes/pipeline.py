from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .audio import Utterance, build_batches
from .config import Config
from .mistral_api import MistralClient, MistralError
from .notes import (
    Segment,
    detect_flags,
    format_timestamp,
    merge_flags,
    merge_segments,
    render_notes_markdown,
    render_transcript,
    summarize,
)

log = logging.getLogger(__name__)


class EmptySession(RuntimeError):
    pass


@dataclass
class SessionResult:
    notes_markdown: str
    transcript_markdown: str
    notes_path: Path
    transcript_path: Path
    flags: list[dict]
    participants: list[str]
    duration: str
    failures: int


def load_utterances(session_dir: Path) -> list[Utterance]:
    manifest_path = session_dir / "manifest.json"
    if not manifest_path.exists():
        return []

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    audio_dir = session_dir / "audio"
    utterances: list[Utterance] = []

    for item in payload.get("utterances", []):
        path = audio_dir / str(item["path"])
        if not path.exists():
            continue
        utterances.append(
            Utterance(
                path=path,
                user_id=int(item["user_id"]),
                name=str(item["name"]),
                start=float(item["start"]),
                duration=float(item["duration"]),
            )
        )

    return utterances


def format_duration(seconds: float) -> str:
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


async def transcribe_batches(
    client: MistralClient,
    batches,
    *,
    context_bias: tuple[str, ...],
    language: str | None,
    concurrency: int = 3,
) -> tuple[list[Segment], int]:
    semaphore = asyncio.Semaphore(concurrency)

    async def run(index: int, batch) -> list[Segment]:
        async with semaphore:
            payload = await client.transcribe(
                batch.pcm,
                filename=f"{index:03d}-{batch.user_id}.wav",
                context_bias=context_bias,
                language=language,
            )

        segments: list[Segment] = []
        for raw in payload.get("segments") or []:
            text = str(raw.get("text") or "").strip()
            if not text:
                continue
            start = batch.start + float(raw.get("start") or 0.0)
            end = batch.start + float(raw.get("end") or raw.get("start") or 0.0)
            segments.append(Segment(start=start, end=max(end, start), speaker=batch.name, text=text))

        if not segments:
            text = str(payload.get("text") or "").strip()
            if text:
                segments.append(
                    Segment(
                        start=batch.start,
                        end=batch.start + batch.duration,
                        speaker=batch.name,
                        text=text,
                    )
                )

        return segments

    results = await asyncio.gather(
        *(run(index, batch) for index, batch in enumerate(batches)), return_exceptions=True
    )

    segments: list[Segment] = []
    failures = 0
    for result in results:
        if isinstance(result, BaseException):
            failures += 1
            log.warning("transcription batch failed: %s", result)
            continue
        segments.extend(result)

    return segments, failures


async def process_session(
    session_dir: Path,
    config: Config,
    client: MistralClient,
) -> SessionResult:
    session_dir = Path(session_dir)
    utterances = load_utterances(session_dir)
    if not utterances:
        raise EmptySession("no speech was recorded")

    batches = build_batches(utterances)
    if not batches:
        raise EmptySession("no usable audio was recorded")

    segments, failures = await transcribe_batches(
        client,
        batches,
        context_bias=config.context_bias,
        language=config.language,
    )
    if not segments:
        raise EmptySession("every transcription request failed")

    merged = merge_segments(segments)
    transcript = render_transcript(merged)
    participants = list(dict.fromkeys(segment.speaker for segment in merged))
    duration_seconds = max((segment.end for segment in merged), default=0.0)
    stamp = datetime.now(timezone.utc)

    detected = detect_flags(merged, config.extra_flags)
    detected_payload = [
        {
            "time": format_timestamp(flag.start),
            "start": flag.start,
            "speaker": flag.speaker,
            "quote": flag.quote,
            "severity": flag.severity,
            "reason": flag.reason,
        }
        for flag in detected
    ]

    notes: dict | None = None
    note = ""
    try:
        notes = await summarize(
            client,
            transcript=transcript,
            detected_flags=detected_payload,
            participants=participants,
        )
    except MistralError as exc:
        log.warning("summarisation failed: %s", exc)
        note = f"Summary unavailable ({exc}). The flags below come from the raw transcript."

    flags = merge_flags(detected, (notes or {}).get("flags") or [])

    notes_markdown = render_notes_markdown(
        title=f"Call notes — {stamp:%Y-%m-%d %H:%M} UTC",
        participants=participants,
        duration=format_duration(duration_seconds),
        flags=flags,
        notes=notes,
        note=note,
    )
    transcript_markdown = "\n".join(
        [
            f"# Transcript — {stamp:%Y-%m-%d %H:%M} UTC",
            "",
            f"Participants: {', '.join(participants)}  ",
            f"Duration: {format_duration(duration_seconds)}  ",
            f"Failed audio batches: {failures}",
            "",
            transcript,
            "",
        ]
    )

    notes_path = session_dir / "notes.md"
    transcript_path = session_dir / "transcript.md"
    notes_path.write_text(notes_markdown, encoding="utf-8")
    transcript_path.write_text(transcript_markdown, encoding="utf-8")

    return SessionResult(
        notes_markdown=notes_markdown,
        transcript_markdown=transcript_markdown,
        notes_path=notes_path,
        transcript_path=transcript_path,
        flags=flags,
        participants=participants,
        duration=format_duration(duration_seconds),
        failures=failures,
    )
