from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any

from .mistral_api import MistralClient, MistralError

CRITICAL = "critical"
ALERT = "alert"

_FLAG_RULES: tuple[tuple[str, str, str], ...] = (
    (
        CRITICAL,
        "group declared dead",
        r"\bwe(?:\s*'?\s*re|\s+are)?\s+(?:all\s+|so\s+|totally\s+|literally\s+|absolutely\s+|completely\s+|officially\s+|properly\s+)*(?:dead|screwed|cooked|fucked|done for|finished|wiped)\b",
    ),
    (
        CRITICAL,
        "someone said they died",
        r"\b(?:i|im|i'm|i am)\s+(?:just\s+|already\s+|literally\s+|actually\s+|think\s+i\s+|might\s+)?(?:dead|died|dying)\b",
    ),
    (
        CRITICAL,
        "death callout about another player",
        r"\b(?:he|she|they|you)(?:\s*'?\s*(?:s|re)|\s+(?:is|are))?\s+(?:just\s+|literally\s+|also\s+)?(?:dead|died|dying)\b",
    ),
    (
        CRITICAL,
        "wipe",
        r"\b(?:we\s+)?(?:got\s+|just\s+|all\s+)?(?:wiped|team\s+wipe|full\s+wipe|wipe)\b",
    ),
    (CRITICAL, "game over", r"\bgame\s*over\b"),
    (CRITICAL, "no way back", r"\b(?:we|it)'?s\s+(?:not\s+)?(?:comes?\s+back|over for us)\b"),
    (ALERT, "cooked or screwed", r"\b(?:cooked|screwed|doomed)\b"),
    (ALERT, "declared over", r"\b(?:it'?s|its|that'?s)\s+(?:all\s+|so\s+|pretty\s+)?over\b"),
    (ALERT, "good game", r"\bggs?\b"),
    (ALERT, "rip", r"\brip\b"),
    (ALERT, "self reported down", r"\b(?:i'?m|im|i am)\s+(?:down|gone|out)\b"),
    (
        ALERT,
        "resources gone",
        r"\b(?:out of|no|zero|low on|need)\s+(?:heals?|health|hp|ammo|mana|shields?)\b",
    ),
    (ALERT, "near death", r"\b(?:one[- ]shot|almost dead|nearly dead|half health|red hp|low hp)\b"),
    (ALERT, "losing", r"\b(?:we'?re|we are|losing|losing this|gonna lose|going to lose)\b"),
    (ALERT, "respawn", r"\brespawn(?:ing)?\b"),
    (ALERT, "mentions death", r"\bdead\b"),
)

_COMPILED_RULES = tuple(
    (severity, reason, re.compile(pattern, re.IGNORECASE)) for severity, reason, pattern in _FLAG_RULES
)


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str
    text: str


@dataclass(frozen=True)
class Flag:
    start: float
    speaker: str
    quote: str
    phrase: str
    severity: str
    reason: str


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return re.sub(r"\s+", " ", text).strip()


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def merge_segments(segments: list[Segment], *, join_gap: float = 1.5) -> list[Segment]:
    merged: list[Segment] = []
    for segment in sorted(segments, key=lambda item: item.start):
        if not segment.text.strip():
            continue
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous.speaker == segment.speaker
            and segment.start - previous.end <= join_gap
        ):
            merged[-1] = Segment(
                start=previous.start,
                end=max(previous.end, segment.end),
                speaker=previous.speaker,
                text=f"{previous.text.rstrip()} {segment.text.strip()}",
            )
        else:
            merged.append(
                Segment(
                    start=segment.start,
                    end=segment.end,
                    speaker=segment.speaker,
                    text=segment.text.strip(),
                )
            )
    return merged


def render_transcript(segments: list[Segment]) -> str:
    return "\n".join(
        f"[{format_timestamp(segment.start)}] {segment.speaker}: {segment.text}" for segment in segments
    )


def detect_flags(segments: list[Segment], extra_phrases: tuple[str, ...] = ()) -> list[Flag]:
    flags: list[Flag] = []

    for segment in segments:
        haystack = normalize(segment.text)
        for severity, reason, pattern in _COMPILED_RULES:
            match = pattern.search(haystack)
            if match:
                flags.append(
                    Flag(
                        start=segment.start,
                        speaker=segment.speaker,
                        quote=segment.text.strip(),
                        phrase=match.group(0).strip(),
                        severity=severity,
                        reason=reason,
                    )
                )
                break
        else:
            for phrase in extra_phrases:
                if normalize(phrase) and normalize(phrase) in haystack:
                    flags.append(
                        Flag(
                            start=segment.start,
                            speaker=segment.speaker,
                            quote=segment.text.strip(),
                            phrase=phrase,
                            severity=CRITICAL,
                            reason="custom flag",
                        )
                    )
                    break

    return flags


def merge_flags(detected: list[Flag], reported: list[dict[str, Any]], *, tolerance: float = 5.0) -> list[dict]:
    merged: list[dict] = [
        {
            "start": flag.start,
            "speaker": flag.speaker,
            "quote": flag.quote,
            "severity": flag.severity,
            "reason": flag.reason,
        }
        for flag in detected
    ]

    for entry in reported:
        if not isinstance(entry, dict):
            continue
        quote = str(entry.get("quote") or "").strip()
        if not quote:
            continue
        start = _parse_timestamp(entry.get("time"))
        duplicate = any(
            abs(item["start"] - start) <= tolerance
            and (quote[:24].lower() in item["quote"].lower() or item["quote"][:24].lower() in quote.lower())
            for item in merged
        )
        if duplicate:
            continue
        merged.append(
            {
                "start": start,
                "speaker": str(entry.get("speaker") or "unknown"),
                "quote": quote,
                "severity": str(entry.get("severity") or ALERT),
                "reason": str(entry.get("why") or "model reported"),
            }
        )

    return sorted(merged, key=lambda item: item["start"])


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip()
    if not text:
        return 0.0
    parts = [part for part in re.split(r"[:.]", text) if part.isdigit()]
    total = 0.0
    for index, part in enumerate(reversed(parts[:3])):
        total += int(part) * (60**index)
    return total


SYSTEM_PROMPT = (
    "You take notes for a private Discord call between friends who game together. "
    "One participant has zero listening comprehension, so notes are blunt, literal and concrete: "
    "plain sentences, no idioms, no softening. You never drop a death, a loss, or a decision. "
    "Reply with a single JSON object and nothing else."
)

_SCHEMA = (
    "{\n"
    '  "summary": ["short factual bullets"],\n'
    '  "flags": [{"time": "H:MM:SS", "speaker": "name", "quote": "exact words", "why": "what happened"}],\n'
    '  "decisions": ["what was decided"],\n'
    '  "actions": [{"owner": "name", "action": "what they must do"}],\n'
    '  "plain_language": ["one blunt sentence the friend can act on"]\n'
    "}"
)

_RULES = (
    "Rules:\n"
    "- Add a flag every time someone says they died, are dead, got wiped, are cooked, lost, or the game is over.\n"
    "- Quote flags verbatim from the transcript; never paraphrase a quote.\n"
    "- Use call-relative timestamps in H:MM:SS from the transcript lines.\n"
    "- If a section has nothing, return an empty list.\n"
)


def build_map_prompt(transcript: str, chunk_note: str = "") -> str:
    return (
        f"{chunk_note}TRANSCRIPT:\n{transcript}\n\n"
        f"Return JSON in exactly this shape:\n{_SCHEMA}\n\n{_RULES}"
    )


def build_reduce_prompt(partials: list[dict[str, Any]], detected_flags: list[dict]) -> str:
    return (
        "Partial notes extracted from consecutive parts of one call:\n"
        f"{json.dumps(partials, ensure_ascii=False)}\n\n"
        "Death/loss moments already confirmed from the transcript by exact phrase matching "
        "(these must all survive):\n"
        f"{json.dumps(detected_flags, ensure_ascii=False)}\n\n"
        f"Merge everything into one set of notes. Return JSON in exactly this shape:\n{_SCHEMA}\n\n{_RULES}"
    )


def chunk_transcript(transcript: str, *, max_chars: int = 12000) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    size = 0

    for line in transcript.splitlines():
        if size + len(line) + 1 > max_chars and current:
            chunks.append("\n".join(current))
            current = []
            size = 0
        current.append(line)
        size += len(line) + 1

    if current:
        chunks.append("\n".join(current))
    return chunks


async def summarize(
    client: MistralClient,
    *,
    transcript: str,
    detected_flags: list[dict],
    participants: list[str],
    max_chars: int = 12000,
) -> dict[str, Any]:
    chunks = chunk_transcript(transcript, max_chars=max_chars)
    header = f"This call is between: {', '.join(participants) or 'unknown participants'}.\n"

    if len(chunks) <= 1:
        return await _ask(client, build_map_prompt(transcript, header))

    partials = await asyncio.gather(
        *(
            _ask(client, build_map_prompt(chunk, f"{header}This is part {index + 1} of {len(chunks)}.\n"))
            for index, chunk in enumerate(chunks)
        )
    )
    return await _ask(client, build_reduce_prompt(partials, detected_flags))


async def _ask(client: MistralClient, prompt: str) -> dict[str, Any]:
    try:
        return await client.chat_json(system=SYSTEM_PROMPT, user=prompt)
    except MistralError:
        return await client.chat_json(
            system=SYSTEM_PROMPT,
            user=f"{prompt}\n\nYour previous reply was not valid JSON. Reply with JSON only.",
        )


def render_notes_markdown(
    *,
    title: str,
    participants: list[str],
    duration: str,
    flags: list[dict],
    notes: dict[str, Any] | None,
    note: str = "",
) -> str:
    lines = [f"# {title}", "", f"Participants: {', '.join(participants) or 'unknown'}  ", f"Duration: {duration}  ", ""]
    if note:
        lines.append(note)
        lines.append("")

    lines.append(f"## Flagged moments ({len(flags)})")
    if flags:
        for flag in flags:
            marker = "🚨" if flag["severity"] == CRITICAL else "⚠️"
            lines.append(
                f"- {marker} **{format_timestamp(flag['start'])} · {flag['speaker']}** — "
                f"\"{flag['quote']}\" — *{flag['reason']}*"
            )
    else:
        lines.append("- Nothing flagged.")
    lines.append("")

    if notes:
        for heading, key in (
            ("TL;DR", "summary"),
            ("Plain English (what happened / what you owe)", "plain_language"),
            ("Decisions", "decisions"),
        ):
            values = [str(item) for item in notes.get(key) or [] if str(item).strip()]
            lines.append(f"## {heading}")
            if values:
                lines.extend(f"- {value}" for value in values)
            else:
                lines.append("- Nothing recorded.")
            lines.append("")

        actions = [item for item in notes.get("actions") or [] if isinstance(item, dict)]
        lines.append("## Action items")
        if actions:
            for item in actions:
                owner = str(item.get("owner") or "unassigned")
                lines.append(f"- **{owner}** — {item.get('action') or ''}")
        else:
            lines.append("- Nothing assigned.")
        lines.append("")

    return "\n".join(lines)
