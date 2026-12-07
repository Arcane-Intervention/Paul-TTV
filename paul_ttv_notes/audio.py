from __future__ import annotations

import array
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

DISCORD_RATE = 48_000
DISCORD_CHANNELS = 2
TARGET_RATE = 16_000
SAMPLE_WIDTH = 2
DOWNSAMPLE = DISCORD_RATE // TARGET_RATE


def pcm48k_stereo_to_pcm16k_mono(pcm: bytes) -> tuple[bytes, int]:
    """Average both channels and decimate 48 kHz to 16 kHz. Returns (pcm, peak)."""
    usable = len(pcm) - (len(pcm) % (SAMPLE_WIDTH * DISCORD_CHANNELS))
    if usable <= 0:
        return b"", 0

    source = array.array("h")
    source.frombytes(pcm[:usable])
    if sys.byteorder == "big":
        source.byteswap()

    frames = len(source) // DISCORD_CHANNELS
    output = array.array("h")
    peak = 0
    for index in range(0, frames - (frames % DOWNSAMPLE), DOWNSAMPLE):
        total = 0
        for offset in range(DOWNSAMPLE):
            position = (index + offset) * DISCORD_CHANNELS
            total += source[position] + source[position + 1]
        value = total // (DOWNSAMPLE * DISCORD_CHANNELS)
        peak = max(peak, abs(value))
        output.append(value)

    if sys.byteorder == "big":
        output.byteswap()

    return output.tobytes(), peak


def pcm_duration(pcm: bytes) -> float:
    return len(pcm) / (TARGET_RATE * SAMPLE_WIDTH)


def silence(seconds: float) -> bytes:
    return b"\x00" * int(seconds * TARGET_RATE) * SAMPLE_WIDTH


def write_wav(path: Path, pcm: bytes, rate: int = TARGET_RATE) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(rate)
        handle.writeframes(pcm)


def read_wav_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as handle:
        return handle.readframes(handle.getnframes())


@dataclass(frozen=True)
class Utterance:
    path: Path
    user_id: int
    name: str
    start: float
    duration: float


@dataclass(frozen=True)
class Batch:
    user_id: int
    name: str
    start: float
    pcm: bytes

    @property
    def duration(self) -> float:
        return pcm_duration(self.pcm)


def build_batches(
    utterances: list[Utterance],
    *,
    max_seconds: float = 90.0,
    max_gap: float = 5.0,
) -> list[Batch]:
    """Join each speaker's utterances into batches that keep their original timing."""
    batches: list[Batch] = []

    for utterance in sorted(utterances, key=lambda item: (item.user_id, item.start)):
        pcm = read_wav_pcm(utterance.path)
        if not pcm:
            continue

        current = batches[-1] if batches else None
        fits = (
            current is not None
            and current.user_id == utterance.user_id
            and utterance.start - (current.start + current.duration) <= max_gap
            and utterance.start + utterance.duration - current.start <= max_seconds
        )

        if fits and current is not None:
            gap = max(0.0, utterance.start - (current.start + current.duration))
            batches[-1] = Batch(
                user_id=current.user_id,
                name=current.name,
                start=current.start,
                pcm=current.pcm + silence(gap) + pcm,
            )
        else:
            batches.append(
                Batch(
                    user_id=utterance.user_id,
                    name=utterance.name,
                    start=utterance.start,
                    pcm=pcm,
                )
            )

    return batches
