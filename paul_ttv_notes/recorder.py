from __future__ import annotations

import json
import logging
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from discord.ext import voice_recv

from .audio import SAMPLE_WIDTH, TARGET_RATE, pcm48k_stereo_to_pcm16k_mono

log = logging.getLogger(__name__)

MIN_UTTERANCE_SECONDS = 0.30
SILENCE_GAP_SECONDS = 0.80
MAX_UTTERANCE_SECONDS = 45.0
MIN_PEAK = 250


@dataclass
class _OpenUtterance:
    path: Path
    handle: object
    start: float
    last_end: float
    peak: int


class SessionSink(voice_recv.AudioSink):
    """Stores each speaker's audio as timestamped wav files, one per utterance."""

    def __init__(self, session_dir: Path, *, clock=time.monotonic) -> None:
        super().__init__()
        self.session_dir = Path(session_dir)
        self.audio_dir = self.session_dir / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.started_at = clock()
        self.utterances: list[dict] = []
        self.dropped = 0
        self.finished = threading.Event()
        self._open: dict[int, _OpenUtterance] = {}
        self._names: dict[int, str] = {}
        self._cleaned = False

    def wants_opus(self) -> bool:
        return False

    def write(self, user, data) -> None:
        if user is None or not data.pcm:
            return

        pcm, peak = pcm48k_stereo_to_pcm16k_mono(data.pcm)
        if not pcm:
            return

        user_id = user.id
        self._names[user_id] = getattr(user, "display_name", None) or str(user_id)

        offset = self.clock() - self.started_at
        frame_end = offset + len(pcm) / (TARGET_RATE * SAMPLE_WIDTH)

        open_utterance = self._open.get(user_id)
        if open_utterance is not None and (
            offset - open_utterance.last_end > SILENCE_GAP_SECONDS
            or frame_end - open_utterance.start > MAX_UTTERANCE_SECONDS
        ):
            self._close(user_id)
            open_utterance = None

        if open_utterance is None:
            open_utterance = self._start(user_id, offset)

        open_utterance.handle.writeframes(pcm)
        open_utterance.last_end = frame_end
        open_utterance.peak = max(open_utterance.peak, peak)

    def _start(self, user_id: int, start: float) -> _OpenUtterance:
        path = self.audio_dir / f"{int(start * 1000):09d}-{user_id}.wav"
        handle = wave.open(str(path), "wb")
        handle.setnchannels(1)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(TARGET_RATE)
        entry = _OpenUtterance(path=path, handle=handle, start=start, last_end=start, peak=0)
        self._open[user_id] = entry
        return entry

    def _close(self, user_id: int) -> None:
        entry = self._open.pop(user_id, None)
        if entry is None:
            return

        try:
            entry.handle.close()
        except Exception:
            log.warning("could not close %s", entry.path, exc_info=True)

        duration = entry.last_end - entry.start
        if duration < MIN_UTTERANCE_SECONDS or entry.peak < MIN_PEAK:
            entry.path.unlink(missing_ok=True)
            self.dropped += 1
            return

        self.utterances.append(
            {
                "path": entry.path.name,
                "user_id": user_id,
                "name": self._names.get(user_id, str(user_id)),
                "start": round(entry.start, 3),
                "duration": round(duration, 3),
            }
        )

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True

        for user_id in list(self._open):
            self._close(user_id)

        manifest = {
            "utterances": sorted(self.utterances, key=lambda item: item["start"]),
            "dropped": self.dropped,
        }
        (self.session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.finished.set()

    def wait(self, timeout: float = 30.0) -> bool:
        return self.finished.wait(timeout)
