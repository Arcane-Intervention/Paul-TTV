from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import array

from paul_ttv_notes.recorder import SessionSink


def stereo_pcm(frames: int, amplitude: int) -> bytes:
    samples = array.array("h")
    for _ in range(frames):
        samples.append(amplitude)
        samples.append(amplitude)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


FRAME_SECONDS = 0.02
FRAME_SAMPLES = int(48_000 * FRAME_SECONDS)


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def user(user_id: int = 1, name: str = "Paul"):
    return SimpleNamespace(id=user_id, display_name=name)


def frame(amplitude: int = 3000) -> SimpleNamespace:
    return SimpleNamespace(pcm=stereo_pcm(FRAME_SAMPLES, amplitude))


def speak(sink: SessionSink, clock: FakeClock, speaker, seconds: float, amplitude: int = 3000) -> None:
    for _ in range(int(seconds / FRAME_SECONDS)):
        sink.write(speaker, frame(amplitude))
        clock.advance(FRAME_SECONDS)


def test_utterances_split_on_silence_gap(tmp_path) -> None:
    clock = FakeClock()
    sink = SessionSink(tmp_path, clock=clock)
    speaker = user()

    speak(sink, clock, speaker, 0.4)
    clock.advance(2.0)
    speak(sink, clock, speaker, 0.4)
    sink.cleanup()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    entries = manifest["utterances"]

    assert len(entries) == 2
    assert entries[0]["start"] == 0.0
    assert entries[1]["start"] > 2.0
    assert entries[0]["name"] == "Paul"
    assert all((tmp_path / "audio" / entry["path"]).exists() for entry in entries)


def test_short_utterance_is_dropped(tmp_path) -> None:
    clock = FakeClock()
    sink = SessionSink(tmp_path, clock=clock)

    sink.write(user(), frame())
    clock.advance(FRAME_SECONDS)
    sink.cleanup()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["utterances"] == []
    assert manifest["dropped"] == 1
    assert list((tmp_path / "audio").iterdir()) == []


def test_silent_audio_is_dropped(tmp_path) -> None:
    clock = FakeClock()
    sink = SessionSink(tmp_path, clock=clock)

    for _ in range(60):
        sink.write(user(), frame(amplitude=5))
        clock.advance(FRAME_SECONDS)
    sink.cleanup()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["utterances"] == []


def test_cleanup_is_idempotent_and_signals_waiters(tmp_path) -> None:
    sink = SessionSink(tmp_path)

    sink.cleanup()
    sink.cleanup()

    assert sink.wait(1.0) is True
    assert (tmp_path / "manifest.json").exists()


def test_long_utterance_is_rotated(tmp_path) -> None:
    clock = FakeClock()
    sink = SessionSink(tmp_path, clock=clock)

    for _ in range(3000):
        sink.write(user(), frame())
        clock.advance(FRAME_SECONDS)
    sink.cleanup()

    entries = json.loads((tmp_path / "manifest.json").read_text())["utterances"]
    assert len(entries) >= 2
    assert all(entry["duration"] <= 45.5 for entry in entries)


def test_unknown_user_is_ignored(tmp_path) -> None:
    sink = SessionSink(tmp_path)

    sink.write(None, frame())
    sink.cleanup()

    assert json.loads((tmp_path / "manifest.json").read_text())["utterances"] == []
