from __future__ import annotations

import array
import sys

import pytest

from paul_ttv_notes.audio import (
    TARGET_RATE,
    Utterance,
    build_batches,
    pcm48k_stereo_to_pcm16k_mono,
    pcm_duration,
    silence,
    write_wav,
)


def stereo_pcm(frames: int, left: int, right: int | None = None) -> bytes:
    right = left if right is None else right
    samples = array.array("h")
    for _ in range(frames):
        samples.append(left)
        samples.append(right)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def test_downsample_ratio_and_mono_average() -> None:
    pcm = stereo_pcm(960, left=1000, right=3000)

    converted, peak = pcm48k_stereo_to_pcm16k_mono(pcm)

    samples = array.array("h")
    samples.frombytes(converted)
    if sys.byteorder == "big":
        samples.byteswap()

    assert len(samples) == 320
    assert all(value == 2000 for value in samples)
    assert peak == 2000


def test_silence_has_no_peak() -> None:
    converted, peak = pcm48k_stereo_to_pcm16k_mono(stereo_pcm(960, 0))
    assert peak == 0
    assert len(converted) == 320 * 2


def test_odd_trailing_bytes_are_ignored() -> None:
    converted, _ = pcm48k_stereo_to_pcm16k_mono(stereo_pcm(960, 500) + b"\x01\x02\x03")
    assert len(converted) == 320 * 2


def test_empty_input() -> None:
    assert pcm48k_stereo_to_pcm16k_mono(b"") == (b"", 0)


def test_pcm_duration_and_silence() -> None:
    assert pcm_duration(silence(1.5)) == pytest.approx(1.5)


def make_utterance(tmp_path, name: str, start: float, seconds: float) -> Utterance:
    path = tmp_path / name
    write_wav(path, silence(seconds))
    return Utterance(path=path, user_id=1, name="Paul", start=start, duration=seconds)


def test_batches_merge_nearby_utterances_and_keep_timing(tmp_path) -> None:
    utterances = [
        make_utterance(tmp_path, "a.wav", 0.0, 1.0),
        make_utterance(tmp_path, "b.wav", 3.0, 1.0),
    ]

    batches = build_batches(utterances, max_gap=5.0, max_seconds=90.0)

    assert len(batches) == 1
    assert batches[0].start == 0.0
    assert batches[0].duration == pytest.approx(4.0)


def test_batches_split_on_large_gap(tmp_path) -> None:
    utterances = [
        make_utterance(tmp_path, "a.wav", 0.0, 1.0),
        make_utterance(tmp_path, "b.wav", 30.0, 1.0),
    ]

    batches = build_batches(utterances, max_gap=5.0)

    assert [batch.start for batch in batches] == [0.0, 30.0]


def test_batches_split_on_duration_cap(tmp_path) -> None:
    utterances = [
        make_utterance(tmp_path, "a.wav", 0.0, 10.0),
        make_utterance(tmp_path, "b.wav", 10.5, 10.0),
        make_utterance(tmp_path, "c.wav", 21.0, 10.0),
    ]

    batches = build_batches(utterances, max_gap=5.0, max_seconds=25.0)

    assert len(batches) == 2
    assert batches[0].duration == pytest.approx(20.5)


def test_batches_keep_speakers_separate(tmp_path) -> None:
    first = make_utterance(tmp_path, "a.wav", 0.0, 1.0)
    second = Utterance(path=first.path, user_id=2, name="Arcane", start=1.2, duration=1.0)

    batches = build_batches([first, second])

    assert len(batches) == 2
    assert {batch.user_id for batch in batches} == {1, 2}


def test_target_rate_is_mistral_friendly() -> None:
    assert TARGET_RATE == 16_000
