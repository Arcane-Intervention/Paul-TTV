from __future__ import annotations

from paul_ttv_notes.mistral_api import MistralError, parse_json_object
from paul_ttv_notes.notes import (
    ALERT,
    CRITICAL,
    Segment,
    chunk_transcript,
    detect_flags,
    format_timestamp,
    merge_flags,
    merge_segments,
    render_notes_markdown,
    render_transcript,
)


def segment(text: str, start: float = 0.0, speaker: str = "Paul") -> Segment:
    return Segment(start=start, end=start + 2.0, speaker=speaker, text=text)


def test_flags_exact_phrases_the_user_called_out() -> None:
    flags = detect_flags([segment("ok i died", start=10.0)])

    assert len(flags) == 1
    assert flags[0].severity == CRITICAL
    assert flags[0].reason == "someone said they died"
    assert flags[0].start == 10.0


def test_flags_we_are_dead_with_curly_apostrophe() -> None:
    flags = detect_flags([segment("we\u2019re dead")])

    assert len(flags) == 1
    assert flags[0].severity == CRITICAL
    assert flags[0].reason == "group declared dead"


def test_flags_we_are_so_dead_and_cooked() -> None:
    assert detect_flags([segment("we are so dead")])[0].severity == CRITICAL
    assert detect_flags([segment("we're cooked")])[0].severity == CRITICAL
    assert detect_flags([segment("i'm dead")])[0].severity == CRITICAL


def test_flags_wipe_and_gg() -> None:
    assert detect_flags([segment("we got wiped")])[0].reason == "wipe"
    assert detect_flags([segment("gg")])[0].severity == ALERT


def test_flags_third_person_death_callout() -> None:
    flags = detect_flags([segment("he's dead, he's dead")])

    assert flags[0].severity == CRITICAL
    assert flags[0].reason == "death callout about another player"


def test_bare_dead_mention_is_still_flagged() -> None:
    flags = detect_flags([segment("the boss is dead")])

    assert len(flags) == 1
    assert flags[0].severity == ALERT
    assert flags[0].reason == "mentions death"


def test_negated_death_is_flagged_as_mention_only() -> None:
    flags = detect_flags([segment("i'm not dead")])

    assert len(flags) == 1
    assert flags[0].severity == ALERT


def test_ordinary_speech_is_not_flagged() -> None:
    for text in ("the diet is fine", "i need to deadlift later", "deadline is friday"):
        assert detect_flags([segment(text)]) == [], text


def test_only_one_flag_per_segment() -> None:
    flags = detect_flags([segment("ok i died and we're dead and gg")])

    assert len(flags) == 1
    assert flags[0].severity == CRITICAL


def test_custom_extra_flags() -> None:
    flags = detect_flags([segment("that was tragic")], extra_phrases=("tragic",))

    assert len(flags) == 1
    assert flags[0].reason == "custom flag"
    assert flags[0].severity == CRITICAL


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "0:00:00"
    assert format_timestamp(3661) == "1:01:01"
    assert format_timestamp(-4) == "0:00:00"


def test_merge_segments_same_speaker_and_gap() -> None:
    merged = merge_segments(
        [
            Segment(start=0.0, end=2.0, speaker="Paul", text="i died"),
            Segment(start=2.5, end=3.0, speaker="Paul", text="again"),
            Segment(start=9.0, end=10.0, speaker="Paul", text="hello"),
            Segment(start=10.2, end=11.0, speaker="Arcane", text="hi"),
        ]
    )

    assert len(merged) == 3
    assert merged[0].text == "i died again"
    assert merged[0].end == 3.0
    assert merged[2].speaker == "Arcane"


def test_merge_segments_drops_blank_text() -> None:
    assert merge_segments([Segment(start=0.0, end=1.0, speaker="Paul", text="   ")]) == []


def test_render_transcript() -> None:
    transcript = render_transcript([segment("ok i died", start=65.0)])

    assert transcript == "[0:01:05] Paul: ok i died"


def test_merge_flags_dedupes_model_reports_close_to_detected_flags() -> None:
    detected = detect_flags([segment("ok i died", start=12.0)])
    merged = merge_flags(
        detected,
        [{"time": "0:00:14", "speaker": "Paul", "quote": "ok I died", "why": "player died"}],
    )

    assert len(merged) == 1


def test_merge_flags_keeps_model_only_flags() -> None:
    merged = merge_flags(
        [],
        [{"time": "0:01:00", "speaker": "Arcane", "quote": "we are going to lose this map", "why": "loss"}],
    )

    assert len(merged) == 1
    assert merged[0]["start"] == 60.0
    assert merged[0]["severity"] == ALERT


def test_merge_flags_ignores_malformed_entries() -> None:
    merged = merge_flags([], [{"time": "0:00:01"}, "nonsense", {"quote": "  "}])

    assert merged == []


def test_chunk_transcript_respects_limit() -> None:
    transcript = "\n".join(f"[0:00:{index:02d}] Paul: line {index}" for index in range(200))

    chunks = chunk_transcript(transcript, max_chars=500)

    assert len(chunks) > 1
    assert all(len(chunk) <= 500 for chunk in chunks)
    assert "\n".join(chunks) == transcript


def test_render_notes_markdown_contains_flags_and_sections() -> None:
    detected = detect_flags([segment("ok i died", start=12.0)])
    flags = merge_flags(detected, [])

    markdown = render_notes_markdown(
        title="Call notes — test",
        participants=["Paul", "Arcane"],
        duration="12m 05s",
        flags=flags,
        notes={
            "summary": ["Paul died first."],
            "plain_language": ["Paul died at 0:00:12."],
            "decisions": ["Switch to the other objective."],
            "actions": [{"owner": "Paul", "action": "buy heals"}],
        },
    )

    assert "# Call notes — test" in markdown
    assert "Flagged moments (1)" in markdown
    assert 'ok i died' in markdown
    assert "0:00:12 · Paul" in markdown
    assert "**Paul** — buy heals" in markdown
    assert "Participants: Paul, Arcane" in markdown


def test_render_notes_markdown_without_summary() -> None:
    markdown = render_notes_markdown(
        title="Call notes",
        participants=[],
        duration="1m 00s",
        flags=[],
        notes=None,
        note="Summary unavailable.",
    )

    assert "Nothing flagged." in markdown
    assert "Summary unavailable." in markdown
    assert "## TL;DR" not in markdown


def test_parse_json_object_handles_code_fences() -> None:
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('here you go: {"a": 2} thanks') == {"a": 2}


def test_parse_json_object_rejects_garbage() -> None:
    for payload in ("no json here", "{broken", "[1, 2]"):
        try:
            parse_json_object(payload)
        except MistralError:
            continue
        raise AssertionError(f"expected failure for {payload}")
