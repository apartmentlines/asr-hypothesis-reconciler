"""Behavioral regression checks for ordered streaming and bounded alignment."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from asr_hypothesis_reconciler import (
    BridgeAdapter,
    RecognitionEvent,
    TranscriptAssembler,
    Word,
)


def event(n: int, text: str, **options: Any) -> RecognitionEvent:
    """:return: A fresh scoped bridge hypothesis with overridable metadata."""
    return replace(
        RecognitionEvent(
            "s", str(n), n, text, semantics="snapshot", segment_id=0, scope="segment"
        ),
        **options,
    )


def test_snapshot_local_agreement_and_final_authority() -> None:
    """Two interims may agree and still be overridden by the authoritative final."""
    assembler = TranscriptAssembler()
    assert assembler.observe(event(1, "I need to")) == "I need to"
    assert not assembler.stable_preview()
    assert assembler.observe(event(2, "I need to go")) == "I need to go"
    assert assembler.stable_preview() == "I need to"
    assembler.observe(event(3, "I need to go", kind="final"))
    assembler.observe(event(4, "a blue car", segment_id=1))
    final = event(5, "a black car", kind="final", segment_id=1)
    for delivery in [
        final,
        final,
        replace(final, sequence=6),
        event(7, "late", segment_id=1),
    ]:
        assembler.observe(delivery)
    assert assembler.text() == "I need to go a black car"
    assert "a blue car" in assembler.verification_evidence().alternatives
    assert not assembler.finish().incomplete


def test_whole_capture_authority_and_stale_input() -> None:
    """A complete final replaces covered segments, including a pending tail."""
    assembler = TranscriptAssembler()
    assembler.observe(event(1, "incorrect", kind="final"))
    assembler.observe(event(2, "now", segment_id=1))
    assembler.observe(
        event(3, "correct", kind="final", scope="capture", segment_id=None)
    )
    assembler.observe(event(4, "late", segment_id=2))
    assert assembler.finish().text == "correct"


@pytest.mark.parametrize(
    ("before", "after", "expected", "uncertain"),
    [
        (
            "I need to check the apartment",
            "to inspect the apartment tomorrow",
            "I need to inspect the apartment tomorrow",
            False,
        ),
        ("very", "very good", "very very good", True),
        ("go go", "go home", "go go go home", True),
        ("the blue car", "blue car arrived", "the blue car arrived", False),
        ("one two", "three four", "one two three four", True),
    ],
)
def test_overlap(before: str, after: str, expected: str, uncertain: bool) -> None:
    """Prefer bounded lexical agreement, retaining ambiguous repetitions."""
    assembler = TranscriptAssembler()
    assembler.observe(event(1, before, semantics="window"))
    assembler.observe(event(2, after, semantics="window", kind="final"))
    result = assembler.finish()
    assert result.text == expected
    assert result.uncertain == uncertain
    assert set(result.text.split()) <= set((before + " " + after).split())


def test_window_shift_and_disjoint_positions() -> None:
    """Do not confuse a repeated word with the same word on another clock."""
    first = event(
        1, "very", semantics="window", words=(Word("very", 0, 100),), arrival_ms=2000
    )
    for shift, expected in [(0, "very"), (500, "very very")]:
        assembler = TranscriptAssembler()
        assembler.observe(first)
        second = replace(first, sequence=2, event_id="next", kind="final").shifted(
            shift
        )
        assert second.arrival_ms == 2000
        assembler.observe(second)
        assert assembler.finish().text == expected


def test_flush_gaps_and_foreign_events() -> None:
    """EOS is not a final. Retain missing coverage and explicit sequence gaps."""
    assembler = TranscriptAssembler()
    assembler.observe(event(1, "very very good"))
    assembler.observe(event(2, "foreign", session_id="other"))
    assembler.observe(event(3, "", kind="boundary"))
    assembler.observe(event(2, "stale"))
    assembler.observe(event(4, "", kind="complete"))
    assembler.observe(event(5, "ignored"))
    result = assembler.finish()
    assert result.text == "very very good"
    assert result.incomplete and result.gaps == 1
    assert assembler.segments[0].provisional
    assert result == assembler.finish()


def test_deltas_revision_and_verification() -> None:
    """Fragments append exactly once and only targeted revisions may reopen."""
    assembler = TranscriptAssembler()
    assembler.observe(event(1, "no", semantics="delta"))
    assembler.observe(event(2, "w", semantics="delta", kind="final"))
    assembler.observe(event(3, "later", kind="final", segment_id=1))
    assembler.observe(
        event(4, "right now", semantics="revision", replaces_sequence=2, kind="final")
    )
    assert assembler.text() == "right now later"
    assert assembler.verification_evidence().alternatives == ("now",)


def test_missing_final_and_reset() -> None:
    """Preserve the last meaningful interim even after a punctuation-only closure."""
    assembler = TranscriptAssembler()
    assembler.observe(event(1, "don't transfer"))
    assembler.observe(event(2, "...", kind="final"))
    assert assembler.finish().incomplete
    assert assembler.text() == "don't transfer"
    assembler.reset()
    assembler.observe(event(1, "another call"))
    assert assembler.finish().text == "another call"


def test_adapter_missing_timing_and_non_monotonic_offsets() -> None:
    """No timestamp may be fabricated from progress or synthetic padding."""
    raw = dict(
        v=1,
        type="hypothesis",
        capture_id="c",
        stream_id="s",
        sequence=1,
        transcript="one two",
        is_final=False,
        scope="segment",
        segment_id=0,
        operation="snapshot",
        time_origin="capture_start",
        audio_received_ms=300,
        audio_processed_ms=350,
        arrival_ms=999,
        timing_kind="word_interval",
        alternatives=[
            dict(
                transcript="one two",
                words=[
                    dict(text="one", start_ms=0, end_ms=120),
                    dict(text="two", start_ms=200, end_ms=360),
                ],
            )
        ],
    )
    observed = BridgeAdapter.parse(raw)
    assert observed.words == (Word("one", 0, 120), Word("two"))
    assert not BridgeAdapter.parse(raw, timing=False).words
    assert observed.audio_end_ms is None
    with pytest.raises(ValueError):
        BridgeAdapter.parse(dict(raw, v=2))


def test_long_stream_tail_and_final_override() -> None:
    """The decoder may only revise the last bounded tail of a rolling window."""
    assembler = TranscriptAssembler()
    for i in range(1, 201):
        assembler.observe(event(i, f"w{i} x{i} y{i}", semantics="window"))
    assert assembler.finish().text == " ".join(f"w{i} x{i} y{i}" for i in range(1, 201))
    assembler.reset()
    assembler.observe(event(1, "word " * 100, semantics="window"))
    assembler.observe(event(2, "replacement", kind="final"))
    assert assembler.finish().text == "replacement"


def test_tree_cannot_change_segment_snapshots_or_known_disjoint_audio() -> None:
    """Even a strongly biased candidate scorer is outside authoritative updates."""
    from asr_hypothesis_reconciler import TreeScorer

    scorer = TreeScorer([[0, 0.0, -8.0, 8.0]], 0.1)
    assembler = TranscriptAssembler(scorer=scorer)
    assembler.observe(event(1, "I need the blue car"))
    assembler.observe(event(2, "a black car", kind="final"))
    result = assembler.finish()
    assert result.text == "a black car" and not result.learned_decisions
    assembler.reset()
    assembler.observe(event(1, "call again", semantics="window", audio_end_ms=500))
    assembler.observe(
        event(2, "again please", semantics="window", audio_start_ms=500, kind="final")
    )
    result = assembler.finish()
    assert result.text == "call again again please" and not result.learned_decisions


def test_window_end_omission_preserves_supported_words() -> None:
    """A clipped revision does not prove a missing suffix was retracted."""
    assembler = TranscriptAssembler()
    assembler.observe(event(1, "go home now", semantics="window"))
    assembler.observe(event(2, "go home", semantics="window", kind="final"))
    assert assembler.finish().text == "go home now"


def test_acoustic_drift_is_not_a_competing_reading() -> None:
    """Moving a word onset cannot be interpreted as a change of intent."""
    assembler = TranscriptAssembler()
    assembler.observe(
        event(1, "do not", words=(Word("do", 0, 80), Word("not", 80, 160)))
    )
    assembler.observe(
        event(
            2,
            "do not call",
            kind="final",
            words=(Word("do", 80, 160), Word("not", 240, 320), Word("call", 400, 560)),
        )
    )
    assert not assembler.verification_evidence().alternatives


def test_long_text_only_growth_and_anonymous_windows() -> None:
    """Cumulative text arriving through a window API must not duplicate frozen output."""
    assembler = TranscriptAssembler()
    phrase = " ".join(f"word{i}" for i in range(80))
    assembler.accept(phrase, False)
    assert assembler.active_tokens == 24
    assembler.accept(phrase + " last", True)
    assert assembler.text() == phrase + " last"
    assembler.reset()
    for sequence, text in enumerate(["my first sentence", "another phrase"], 1):
        assembler.observe(
            RecognitionEvent("s", str(sequence), sequence, text, "final", "window")
        )
    assert assembler.finish().text == "my first sentence another phrase"


@pytest.mark.parametrize("timing", [False, True])
def test_bundled_rankers_and_fallback(timing: bool) -> None:
    """Read the portable model and exercise an uncertain constrained seam."""
    from asr_hypothesis_reconciler import TreeScorer

    model = TreeScorer.bundled(timing=timing)
    assert 0 < model.predict((0.0,) * 17) < 1
    assembler = TranscriptAssembler(timing=timing, scorer=model)
    assembler.observe(event(1, "please come home", semantics="window"))
    assembler.observe(event(2, "home tomorrow", semantics="window", kind="final"))
    assert assembler.finish().text in {
        "please come home tomorrow",
        "please come home home tomorrow",
    }
