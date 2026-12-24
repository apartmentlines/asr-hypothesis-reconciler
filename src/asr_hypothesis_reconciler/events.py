"""Normalize ordered bridge evidence while keeping source and callback clocks separate."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any, Literal, Protocol

Scope = Literal["segment", "capture", "unknown"]
Semantics = Literal["snapshot", "delta", "window", "unknown", "revision"]
Kind = Literal["partial", "final", "boundary", "complete", "cancelled", "error"]
SegmentId = str | int | None


class Span(Protocol):
    """Map a capture interval onto an uninterrupted source clock."""

    def locate(self, start_ms: float, end_ms: float | None = None) -> float | None:
        """:return: Source milliseconds or no evidence for a gap."""
        ...


def normalize(text: str) -> str:
    """:return: A Unicode-aware lexical key, independent of display text."""
    return "".join(c for c in text.casefold() if c.isalnum())


def number(value: object) -> float | None:
    """:return: A finite nonnegative observation or missing evidence."""
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value < 1e15
        and math.isfinite(value)
    ):
        return float(value)
    return None


@dataclass(frozen=True, slots=True)
class Word:
    """A literal observed token and optional audio anchor, in milliseconds."""

    text: str
    start_ms: float | None = None
    end_ms: float | None = None
    confidence: float | None = None

    def shifted(self, offset_ms: float) -> Word:
        """:return: A token on a common clock, without inventing an end time."""
        return replace(
            self,
            start_ms=None if self.start_ms is None else self.start_ms + offset_ms,
            end_ms=None if self.end_ms is None else self.end_ms + offset_ms,
        )


@dataclass(frozen=True, slots=True)
class RecognitionEvent:
    """A normalized observation. Scope and semantics explicitly determine authority."""

    session_id: str
    event_id: str
    sequence: int
    text: str = ""
    kind: Kind = "partial"
    semantics: Semantics = "unknown"
    segment_id: SegmentId = None
    scope: Scope = "unknown"
    audio_start_ms: float | None = None
    audio_end_ms: float | None = None
    words: tuple[Word, ...] = ()
    arrival_ms: float | None = None
    capture_id: str = ""
    source: str = "provider"
    alternatives: tuple[str, ...] = ()
    closes: bool = True
    replaces_sequence: int | None = None
    draining: bool = False

    def __post_init__(self) -> None:
        """:raises ValueError: Missing identity or invalid operation."""
        if (
            not self.session_id
            or not self.event_id
            or type(self.sequence) is not int
            or self.sequence < 1
        ):
            raise ValueError("Expected nonempty identity and one-based sequence")
        if self.scope not in ("capture", "segment", "unknown") or (
            self.scope == "segment" and self.segment_id in (None, "")
        ):
            raise ValueError("Invalid scope or missing segment")
        if self.kind not in (
            "partial",
            "final",
            "boundary",
            "complete",
            "cancelled",
            "error",
        ):
            raise ValueError("Unsupported event kind")
        if self.semantics not in ("window", "unknown", "snapshot", "revision", "delta"):
            raise ValueError("Unsupported update semantics")
        if self.semantics == "revision" and not (
            self.replaces_sequence and 0 < self.replaces_sequence < self.sequence
        ):
            raise ValueError("Missing or invalid revision target")

    def shifted(self, offset_ms: float) -> RecognitionEvent:
        """:return: Chunk-relative evidence translated once to session time."""
        return replace(
            self,
            words=tuple(w.shifted(offset_ms) for w in self.words),
            audio_start_ms=(
                None if self.audio_start_ms is None else self.audio_start_ms + offset_ms
            ),
            audio_end_ms=(
                None if self.audio_end_ms is None else self.audio_end_ms + offset_ms
            ),
        )


def align_words(text: str, observed: Sequence[Word]) -> tuple[Word, ...]:
    """Keep unambiguous timing for matching words and preserve all display tokens."""
    tokens = text.split()
    if not observed:
        return tuple(Word(t) for t in tokens)
    keys = [normalize(t) for t in tokens]
    labels = [normalize(t.text) for t in observed]
    result = [Word(t) for t in tokens]
    expected, found = Counter(keys), Counter(labels)
    if keys == labels:
        matches = [(0, 0, len(keys))]
    else:
        matches = SequenceMatcher(
            None, keys, labels, autojunk=False
        ).get_matching_blocks()
    previous = -1.0
    for i, j, size in matches:
        for n in range(size):
            index = i + n
            key = keys[index]
            if not key or expected[key] != found[key]:
                continue
            word = observed[j + n]
            start, end = number(word.start_ms), number(word.end_ms)
            confidence = number(word.confidence)
            if (
                start is None
                or start < previous
                or (word.end_ms is not None and (end is None or end <= start))
            ):
                start = end = None
            else:
                previous = start
            result[index] = Word(
                tokens[index],
                start,
                end,
                confidence if confidence is not None and confidence <= 1 else None,
            )
    return tuple(result)


class BridgeAdapter:
    """Translate WS v1 dictionaries or the bot's validated Pydantic events."""

    @staticmethod
    def pieces(data: Mapping[str, Any]) -> list[Word]:
        """Use native intervals or first lexical emission points for token pieces."""
        primary = (data.get("alternatives") or [{}])[0]
        if data.get("timing_kind") == "word_interval":
            items = data.get("words") or primary.get("words") or ()
            words = []
            for item in items:
                start, end = number(item.get("start_ms")), number(item.get("end_ms"))
                confidence = number(item.get("confidence")) or None
                if end is None or start is None or start >= end:
                    start = end = None
                words.append(Word(item.get("text", ""), start, end, confidence))
            return words
        if data.get("timing_kind") != "token_emission":
            return []
        tokens = data.get("tokens") or primary.get("tokens") or ()
        fragments = []
        points: list[float | None] = []
        for item in tokens:
            fragment = item["text"].replace("▁", " ")
            fragments.append(fragment)
            points.extend([number(item.get("time_ms"))] * len(fragment))
        return [
            Word(match.group(), points[match.start()])
            for match in re.finditer(r"\w\S*", "".join(fragments))
        ]

    @staticmethod
    def locate(
        data: Mapping[str, Any],
        spans: Sequence[Span],
        start: float | None,
        end: float | None,
    ) -> tuple[float | None, float | None]:
        """:return: Valid source interval, point or explicitly missing boundaries."""
        limit = number(data.get("audio_received_ms"))
        if (
            data.get("time_origin") != "capture_start"
            or data.get("time_unit", "ms") != "ms"
            or start is None
            or (end is not None and end <= start)
            or (
                limit is not None
                and (start >= limit or (end is not None and end > limit))
            )
        ):
            return None, None
        if not spans:
            return start, end
        for span in spans:
            at = span.locate(start, end)
            if at is not None:
                return at, None if end is None else at + (end - start)
        return None, None

    @classmethod
    def parse(
        cls, event: Any, spans: Sequence[Span] = (), *, timing: bool = True
    ) -> RecognitionEvent:
        """:return: An ordered normalized update with optional acoustic evidence."""
        if isinstance(event, RecognitionEvent):
            return (
                event
                if timing
                else replace(event, words=(), audio_start_ms=None, audio_end_ms=None)
            )
        data = event if isinstance(event, Mapping) else event.model_dump()
        if data.get("v", 1) != 1:
            raise ValueError("Unsupported bridge protocol")
        stream, capture = data["stream_id"], data["capture_id"]
        sequence = data["sequence"]
        kind = data["type"]
        text = data.get("transcript") or ""
        if kind == "hypothesis":
            if (
                not isinstance(data.get("is_final"), bool)
                or not isinstance(data.get("transcript"), str)
                or not data.get("operation")
                or not data.get("scope")
            ):
                raise ValueError("Malformed bridge hypothesis")
            kind = "final" if data["is_final"] else "partial"
        words = []
        start = end = None
        if timing:
            for word in cls.pieces(data):
                a, b = cls.locate(data, spans, word.start_ms, word.end_ms)
                words.append(Word(word.text, a, b, word.confidence))
            if data.get("timing_kind") == "segment":
                start, end = cls.locate(
                    data,
                    spans,
                    number(data.get("start_ms")),
                    number(data.get("end_ms")),
                )
        return RecognitionEvent(
            session_id=stream,
            event_id=f"{stream}/{sequence}",
            sequence=sequence,
            text=text,
            kind=kind,
            semantics=(
                "unknown"
                if data.get("scope") == "unknown"
                and data.get("operation") == "snapshot"
                else data.get("operation") or "unknown"
            ),
            segment_id=data.get("segment_id"),
            scope=data.get("scope") or ("segment" if kind == "boundary" else "unknown"),
            audio_start_ms=start,
            audio_end_ms=end,
            words=tuple(words),
            arrival_ms=number(data.get("arrival_ms", data.get("callback_ms"))),
            capture_id=capture,
            source=data.get("source") or "derived",
            alternatives=tuple(a["transcript"] for a in data.get("alternatives", ())),
            closes=bool(data.get("closes")),
            replaces_sequence=data.get("replaces_sequence"),
            draining=data.get("draining", False),
        )
