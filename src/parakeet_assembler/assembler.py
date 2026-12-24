"""Incremental recognition state, authoritative coverage and verification evidence."""

from __future__ import annotations

import re
import string
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal

from .events import (
    BridgeAdapter,
    RecognitionEvent,
    SegmentId,
    Span,
    align_words,
    normalize,
)
from .alignment import TAIL, Aligner, Scorer, Words, compatible

Key = tuple[str, SegmentId]
MAX_OPEN = 16
MAX_HISTORY = 256
MAX_READINGS = 32


@dataclass(frozen=True, slots=True)
class Reading:
    """A displaced or alternative reading, with original rank and provenance."""

    text: str
    sequence: int
    source: str
    rank: int = 0


@dataclass(frozen=True, slots=True)
class ASRTurnEvidence:
    """Bounded alternatives for callers that need to verify an interpretation."""

    MAX_ALTERNATIVES: ClassVar[int] = 8
    latest_interim: str = ""
    longest_interim: str = ""
    final_reading: str = ""
    alternatives: tuple[str, ...] = ()
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class Timing:
    """Source-clock anchor attributed to the event that supplied it."""

    word: str
    at: float
    end: float | None
    sequence: int
    draining: bool


@dataclass(frozen=True, slots=True)
class Segment:
    """Physical transcript and optional evidence for continuation or verification."""

    capture_id: str
    stream_id: str
    scope: str
    segment_id: SegmentId
    text: str
    readings: tuple[Reading, ...]
    timing: tuple[Timing | None, ...]
    spans: tuple[Span, ...]
    sequence: int
    source: str
    provisional: bool
    uncertain: bool


@dataclass(slots=True)
class Pending:
    """One revisable segment. Observations are never counted as independent votes."""

    event: RecognitionEvent
    text: str = ""
    words: Words = ()
    timing: tuple[Timing | None, ...] = ()
    readings: dict[str, Reading] = field(default_factory=dict)
    uncertain: bool = False
    prefix: list[str] = field(default_factory=list)
    prefix_timing: list[Timing | None] = field(default_factory=list)

    def freeze(self) -> None:
        """Move append-only output outside the active edit region."""
        if len(self.words) <= TAIL:
            return
        start = list(re.finditer(r"\S+", self.text))[-TAIL].start()
        self.prefix.append(self.text[:start])
        self.prefix_timing.extend(self.timing[:-TAIL])
        self.text = self.text[start:]
        self.words = self.words[-TAIL:]
        self.timing = self.timing[-TAIL:]


@dataclass(frozen=True, slots=True)
class Transcript:
    """Finalized or provisional result and integrity diagnostics."""

    text: str
    incomplete: bool
    uncertain: bool
    gaps: int
    learned_decisions: int


def formatted(text: str) -> str:
    """Optionally normalize spaces adjacent to punctuation."""
    cleaned = re.sub(r"\s+([.,?!:;%)\]}])", r"\1", text)
    cleaned = re.sub(r"([(\[{$])\s+", r"\1", cleaned)
    return re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', cleaned)


def common_prefix(old: Words, new: Words) -> int:
    """:return: Number of consecutive matching display tokens on compatible clocks."""
    count = 0
    for a, b in zip(old, new):
        if normalize(a.text) != normalize(b.text) or not compatible(a, b):
            break
        count += 1
    return count


def lexical(text: str) -> list[str]:
    """Compare verification readings independently of acoustic jitter."""
    return [
        key
        for token in text.split()
        if (key := token.strip(string.punctuation).casefold())
    ]


class TranscriptAssembler:
    """Assemble a single ordered capture, optionally seeded with a preceding turn."""

    def __init__(
        self,
        commit_leftover_on_finalize: bool = True,
        *,
        format_policy: Literal["verbatim", "pretty_punct"] = "verbatim",
        continuation: Any = None,
        scorer: Scorer | None = None,
        timing: bool = True,
    ) -> None:
        """Configure fallback, display, source-clock evidence and optional scoring."""
        self.commit_leftover_on_finalize = commit_leftover_on_finalize
        self.format_policy: Literal["verbatim", "pretty_punct"] = format_policy
        self.timing = timing
        self._aligner = Aligner(scorer)
        self._stream: tuple[str, str] | None = None
        self._sequence = 0
        self._anonymous: int | None = None
        self._history: OrderedDict[str, None] = OrderedDict()
        self._active: dict[Key, Pending] = {}
        self._output: dict[Key, Segment | None] = {}
        self._spans: tuple[Span, ...] = ()
        self._interim = ""
        self._agreed = ""
        self._closed = False
        self._terminal = False
        self._whole_final = False
        self._incomplete = False
        self._uncertain = False
        self._gaps = 0
        self._learned = 0
        self._prior = continuation.text if continuation else ""
        self._last_prior: Any = None
        if continuation:
            for capture in continuation.captures:
                if capture.segments:
                    self._last_prior = capture.segments[-1]
        self._evidence = continuation.evidence if continuation else ASRTurnEvidence()

    def reset(self) -> None:
        """Begin a new session with identical decoding options."""
        self.__init__(
            self.commit_leftover_on_finalize,
            format_policy=self.format_policy,
            scorer=self._aligner.scorer,
            timing=self.timing,
        )

    def _format(self, text: str) -> str:
        """:return: Display string for the configured formatting policy."""
        return formatted(text.strip()) if self.format_policy == "pretty_punct" else text

    def _ordered(self, event: RecognitionEvent) -> bool:
        """Bind stream identity, suppress duplicate deliveries and flag losses."""
        stream = (event.session_id, event.capture_id)
        if self._stream is None:
            self._stream = stream
        if self._terminal or stream != self._stream or event.sequence <= self._sequence:
            return False
        if event.sequence > self._sequence + 1:
            self._gaps += event.sequence - self._sequence - 1
        self._sequence = event.sequence
        if event.event_id in self._history:
            return False
        self._history[event.event_id] = None
        if len(self._history) > MAX_HISTORY:
            self._history.popitem(last=False)
        return True

    def _retain(
        self, state: Pending, text: str, event: RecognitionEvent, rank: int = 0
    ) -> None:
        """Record bounded competing readings in observation order."""
        text = text.strip()
        if not text or text in state.readings:
            return
        if len(state.readings) >= MAX_READINGS:
            self._evidence = replace(self._evidence, truncated=True)
            return
        state.readings[text] = Reading(text, event.sequence, event.source, rank)

    def _open(self, key: Key, event: RecognitionEvent) -> Pending | None:
        """Only an explicitly targeted revision may supersede a sealed segment."""
        if key in self._active:
            return self._active[key]
        old = self._output.get(key)
        state = Pending(event)
        if old:
            if (
                event.semantics == "revision"
                and event.replaces_sequence == old.sequence
            ):
                state.readings = {r.text: r for r in old.readings}
                state.readings[old.text] = Reading(old.text, old.sequence, old.source)
            elif event.semantics == "delta" and key[0] == "capture":
                state.text = old.text
                state.words = align_words(old.text, ())
                state.timing = old.timing
            else:
                return None
        if len(self._active) >= MAX_OPEN:
            self._close(next(iter(self._active)), True)
        self._active[key] = state
        self._output[key] = None
        return state

    def _close(self, key: Key, provisional: bool) -> None:
        """Freeze a single output segment without rescanning previous transcript text."""
        state = self._active.pop(key)
        event = state.event
        readings = tuple(
            sorted(
                (r for r in state.readings.values() if r.text != state.text.strip()),
                key=lambda r: (r.sequence, r.rank),
            )
        )
        self._output[key] = Segment(
            event.capture_id,
            event.session_id,
            key[0],
            key[1],
            ("".join(state.prefix) + state.text).strip(),
            readings,
            tuple(state.prefix_timing) + state.timing,
            self._spans,
            event.sequence,
            event.source,
            provisional,
            state.uncertain,
        )
        self._incomplete |= provisional and bool(state.text.strip())
        self._uncertain |= state.uncertain
        self._interim = self._agreed = ""

    def _window(
        self, state: Pending, event: RecognitionEvent, incoming: Words
    ) -> Words:
        """Reconcile only the bounded tail. Keep disjoint speech and uncertain edges."""
        previous = state.event
        if (
            previous.audio_end_ms is not None
            and event.audio_start_ms is not None
            and previous.audio_end_ms <= event.audio_start_ms
        ):
            return state.words + incoming
        if event.scope == "unknown" and not event.words:
            old, new = state.text.strip(), event.text.strip()
            prior = previous.text.strip()
            if state.prefix and new.startswith(prior) and prior.endswith(old):
                return incoming[max(0, len(prior.split()) - len(state.words)) :]
            if new.startswith(old) or not old:
                return incoming
            if old.endswith(new) and (old == new or old.endswith(" " + new)):
                return state.words
        decision = self._aligner.merge(state.words, incoming)
        state.uncertain |= decision.uncertain
        self._learned += int(decision.learned)
        return decision.words

    def _update(self, state: Pending, event: RecognitionEvent) -> None:
        """Apply exactly one update and compute two-hypothesis local agreement."""
        old = state.words
        delta = event.semantics == "delta"
        text = state.text + event.text if delta else event.text
        new = align_words(text, state.words + event.words if delta else event.words)
        rolling = event.semantics in ("window", "unknown")
        if rolling:
            new = self._window(state, event, new)
            text = " ".join(w.text for w in new)
        elif not delta:
            state.prefix.clear()
            state.prefix_timing.clear()
            state.uncertain = False
        prefix = common_prefix(old, new)
        if state.text and not delta:
            earlier, now = lexical(state.text), lexical(text)
            if earlier != now[: len(earlier)] or (
                event.semantics == "revision" and earlier != now
            ):
                self._retain(state, state.text, state.event)
        for rank, alternative in enumerate(event.alternatives):
            value = state.text + alternative if delta else alternative
            if value.strip() != text.strip() and lexical(value) != lexical(text):
                self._retain(state, value, event, rank)
        times: list[Timing | None] = []
        for i, word in enumerate(new):
            anchor = None
            if word.start_ms is not None:
                anchor = Timing(
                    normalize(word.text),
                    word.start_ms,
                    word.end_ms,
                    event.sequence,
                    event.draining,
                )
            elif i < prefix:
                anchor = state.timing[i]
            times.append(anchor)
        self._agreed = " ".join(w.text for w in new[:prefix])
        state.text, state.words, state.timing, state.event = (
            text,
            new,
            tuple(times),
            event,
        )
        if delta or rolling:
            state.freeze()

    def observe(self, event: Any, spans: tuple[Span, ...] = ()) -> str | None:
        """:return: Latest raw interim for a partial, otherwise no preview."""
        item = BridgeAdapter.parse(event, spans, timing=self.timing)
        if not self._ordered(item):
            return None
        if spans:
            self._spans = spans
        if item.kind in ("complete", "cancelled", "error"):
            self._terminal = True
            self._incomplete |= item.kind != "complete"
            if item.kind == "cancelled":
                self._active.clear()
                self._interim = self._agreed = ""
            else:
                self.finalize()
            return None
        key = (item.scope, None if item.scope == "capture" else item.segment_id)
        if item.scope == "unknown" and item.segment_id is None:
            if ("unknown", self._anonymous) not in self._active:
                self._anonymous = item.sequence
            key = ("unknown", self._anonymous)
        if item.kind == "boundary":
            if item.closes and key in self._active:
                self._close(key, True)
            return None
        if self._whole_final and not (
            item.scope == "capture" and item.semantics in ("revision", "delta")
        ):
            return None
        if self._closed:
            self._closed = False
            self._evidence = ASRTurnEvidence()
        lexical = any(c.isalnum() for c in item.text)
        final = item.kind == "final"
        if (
            final
            and lexical
            and item.scope == "capture"
            and item.semantics == "snapshot"
        ):
            self._active = {k: s for k, s in self._active.items() if k == key}
            self._output.clear()
            self._whole_final = True
            self._incomplete = self._uncertain = False
        state = self._open(key, item)
        if state is None:
            return None
        if lexical or item.semantics == "delta":
            self._update(state, item)
        else:
            for rank, candidate in enumerate(item.alternatives):
                self._retain(state, candidate, item, rank)
        if final:
            self._close(key, not lexical and item.semantics != "delta")
            return None
        self._interim = (
            state.text
            if item.semantics == "delta"
            else (item.text if item.text.strip() else "")
        )
        if lexical and item.semantics != "delta":
            candidate = item.text.strip()
            longest = self._evidence.longest_interim
            self._evidence = replace(
                self._evidence,
                latest_interim=candidate,
                longest_interim=candidate if len(candidate) > len(longest) else longest,
            )
        return self.interim_text()

    def accept(self, text: str, is_final: bool) -> tuple[str, str | None]:
        """Consume a text-only window with unknown coverage and no timing."""
        sequence = self._sequence + 1
        item = RecognitionEvent(
            "local",
            str(sequence),
            sequence,
            text or "",
            "final" if is_final else "partial",
            "window",
            sequence if not self._active else next(iter(self._active))[1],
        )
        interim = self.observe(item)
        return self.text(), interim

    def interim_text(self) -> str:
        """:return: Most recent revisable preview, for the existing bot interface."""
        return self._format(self._interim)

    @property
    def active_tokens(self) -> int:
        """:return: Editable tokens across open scopes, excluding frozen output."""
        return sum(len(pending.words) for pending in self._active.values())

    def stable_preview(self) -> str:
        """:return: Locally agreed active prefix, still subject to final correction."""
        return self._format(self._agreed)

    def finalize(self) -> None:
        """Flush unfinalized speech once and retain its provisional status."""
        for key in tuple(self._active):
            if self.commit_leftover_on_finalize:
                self._close(key, True)
            else:
                self._incomplete = True
                self._active.pop(key)
                self._output.pop(key)
        self._interim = self._agreed = ""
        self._closed = True

    @property
    def segments(self) -> tuple[Segment, ...]:
        """:return: Ordered closed physical segments including provisional tails."""
        return tuple(s for s in self._output.values() if s and (s.text or s.readings))

    def _replayed(self, current: Segment) -> int:
        """Remove pre-roll only when the prior capture supports the same source words."""
        prior = self._last_prior
        if not prior or not self._spans or not prior.spans or not self.timing:
            return 0
        for width in range(min(8, len(prior.timing), len(current.timing)), 0, -1):
            pairs = list(zip(prior.timing[-width:], current.timing[:width]))
            if all(
                a
                and b
                and a.word == b.word
                and abs(a.at - b.at) <= (120 if width > 1 else 0)
                and (
                    a.end is None
                    or b.end is None
                    or max(a.at, b.at) < min(a.end, b.end)
                )
                for a, b in pairs
            ):
                return width
        return 0

    def text(self, *, physical: bool = False) -> str:
        """:return: Committed logical text, or only the current physical capture."""
        parts = [] if physical else [self._prior]
        previous = None
        for segment in self.segments:
            if not segment.text:
                continue
            value = segment.text
            if not physical and previous is None and (skip := self._replayed(segment)):
                value = " ".join(value.split()[skip:])
            if previous and previous.scope == segment.scope == "unknown":
                merged = self._aligner.merge(
                    align_words(parts[-1], ()), align_words(value, ())
                )
                parts[-1] = " ".join(w.text for w in merged.words)
            else:
                parts.append(value)
            previous = segment
        return self._format(" ".join(p for p in parts if p))

    def finish(self) -> Transcript:
        """:return: Flushed transcript with integrity and decision indicators."""
        self.finalize()
        return Transcript(
            self.text(),
            self._incomplete or bool(self._gaps),
            self._uncertain,
            self._gaps,
            self._learned,
        )

    def turn_evidence(self) -> ASRTurnEvidence:
        """:return: Latest and longest nonempty interims for reply verification."""
        return self._evidence

    def verification_evidence(self) -> ASRTurnEvidence:
        """:return: Bounded competing readings, preserving truncation across captures."""
        readings = dict.fromkeys(self._evidence.alternatives)
        truncated = self._evidence.truncated
        for segment in self.segments:
            for reading in segment.readings:
                if reading.text in readings:
                    continue
                if len(readings) >= self._evidence.MAX_ALTERNATIVES:
                    truncated = True
                else:
                    readings[reading.text] = None
        if not readings:
            return self._evidence
        return replace(
            self._evidence,
            alternatives=tuple(readings),
            truncated=truncated,
            final_reading=self.text(),
        )
