"""Optional bot facade that constructs the host's native evidence value objects."""

from __future__ import annotations

from dataclasses import asdict
from importlib import import_module
from typing import Any

from .assembler import Key, Pending, TranscriptAssembler as BaseAssembler
from .events import RecognitionEvent


class TranscriptAssembler(BaseAssembler):
    """One-import replacement inside pvb_orchestrator, using its public ASR types."""

    def turn_evidence(self) -> Any:
        """:return: The bot's native ASRTurnEvidence for verification."""
        types = import_module("pvb_orchestrator.asr.types")
        return types.ASRTurnEvidence(**asdict(super().turn_evidence()))

    def verification_evidence(self) -> Any:
        """:return: Ranked interpretations using the bot's native evidence type."""
        types = import_module("pvb_orchestrator.asr.types")
        return types.ASRTurnEvidence(**asdict(super().verification_evidence()))

    @property
    def segments(self) -> tuple[Any, ...]:
        """:return: Native physical segments suitable for a continuation seed."""
        types = import_module("pvb_orchestrator.asr.types")
        timing = import_module("pvb_orchestrator.asr.alignment")
        return tuple(
            types.Segment(
                s.capture_id,
                s.stream_id,
                s.scope,
                s.segment_id,
                s.text,
                tuple(types.Reading(**asdict(r)) for r in s.readings),
                tuple(timing.WordTiming(**asdict(t)) if t else None for t in s.timing),
                s.spans,
                s.sequence,
                s.source,
            )
            for s in super().segments
        )

    def accept(self, text: str, is_final: bool) -> tuple[str, str | None]:
        """Apply the host's disputed-reading policy only on its legacy two-field API."""
        if not self._active:
            self._legacy = import_module(
                "pvb_orchestrator.asr.text_window"
            ).TextWindow()
        return super().accept(text, is_final)

    def _update(self, state: Pending, event: RecognitionEvent) -> None:
        """Keep scoped WS observations entirely on the standalone implementation."""
        if event.session_id != "local" or not hasattr(self, "_legacy"):
            super()._update(state, event)
            return
        if event.kind == "partial":
            self._legacy.propose(event.text, False)
        state.event = event
        state.text = event.text

    def _close(self, key: Key, provisional: bool) -> None:
        """Preserve the verifier's alternative phrases for unscoped local input."""
        state = self._active[key]
        if state.event.session_id == "local" and hasattr(self, "_legacy"):
            state.text = self._legacy.propose("" if provisional else state.text, True)
            for reading in self._legacy.retained:
                self._retain(state, reading, state.event)
        super()._close(key, provisional)

    def text(self, *, physical: bool = False) -> str:
        """Include disputed readings in the host's two-field verification view."""
        if not hasattr(self, "_legacy") or self._stream != ("local", ""):
            return super().text(physical=physical)
        value = "" if physical else self._prior
        for segment in self.segments:
            value = self._legacy.merge(value, segment.text)
        for segment in self.segments:
            for reading in segment.readings:
                value = self._legacy.merge(value, reading.text)
        return self._format(value)
