"""Pytest plugin to exercise the new import against an unmodified sibling bot."""

from __future__ import annotations

from importlib import import_module

from asr_hypothesis_reconciler.prisma import TranscriptAssembler


def pytest_configure() -> None:
    """Select the facade for this test process only."""
    for name in (
        "pvb_orchestrator.asr",
        "pvb_orchestrator.asr.transcript_assembler",
        "pvb_orchestrator.control.affordances.asr",
    ):
        module = import_module(name)
        setattr(module, "TranscriptAssembler", TranscriptAssembler)
