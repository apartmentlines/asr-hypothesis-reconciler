"""Replay identical WS captures through the installed voice bot and the new facade."""

from __future__ import annotations

import argparse
import json
import logging
from importlib import import_module
from pathlib import Path

from asr_hypothesis_reconciler.prisma import TranscriptAssembler

from .corpus import Corpus, unpack
from .metrics import Errors, tokens

LOG = logging.getLogger(__name__)


class Comparison:
    """Exercise Pydantic events, span mapping and native verifier objects."""

    def run(self, corpus: Corpus, external: bool) -> dict[str, object]:
        """:return: Text parity and verifier comparisons without logging transcripts."""
        host = import_module("pvb_orchestrator.asr")
        recognition = import_module("pvb_orchestrator.asr.recognition")
        audio = import_module("pvb_orchestrator.asr.audio")
        count = different = evidence_changed = 0
        errors = Errors()
        source = (
            "JOIN reference USING(id)"
            if external
            else ("JOIN tdt USING(id) JOIN selection USING(id) WHERE excluded IS NULL")
        )
        rows = corpus.db.execute(f"""SELECT events,samples,transcript
            FROM audio JOIN ctc USING(id) {source}
            {'AND' if not external else 'WHERE'} split='test' ORDER BY id""")
        for blob, samples, reference in rows:
            old = host.TranscriptAssembler()
            new = TranscriptAssembler()
            spans = (audio.SourceSpan(0, samples, 0, samples, 16000),)
            available: set[str] = set()
            for raw in unpack(blob):
                event = recognition.RecognitionEvent.model_validate(
                    dict(
                        raw,
                        logical_utterance_id="replay",
                        callback_ms=raw["arrival_ms"],
                    )
                )
                available.update(tokens(raw.get("transcript", "")))
                old.observe(event, spans)
                new.observe(event, spans)
            count += 1
            different += int(old.text() != new.text())
            evidence_changed += int(
                old.verification_evidence() != new.verification_evidence()
            )
            errors.add(tokens(reference), tokens(old.text()), available)
        return dict(
            n=count,
            text_changes=different,
            verifier_changes=evidence_changed,
            original=errors.summary(),
        )


def main() -> int:
    """:return: Zero for a successful integration replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    data = Comparison().run(Corpus(args.database), args.external)
    args.report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    LOG.info("Compared %s recordings", data["n"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
