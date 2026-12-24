"""Replay real re-decoded overlap pairs under equivalent text and timed policies."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from asr_hypothesis_reconciler import BridgeAdapter, Word
from asr_hypothesis_reconciler.alignment import Aligner, Words
from asr_hypothesis_reconciler.events import align_words

from .corpus import Corpus, unpack
from .metrics import Errors, tokens

LOG = logging.getLogger(__name__)


def clip(blob: bytes, offset: float) -> Words:
    """:return: Last lexical snapshot per segment on the source clock."""
    segments: dict[object, Words] = {}
    for raw in unpack(blob):
        event = BridgeAdapter.parse(raw)
        if event.kind in ("partial", "final") and any(c.isalnum() for c in event.text):
            if (event.scope, event.semantics) != ("segment", "snapshot"):
                raise ValueError("Expected scoped snapshots")
            segments[event.segment_id] = align_words(event.text, event.words)
    return tuple(w.shifted(offset) for segment in segments.values() for w in segment)


@dataclass(frozen=True)
class Pair:
    """Two independently decoded views covering a single source recording."""

    key: str
    group: str
    reference: list[str]
    left: Words
    right: Words

    def untimed(self) -> Pair:
        """:return: Text-only input with timing and confidence removed."""
        return replace(
            self,
            left=tuple(Word(w.text) for w in self.left),
            right=tuple(Word(w.text) for w in self.right),
        )


class Pairs:
    """Select screened examples after group splitting and before feature generation."""

    def __init__(self, corpus: Corpus) -> None:
        """:param corpus: An independent voicemail or public benchmark database."""
        self.db = corpus.db

    def rows(self, split: str) -> Iterable[Pair]:
        """Use public references only for external reporting, never for training."""
        if split == "external":
            query = """SELECT id,speaker_group,transcript,left_events,right_events,right_start
              FROM audio JOIN windows USING(id) JOIN reference USING(id)
              WHERE split='test' ORDER BY id"""
        else:
            if split not in ("train", "dev", "test"):
                raise ValueError("Unknown partition")
            query = f"""SELECT id,speaker_group,transcript,left_events,right_events,right_start
              FROM audio JOIN windows USING(id) JOIN tdt USING(id) JOIN selection USING(id)
              WHERE split='{split}' AND excluded IS NULL ORDER BY id"""
        for key, group, reference, left, right, offset in self.db.execute(query):
            yield Pair(
                key, group, tokens(reference), clip(left, 0), clip(right, offset / 16)
            )

    @staticmethod
    def measure(pairs: Iterable[Pair]) -> dict[str, dict[str, int | float]]:
        """Compare naive append against the deterministic overlapping decoder."""
        metrics = {name: Errors() for name in ("append", "text", "timed")}
        aligner = Aligner()
        for pair in pairs:
            plain = pair.untimed()
            combined = pair.left + pair.right
            available = set(tokens(" ".join(w.text for w in combined)))
            for name, output in [
                ("append", combined),
                ("text", aligner.merge(plain.left, plain.right).words),
                ("timed", aligner.merge(pair.left, pair.right).words),
            ]:
                metrics[name].add(
                    pair.reference, tokens(" ".join(w.text for w in output)), available
                )
        return {key: value.summary() for key, value in metrics.items()}


def main() -> int:
    """:return: Zero after computing split-specific benchmark results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("split", choices=["train", "dev", "test", "external"])
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    data = Pairs(Corpus(args.database))
    LOG.info("%s", json.dumps(data.measure(data.rows(args.split)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
