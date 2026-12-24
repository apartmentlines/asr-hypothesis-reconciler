"""Profile recorded contracts and cross-model consistency without revealing speech."""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from .corpus import Corpus, unpack

LOG = logging.getLogger(__name__)


class Audit:
    """Report model agreement separately from evaluation against human references."""

    def __init__(self, corpus: Corpus) -> None:
        """:param corpus: Read-only source of joined evidence."""
        self.db = corpus.db

    def summarize(self, split: str | None) -> dict[str, int | float | None]:
        """:return: Event coverage, timing and outlier counts."""
        counter: Counter[str] = Counter()
        errors: list[float] = []
        rows = self.db.execute(
            """SELECT samples,transcript,words,events
        FROM audio JOIN ctc USING(id) JOIN tdt USING(id) WHERE ? IS NULL OR split=?""",
            (split, split),
        )
        for samples, text, word_blob, event_blob in rows:
            events = unpack(event_blob)
            words = unpack(word_blob)
            counter["recordings"] += 1
            counter["samples"] += samples
            counter["tdt_words"] += len(words)
            counter["tdt_empty"] += int(not text.strip())
            counter["tdt_after_end_240ms"] += int(
                any(w["end"] > samples / 16000 + 0.24 for w in words)
            )
            counter["tdt_backwards"] += int(
                any(b["start"] < a["start"] for a, b in zip(words, words[1:]))
            )
            segments: dict[int, str] = {}
            for event in events:
                if event["type"] != "hypothesis":
                    counter[event["type"]] += 1
                    continue
                kind = "final" if event["is_final"] else "partial"
                counter[kind] += 1
                counter[f"{event['scope']}_{event['operation']}"] += 1
                if event.get("alternatives") and event["alternatives"][0].get("words"):
                    counter[kind + "_timed"] += 1
                if event["transcript"].strip():
                    segments[event["segment_id"]] = event["transcript"]
            left = re.findall(r"\w+", text.casefold())
            right = re.findall(r"\w+", " ".join(segments.values()).casefold())
            counter["ctc_empty"] += int(not right)
            if left:
                error = Levenshtein.distance(left, right) / len(left)
                errors.append(error)
                counter["disagreement_over_80pct"] += int(error > 0.8)
        return dict(sorted(counter.items())) | {
            "median_disagreement": statistics.median(errors) if errors else None
        }


def main() -> int:
    """:return: Zero after successful audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--split", choices=["train", "dev", "test"])
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    LOG.info(
        "%s", json.dumps(Audit(Corpus(args.database)).summarize(args.split), indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
