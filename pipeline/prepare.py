"""Audit all source rows and publish versioned text-only JSONL partitions."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from lingua import Language, LanguageDetectorBuilder

from .corpus import Corpus, unpack

LOG = logging.getLogger(__name__)
EVENT_FIELDS = (
    "sequence",
    "type",
    "segment_id",
    "operation",
    "scope",
    "transcript",
    "is_final",
    "closes",
    "source",
    "reason",
)
PARTITIONS = ("train", "dev", "test", "excluded")


class Preparation:
    """Reject incomplete collections and retain explicit reasons for exclusions."""

    def __init__(self, corpus: Corpus) -> None:
        """:param corpus: Completed private voicemail database."""
        self.db = corpus.db
        self.db.row_factory = sqlite3.Row
        self.detector = LanguageDetectorBuilder.from_languages(
            Language.ENGLISH, Language.SPANISH
        ).build()

    def verify(self) -> None:
        """:raises ValueError: SQLite corruption, missing labels, or group leakage."""
        if (
            self.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or self.db.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError("Database integrity check failed")
        for field in ("speaker_group", "pcm_hash"):
            if self.db.execute(f"""SELECT 1 FROM audio WHERE samples>0 GROUP BY {field}
                               HAVING count(distinct split)>1 LIMIT 1""").fetchone():
                raise ValueError(f"Cross-split {field}")
        count, missing = self.db.execute(
            """SELECT count(*),sum(tdt.id IS NULL OR
        ctc.id IS NULL OR language.id IS NULL) FROM audio LEFT JOIN tdt USING(id)
        LEFT JOIN ctc USING(id) LEFT JOIN language USING(id) WHERE samples>0"""
        ).fetchone()
        if missing or not count:
            raise ValueError(f"Incomplete collection: {missing} missing of {count}")

    @staticmethod
    def trace(row: sqlite3.Row) -> list[dict[str, Any]]:
        """Verify each recording before projecting its ordered text stream."""
        events = unpack(row["events"])
        if (
            len(events) != row["frames"]
            or events[-1]["type"] != "complete"
            or events[-1]["audio_received_ms"] != row["samples"] / 16
            or any(
                e["sequence"] != index
                or e["capture_id"] != row["id"]
                or e["stream_id"] != events[0]["stream_id"]
                or e["v"] != 1
                for index, e in enumerate(events, 1)
            )
        ):
            raise ValueError(f"Invalid trace {row['id']}")
        return [
            {field: e[field] for field in EVENT_FIELDS if field in e} for e in events
        ]

    def classify(
        self, row: sqlite3.Row, seen: set[str]
    ) -> tuple[str, str | None, float | None]:
        """Label language, duplicate and empty cases without dropping raw data."""
        reason = None
        text = row["transcript"]
        spanish = None
        if text and len(re.findall(r"[a-záéíóúñ]+", text.lower())) >= 4:
            spanish = self.detector.compute_language_confidence(text, Language.SPANISH)
        if not row["samples"]:
            reason = "empty_audio"
        elif row["language"] == "es" or (spanish is not None and spanish >= 0.9):
            reason = "likely_spanish"
        elif row["language"] != "en" or row["en"] < 0.50:
            reason = "language_uncertain"
        elif any(
            w["end"] > row["samples"] / 16000 + 0.24 for w in unpack(row["words"])
        ):
            reason = "invalid_label_time"
        elif not text or not any(c.isalnum() for c in text):
            reason = "empty_pseudo_label"
        elif row["pcm_hash"] in seen:
            reason = "duplicate_audio"
        else:
            seen.add(row["pcm_hash"])
        return row["id"], reason, spanish

    def screen(self) -> None:
        """Freeze language and group eligibility independently of CTC quality."""
        rows = self.db.execute("""SELECT audio.*,transcript,words,language,en,es
              FROM audio LEFT JOIN tdt USING(id) LEFT JOIN language USING(id)
              ORDER BY id""")
        seen: set[str] = set()
        results = []
        for row in rows:
            if row["samples"] and (row["transcript"] is None or not row["language"]):
                raise ValueError("Incomplete language screening inputs")
            results.append(self.classify(row, seen))
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS selection(
                id TEXT PRIMARY KEY REFERENCES audio, excluded TEXT, text_es REAL)""")
            self.db.executemany(
                "INSERT OR REPLACE INTO selection VALUES (?,?,?)", results
            )
        LOG.info("Screening %s", Counter(r[1] for r in results))

    def project(self, row: sqlite3.Row) -> dict[str, Any]:
        """Project raw evidence into a training example."""
        return dict(
            id=row["id"],
            group=row["speaker_group"],
            split=row["split"],
            samples=row["samples"],
            language=row["language"],
            audio_es=row["es"],
            text_es=row["text_es"],
            excluded=row["excluded"],
            tdt_text=row["transcript"],
            events=self.trace(row) if row["samples"] else [],
        )

    def publish(self, output: Path) -> None:
        """Write deterministic gzip streams and a queryable selection table."""
        self.verify()
        self.screen()
        output.mkdir(exist_ok=True, parents=True)
        counts: Counter[str] = Counter()
        with self.db, ExitStack() as stack:
            sinks = {
                key: stack.enter_context(
                    gzip.GzipFile(str(output / f"{key}.jsonl.gz.tmp"), "wb", mtime=0)
                )
                for key in PARTITIONS
            }
            rows = self.db.execute(
                """SELECT audio.*,transcript,language,en,es,events,frames,text_es,excluded
                FROM audio LEFT JOIN tdt USING(id) LEFT JOIN language USING(id)
                LEFT JOIN ctc USING(id) JOIN selection USING(id) ORDER BY id"""
            )
            for row in rows:
                record = self.project(row)
                reason = record["excluded"]
                sink = "excluded" if reason else record["split"]
                counts[reason or sink] += 1
                sinks[sink].write(
                    (json.dumps(record, ensure_ascii=False) + "\n").encode()
                )
        for key in PARTITIONS:
            (output / f"{key}.jsonl.gz.tmp").replace(output / f"{key}.jsonl.gz")
        LOG.info("Partitions and exclusions %s", counts)


def main() -> int:
    """:return: Zero on complete verified export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "output", type=Path, nargs="?", help="Omit to screen without export"
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    prep = Preparation(Corpus(args.database))
    if args.output:
        prep.publish(args.output)
    else:
        prep.screen()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
