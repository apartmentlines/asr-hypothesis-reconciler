"""Re-decode pairs of real, independently recognized windows for overlap evaluation."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

from .collect import Bridge, FRAME_MS, MODEL
from .corpus import Corpus, digest, pack

LOG = logging.getLogger(__name__)
SCHEMA = """CREATE TABLE IF NOT EXISTS windows(
 id TEXT PRIMARY KEY REFERENCES audio, left_end INTEGER, right_start INTEGER,
 left_events BLOB NOT NULL, right_events BLOB NOT NULL, frame_ms INTEGER, model TEXT)"""


class WindowCapture:
    """Evaluate a separate rolling-window contract without relabeling snapshots."""

    def __init__(self, root: Path, corpus: Corpus) -> None:
        """:param corpus: Pre-split recordings."""
        self.root = root
        self.corpus = corpus
        self.bridge = Bridge(corpus, root)
        self.corpus.db.execute(SCHEMA)

    async def run(self, workers: int) -> None:
        """Select deterministic subsets before filtering and decode both sides."""
        db = self.corpus.db
        rows = db.execute("""WITH ranked AS (
          SELECT *,row_number() OVER (PARTITION BY split ORDER BY id) AS ordinal
          FROM audio WHERE samples BETWEEN 160000 AND 416000)
          SELECT id,path,pcm_hash,samples FROM ranked LEFT JOIN windows USING(id)
          WHERE windows.id IS NULL AND ordinal<=CASE split WHEN 'train' THEN 1200
          ELSE 350 END ORDER BY id""").fetchall()
        queue = iter(rows)
        count = 0

        async def worker() -> None:
            """Capture two streams with a reproducible overlap or disjoint cut."""
            nonlocal count
            for key, path, checksum, samples in queue:
                pcm = self.corpus.read(self.root / path)
                if digest(pcm) != checksum:
                    raise ValueError("Changed PCM")
                size = (0, 640, 1280, 1920, 2560, 3200)[
                    int(digest(key.encode())[:8], 16) % 6
                ]
                begin = samples // 2 - size * 8
                end = samples // 2 + size * 8
                left = await asyncio.wait_for(
                    self.bridge.capture(key + "-l", pcm[: 2 * end]), 60
                )
                right = await asyncio.wait_for(
                    self.bridge.capture(key + "-r", pcm[2 * begin :]), 60
                )
                with db:
                    db.execute(
                        "INSERT INTO windows VALUES (?,?,?,?,?,?,?)",
                        (key, end, begin, pack(left), pack(right), FRAME_MS, MODEL),
                    )
                count += 1
                if count % 100 == 0 or count == len(rows):
                    LOG.info("Window pairs %d/%d", count, len(rows))

        await asyncio.gather(*(worker() for _ in range(workers)))


def main() -> int:
    """:return: Zero after all window pairs are saved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    os.umask(0o077)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    logging.getLogger("websockets").setLevel(logging.WARNING)
    asyncio.run(WindowCapture(args.root, Corpus(args.database)).run(args.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
