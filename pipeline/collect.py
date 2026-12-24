"""Collect exact Riva bridge payloads and TDT pseudo-labels without exporting audio."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from .corpus import Corpus, digest, pack

LOG = logging.getLogger(__name__)
BRIDGE = "ws://127.0.0.1:8080/ws"
MODEL = "nvcr.io/nim/nvidia/parakeet-0-6b-ctc-en-us:3.1.0"
FRAME_MS = 80


class Bridge:
    """Collect ordered, complete streams with bounded concurrency and retries."""

    def __init__(self, corpus: Corpus, root: Path) -> None:
        """:param root: Directory indexed by the corpus."""
        self.corpus = corpus
        self.root = root

    async def capture(self, key: str, pcm: bytes) -> list[dict[str, Any]]:
        """:return: Raw events with separate monotonic arrival offsets."""
        from websockets.asyncio.client import connect

        params = {"lang": "en-US", "rate": "16000", "capture_id": key}
        if token := os.getenv("ASR_TOKEN"):
            params["token"] = token
        events: list[dict[str, Any]] = []
        async with connect(
            f"{BRIDGE}?{urlencode(params)}", proxy=None, compression=None
        ) as ws:
            start = time.monotonic()

            async def send() -> None:
                """Half-close after all real audio frames."""
                step = FRAME_MS * 32
                for index in range(0, len(pcm), step):
                    await ws.send(pcm[index : index + step])
                    if index % (step * 32) == 0:
                        await asyncio.sleep(0)
                await ws.send('{"eos":true}')

            sender = asyncio.create_task(send())
            try:
                async for payload in ws:
                    event = json.loads(payload)
                    if (
                        event["v"] != 1
                        or event["capture_id"] != key
                        or event["sequence"] != len(events) + 1
                        or (events and event["stream_id"] != events[0]["stream_id"])
                    ):
                        raise ValueError("Broken stream identity or sequence")
                    event["arrival_ms"] = (time.monotonic() - start) * 1000
                    events.append(event)
                    if event["type"] == "complete":
                        await sender
                        if event["audio_received_ms"] != len(pcm) / 32:
                            raise ValueError("Incomplete audio accounting")
                        return events
                    if event["type"] in {"cancelled", "error"}:
                        raise ValueError(event["reason"])
            finally:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
        raise ValueError("Missing complete event")

    async def run(self, limit: int | None, workers: int) -> None:
        """Commit each successful recording atomically. Fail on persistent errors."""
        rows = self.corpus.pending("ctc", limit)
        queue = iter(rows)
        completed = 0
        started = time.monotonic()

        async def worker() -> None:
            """Process independent captures sequentially per worker."""
            nonlocal completed
            for key, path, checksum, _ in queue:
                pcm = self.corpus.read(self.root / path)
                if digest(pcm) != checksum:
                    raise ValueError("Audio changed")
                events: list[dict[str, Any]] = []
                for attempt in range(3):
                    try:
                        events = await asyncio.wait_for(self.capture(key, pcm), 60)
                        break
                    except Exception as exc:
                        LOG.warning(
                            "Capture %s failed: %s", key[:12], type(exc).__name__
                        )
                        if attempt == 2:
                            raise
                        await asyncio.sleep(2**attempt)
                flags = [e["is_final"] for e in events if e["type"] == "hypothesis"]
                with self.corpus.db:
                    self.corpus.db.execute(
                        "INSERT INTO ctc VALUES (?,?,?,?,?,?,?)",
                        (
                            key,
                            pack(events),
                            len(events),
                            flags.count(False),
                            flags.count(True),
                            FRAME_MS,
                            MODEL,
                        ),
                    )
                completed += 1
                LOG.debug("Saved %s: %d events", key[:12], len(events))
                if completed % 100 == 0 or completed == len(rows):
                    LOG.info(
                        "CTC %d/%d in %.1fs",
                        completed,
                        len(rows),
                        time.monotonic() - started,
                    )

        await asyncio.gather(*(worker() for _ in range(workers)))


def main() -> int:
    """:return: Zero on successful completion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["index", "ctc", "tdt"])
    parser.add_argument("root", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--model", type=Path, help="Downloaded v2 NeMo archive for TDT")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    os.umask(0o077)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.getLogger("websockets").setLevel(logging.WARNING)
    corpus = Corpus(args.database)
    if args.stage == "index":
        corpus.index(args.root)
    elif args.stage == "ctc":
        asyncio.run(Bridge(corpus, args.root).run(args.limit, args.workers))
    else:
        if not args.model:
            parser.error("--model is required for TDT")
        from .offline import Offline

        Offline(corpus, args.root, args.model).run(args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
