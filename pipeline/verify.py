"""Validate all four text-only exports with the standalone runtime and standard library."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from asr_hypothesis_reconciler import TranscriptAssembler

LOG = logging.getLogger(__name__)


class Verification:
    """Check every recording for ordering, authority, split isolation and repeatability."""

    def __init__(self) -> None:
        """Initialize a fresh export audit."""
        self.groups: dict[str, str] = {}
        self.ids: set[str] = set()
        self.finals = 0
        self.partials = 0
        self.output = hashlib.sha256()

    def check(self, row: dict[str, Any], partition: str) -> None:
        """:raises ValueError: Export or replay invariants were violated."""
        key = row["id"]
        split = row["split"]
        if key in self.ids or self.groups.setdefault(row["group"], split) != split:
            raise ValueError("Duplicate ID or group leakage")
        self.ids.add(key)
        if partition != ("excluded" if row["excluded"] else split):
            raise ValueError("Wrong partition")
        events = row["events"]
        if not row["samples"]:
            if events or row["excluded"] != "empty_audio":
                raise ValueError("Invalid empty audio")
            return
        if not events or events[-1]["type"] != "complete":
            raise ValueError("Missing bridge terminal")
        first = TranscriptAssembler(timing=False)
        second = TranscriptAssembler(timing=False)
        for index, event in enumerate(events, 1):
            if event["sequence"] != index:
                raise ValueError("Missing or repeated sequence")
            raw = dict(event, capture_id=key, stream_id=key)
            if first.observe(raw) != second.observe(raw):
                raise ValueError("Non-repeatable preview")
            if event["type"] == "hypothesis":
                if event["is_final"]:
                    self.finals += 1
                    text = event["transcript"].strip()
                    if (
                        any(c.isalnum() for c in text)
                        and first.segments[-1].text != text
                    ):
                        raise ValueError("Authority violation")
                else:
                    self.partials += 1
        result = first.finish()
        if result != second.finish() or result.gaps:
            raise ValueError("Divergent final or sequence gap")
        self.output.update(json.dumps([key, result.text, result.incomplete]).encode())

    def run(self, directory: Path) -> dict[str, object]:
        """:return: Safe aggregate counts and deterministic transcript digest."""
        counts: dict[str, int] = {}
        for name in ("train", "dev", "test", "excluded"):
            counts[name] = 0
            with gzip.open(
                directory / f"{name}.jsonl.gz", "rt", encoding="utf-8"
            ) as source:
                for line in source:
                    self.check(json.loads(line), name)
                    counts[name] += 1
            LOG.debug("Verified %d %s rows", counts[name], name)
        return dict(
            rows=counts,
            groups=len(self.groups),
            finals=self.finals,
            partials=self.partials,
            replay_sha256=self.output.hexdigest(),
        )


def main() -> int:
    """:return: Zero on a successful export audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    report = Verification().run(args.directory)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    LOG.info("Verified %s", report["rows"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
