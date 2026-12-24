"""Index immutable PCM recordings and persist independently resumable model results."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import zlib
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)
SCHEMA = """
CREATE TABLE IF NOT EXISTS audio(
 id TEXT PRIMARY KEY, path TEXT UNIQUE, pcm_hash TEXT, speaker_group TEXT,
 split TEXT CHECK(split IN ('train','dev','test')), samples INTEGER);
CREATE TABLE IF NOT EXISTS ctc(
 id TEXT PRIMARY KEY REFERENCES audio, events BLOB NOT NULL, frames INTEGER,
 partials INTEGER, finals INTEGER, frame_ms INTEGER, model TEXT);
CREATE TABLE IF NOT EXISTS tdt(
 id TEXT PRIMARY KEY REFERENCES audio, transcript TEXT NOT NULL, words BLOB,
 model_sha256 TEXT, batch_size INTEGER);
CREATE TABLE IF NOT EXISTS reference(
 id TEXT PRIMARY KEY REFERENCES audio, transcript TEXT, provenance TEXT);
CREATE VIEW IF NOT EXISTS ready AS
 SELECT audio.*,tdt.transcript AS pseudo_label,reference.transcript AS human,
 ctc.partials,ctc.finals FROM audio JOIN tdt USING(id) JOIN ctc USING(id)
 LEFT JOIN reference USING(id);
CREATE VIEW IF NOT EXISTS review_queue AS
 SELECT id,path,split,pseudo_label,partials,finals FROM ready
 WHERE (length(trim(pseudo_label))=0 AND partials+finals>0)
 OR (length(trim(pseudo_label))>0 AND partials+finals=0);
"""


def digest(data: bytes) -> str:
    """:return: Stable SHA-256 identifier."""
    return hashlib.sha256(data).hexdigest()


def pack(value: object) -> bytes:
    """:return: Lossless compressed JSON."""
    return zlib.compress(json.dumps(value, ensure_ascii=False).encode(), 3)


def unpack(blob: bytes) -> list[dict[str, Any]]:
    """:return: Decoded event or timestamp array."""
    return json.loads(zlib.decompress(blob))


class Corpus:
    """Keep audio, raw bridge traces and offline pseudo-labels in separate tables."""

    def __init__(self, database: Path) -> None:
        """:param database: Private, local SQLite path."""
        self.db = sqlite3.connect(database, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    @staticmethod
    def read(path: Path) -> bytes:
        """:raises ValueError: Invalid or truncated 16 kHz PCM input."""
        import soundfile as sf
        import soxr

        data, rate = sf.read(path, dtype="int16", always_2d=True)
        if data.shape[1] != 1:
            raise ValueError("Empty or non-mono recording")
        if len(data) and rate != 16000:
            data = soxr.resample(data, rate, 16000)
        return data.astype("<i2").tobytes()

    def index(self, root: Path) -> None:
        """Group callers and exact duplicate audio together before generating events."""
        rows = []
        parents: dict[str, str] = {}

        def group(key: str) -> str:
            """Find the canonical identity in a connected component."""
            while key != parents.setdefault(key, key):
                key = parents[key]
            return key

        for path in sorted(root.rglob("*.wav")):
            relative = str(path.relative_to(root))
            fields = path.stem.split("--")
            caller = fields[1] if len(fields) == 3 else ""
            pcm = self.read(path)
            fingerprint = digest(pcm)
            speaker = digest(f"caller:{caller}".encode())
            if pcm:
                parents[group(fingerprint)] = group(speaker)
            rows.append(
                (
                    digest(relative.encode()),
                    relative,
                    fingerprint,
                    speaker,
                    len(pcm) // 2,
                )
            )
        if not rows:
            raise ValueError("No WAV files found")
        records = []
        for key, relative, fingerprint, speaker, samples in rows:
            identity = group(speaker)
            bucket = int(identity[:8], 16) % 100
            split = "test" if bucket < 10 else "dev" if bucket < 20 else "train"
            records.append((key, relative, fingerprint, identity, split, samples))
        if self.db.execute("SELECT count(*) FROM audio").fetchone()[0]:
            if sorted(records) != sorted(self.db.execute("SELECT * FROM audio")):
                raise ValueError("Inventory changed. Use a new database.")
        else:
            with self.db:
                self.db.executemany("INSERT INTO audio VALUES (?,?,?,?,?,?)", records)
        for row in self.db.execute(
            "SELECT split,count(*),count(distinct speaker_group),sum(samples)/57600000.0 "
            "FROM audio GROUP BY split"
        ):
            LOG.info("Split %s: %d files, %d groups, %.2f hours", *row)

    def pending(self, stage: str, limit: int | None) -> list[tuple[str, str, str, int]]:
        """:return: Missing observations sorted by duration for batching."""
        if stage not in {"ctc", "tdt"}:
            raise ValueError(stage)
        return self.db.execute(
            f"SELECT id,path,pcm_hash,samples FROM audio LEFT JOIN {stage} USING(id) "
            f"WHERE samples>0 AND {stage}.id IS NULL ORDER BY samples DESC,id LIMIT ?",
            (limit or -1,),
        ).fetchall()
