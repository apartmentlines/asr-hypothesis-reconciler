"""Verify split isolation, restart behavior, and text-only corpus projection."""

from __future__ import annotations

import gzip
import json
import wave
from pathlib import Path

import pytest

from pipeline.corpus import Corpus, pack
from pipeline.prepare import Preparation


def test_connected_callers_resumption_and_immutable_inventory(tmp_path: Path) -> None:
    """A repeated PCM recording connects all clips for both caller IDs."""
    corpus = Corpus(tmp_path / "test.sqlite")
    for index, (caller, value) in enumerate(
        [("A", 1), ("A", 2), ("B", 1), ("B", 3), ("C", 0)]
    ):
        with wave.open(str(tmp_path / f"{index}--{caller}--test.wav"), "wb") as audio:
            audio.setparams((1, 2, 8000, 0, "NONE", ""))
            audio.writeframes(b"\x00\x00" * (value * 80))
    corpus.index(tmp_path)
    corpus.index(tmp_path)
    assert len(corpus.pending("ctc", None)) == 4
    assert (
        corpus.db.execute(
            "SELECT count(distinct speaker_group) FROM audio WHERE samples>0"
        ).fetchone()[0]
        == 1
    )
    assert corpus.pending("tdt", 1)[0][-1] == 480
    next(tmp_path.glob("*.wav")).rename(tmp_path / "changed.wav")
    with pytest.raises(ValueError, match="Inventory"):
        corpus.index(tmp_path)


def test_preparation_audit_and_projection(tmp_path: Path) -> None:
    """Require both models and isolate likely Spanish without destroying evidence."""
    corpus = Corpus(tmp_path / "test.sqlite")
    corpus.db.execute("CREATE TABLE language(id TEXT,language TEXT,en REAL,es REAL)")
    prep = Preparation(corpus)
    for key, language in [("a", "en"), ("b", "es")]:
        corpus.db.execute(
            "INSERT INTO audio VALUES (?,?,?,?,?,?)", (key, key, key, key, "dev", 16000)
        )
        corpus.db.execute(
            "INSERT INTO language VALUES (?,?,?,?)", (key, language, 0.9, 0.1)
        )
        corpus.db.execute(
            "INSERT INTO tdt VALUES (?,?,?,?,?)",
            (key, "Can I come in tomorrow?", pack([]), "sha", 1),
        )
        with pytest.raises(ValueError, match="Incomplete"):
            prep.verify()
        events = [
            dict(
                sequence=1,
                type="hypothesis",
                transcript="hi",
                is_final=False,
                alternatives=[dict(words=[])],
                capture_id=key,
                stream_id="s",
                v=1,
            ),
            dict(
                sequence=2,
                type="complete",
                audio_received_ms=1000,
                capture_id=key,
                stream_id="s",
                v=1,
            ),
        ]
        corpus.db.execute(
            "INSERT INTO ctc VALUES (?,?,?,?,?,?,?)",
            (key, pack(events), 2, 1, 0, 80, "ctc"),
        )
    prep.publish(tmp_path)
    with gzip.open(tmp_path / "dev.jsonl.gz", "rt") as stream:
        item = json.loads(stream.read())
        assert item["id"] == "a"
        assert "alternatives" not in item["events"][0]
    with gzip.open(tmp_path / "excluded.jsonl.gz", "rt") as stream:
        assert json.loads(stream.read())["excluded"] == "likely_spanish"
    assert not corpus.pending("ctc", None)
