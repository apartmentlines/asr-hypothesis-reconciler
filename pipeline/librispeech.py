"""Import the separate OpenSLR 12 test-clean benchmark with its published references."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import tarfile
from pathlib import Path

from .corpus import Corpus, digest

LOG = logging.getLogger(__name__)
SOURCE = "OpenSLR 12 LibriSpeech test-clean CC BY 4.0"


class Benchmark:
    """Keep the external speech benchmark independent of voicemail splits."""

    def __init__(self, directory: Path) -> None:
        """:param directory: Private data directory containing test-clean.tar.gz."""
        self.directory = directory

    def prepare(self) -> None:
        """Verify archive integrity and index audio with speaker and text."""
        archive = self.directory / "test-clean.tar.gz"
        checksum = hashlib.md5(usedforsecurity=False)
        with archive.open("rb") as archive_stream:
            for block in iter(lambda: archive_stream.read(1 << 20), b""):
                checksum.update(block)
        if checksum.hexdigest() != "32fa31d27d2e1cad72775fee3f4849a9":
            raise ValueError("Unexpected OpenSLR archive")
        root = self.directory / "test-clean"
        root.mkdir(exist_ok=True)
        corpus = Corpus(self.directory / "external.sqlite")
        labels: dict[str, str] = {}
        files: list[Path] = []
        with tarfile.open(archive, "r|gz") as source:
            for item in source:
                if not item.isfile() or not item.name.endswith((".trans.txt", ".flac")):
                    continue
                stream = source.extractfile(item)
                if stream is None:
                    raise ValueError("Unreadable archive member")
                if item.name.endswith(".flac"):
                    path = root / Path(item.name).name
                    path.write_bytes(stream.read())
                    files.append(path)
                else:
                    for line in stream.read().decode().splitlines():
                        key, text = line.split(" ", 1)
                        labels[key] = text
        if len(files) != 2620 or len(labels) != len(files):
            raise ValueError("Incomplete benchmark")
        with corpus.db:
            for path in files:
                audio = corpus.read(path)
                key = path.stem
                corpus.db.execute(
                    "INSERT OR IGNORE INTO audio VALUES (?,?,?,?,?,?)",
                    (
                        key,
                        path.name,
                        digest(audio),
                        key.split("-")[0],
                        "test",
                        len(audio) // 2,
                    ),
                )
                corpus.db.execute(
                    "INSERT OR IGNORE INTO reference VALUES (?,?,?)",
                    (key, labels[key], SOURCE),
                )
        LOG.info("Imported %d external test recordings", len(files))


def main() -> int:
    """:return: Zero for a complete benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    Benchmark(args.directory).prepare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
