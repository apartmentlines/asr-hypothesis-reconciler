"""Transcribe complete recordings with the pinned NVIDIA TDT checkpoint."""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .corpus import Corpus, digest, pack

LOG = logging.getLogger(__name__)
SHA256 = "d99e39955c9d3d0350d8fb7c75e40c64a2b2eaeb003883d7c941fd2e8747b28c"
Row = tuple[str, str, str, int]


class Offline:
    """Run duration-bucketed inference on the same PCM sent to the bridge."""

    def __init__(self, corpus: Corpus, root: Path, model: Path) -> None:
        """:raises ValueError: Checkpoint integrity verification failed."""
        self.corpus = corpus
        self.root = root
        checksum = hashlib.sha256()
        with model.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(block)
        if checksum.hexdigest() != SHA256:
            raise ValueError("Unexpected TDT checkpoint")
        from nemo.collections.asr.models import ASRModel
        from omegaconf import OmegaConf

        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.set_float32_matmul_precision("high")
        self.model: Any = ASRModel.restore_from(
            str(model), map_location=torch.device("cpu")
        )
        self.model.eval().cuda()
        OmegaConf.update(
            self.model.cfg.decoding,
            "greedy.use_cuda_graph_decoder",
            False,
            force_add=True,
        )
        self.model.change_decoding_strategy(self.model.cfg.decoding, verbose=False)
        self.model.preprocessor.featurizer.dither = 0.0

    def batch(self, rows: list[Row]) -> None:
        """Save one validated full-length transcript and timed words per input."""
        arrays = []
        for _, path, checksum, _ in rows:
            pcm = self.corpus.read(self.root / path)
            if digest(pcm) != checksum:
                raise ValueError("Changed PCM")
            arrays.append(np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0)
        with torch.inference_mode():
            results = self.model.transcribe(
                audio=arrays,
                batch_size=len(rows),
                timestamps=True,
                verbose=False,
                num_workers=0,
            )
        with self.corpus.db:
            for row, result in zip(rows, results, strict=True):
                words = result.timestamp.get("word", [])
                self.corpus.db.execute(
                    "INSERT INTO tdt VALUES (?,?,?,?,?)",
                    (row[0], result.text, pack(words), SHA256, len(rows)),
                )
                LOG.debug("Saved %s, %d words", row[0][:12], len(words))

    def run(self, limit: int | None) -> None:
        """Reduce batch size on memory pressure, never truncate long audio."""
        rows = self.corpus.pending("tdt", limit)
        index = 0
        started = time.monotonic()
        maximum = 16
        while index < len(rows):
            duration = rows[index][3] / 16000
            count = min(maximum, max(1, int(300 / duration)), len(rows) - index)
            try:
                self.batch(rows[index : index + count])
            except torch.cuda.OutOfMemoryError:
                if count == 1:
                    raise
                maximum = count // 2
                LOG.warning("Reducing batch limit to %d", maximum)
                torch.cuda.empty_cache()
                continue
            index += count
            if index == len(rows) or index % 100 < count or index < 5:
                LOG.info(
                    "TDT %d/%d in %.1fs, peak %.0f MiB",
                    index,
                    len(rows),
                    time.monotonic() - started,
                    torch.cuda.max_memory_reserved() / 2**20,
                )
