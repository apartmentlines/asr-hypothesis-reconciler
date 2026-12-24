"""Screen for non-English audio locally, independently of English ASR bias."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

from .corpus import Corpus, digest

LOG = logging.getLogger(__name__)
CHECKPOINT = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
WEIGHTS = "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"


class LanguageScreen:
    """Estimate language on the first thirty seconds using only language logits."""

    def __init__(self, model: Path) -> None:
        """:param model: Local pinned openai/whisper-tiny directory."""
        if digest((model / "model.safetensors").read_bytes()) != WEIGHTS:
            raise ValueError("Unexpected language model weights")
        torch.set_num_threads(6)
        self.encoder = WhisperFeatureExtractor.from_pretrained(
            str(model), local_files_only=True
        )
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(model), local_files_only=True
        ).eval()
        self.labels: dict[str, int] = self.model.generation_config.to_dict()[
            "lang_to_id"
        ]
        start = self.model.config.decoder_start_token_id
        if start is None:
            raise ValueError("Missing decoder start token")
        self.start = start

    def run(self, root: Path, corpus: Corpus) -> None:
        """Save the winning language and English and Spanish scores per recording."""
        db = corpus.db
        db.execute("""CREATE TABLE IF NOT EXISTS language(
         id TEXT PRIMARY KEY REFERENCES audio, language TEXT, confidence REAL,
         en REAL, es REAL, revision TEXT)""")
        rows = db.execute(
            """SELECT id,path,pcm_hash FROM audio LEFT JOIN language USING(id)
          WHERE samples>0 AND language.id IS NULL ORDER BY path"""
        ).fetchall()
        for offset in range(0, len(rows), 8):
            batch = rows[offset : offset + 8]
            arrays = []
            for _, path, checksum in batch:
                pcm = corpus.read(root / path)
                if digest(pcm) != checksum:
                    raise ValueError("Audio changed")
                arrays.append(
                    np.frombuffer(pcm[:960000], dtype="<i2").astype("float32") / 32768
                )
            features = self.encoder(
                arrays, sampling_rate=16000, return_tensors="pt"
            ).input_features
            start = torch.full((len(batch), 1), self.start)
            with torch.inference_mode():
                outputs = self.model(input_features=features, decoder_input_ids=start)
                probs = (
                    outputs.logits[:, 0, list(self.labels.values())]
                    .softmax(-1)
                    .tolist()
                )
            with db:
                for (key, _, _), scores in zip(batch, probs, strict=True):
                    estimates = dict(zip(self.labels, scores, strict=True))
                    winner = max(estimates, key=estimates.__getitem__)
                    db.execute(
                        "INSERT INTO language VALUES (?,?,?,?,?,?)",
                        (
                            key,
                            winner[2:-2],
                            estimates[winner],
                            estimates["<|en|>"],
                            estimates["<|es|>"],
                            CHECKPOINT,
                        ),
                    )
            if offset % 200 == 0:
                LOG.info("Screened %d/%d", offset + len(batch), len(rows))


def main() -> int:
    """:return: Zero after all scores are saved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    LanguageScreen(args.model).run(args.root, Corpus(args.database))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
