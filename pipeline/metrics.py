"""Corpus-level word alignment, error categories and copy-oracle lower bounds."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from asr_hypothesis_reconciler.events import normalize


def tokens(text: str) -> list[str]:
    """Normalize case and punctuation without expanding or rewriting numbers."""
    return [key for part in re.findall(r"\S+", text) if (key := normalize(part))]


@dataclass
class Errors:
    """Accumulate counts before division, including empty system responses."""

    words: int = 0
    recordings: int = 0
    substitutions: int = 0
    deleted: int = 0
    observed_deletions: int = 0
    inserted: int = 0
    duplicates: int = 0
    repetitions: int = 0
    lost_repetitions: int = 0
    unavailable: int = 0

    def add(self, reference: list[str], output: list[str], available: set[str]) -> int:
        """Count repeated insertions and missing adjacent word pairs conservatively."""
        self.words += len(reference)
        self.recordings += 1
        self.unavailable += sum(w not in available for w in reference)
        reference_pairs = Counter(a for a, b in zip(reference, reference[1:]) if a == b)
        observed_pairs = Counter(a for a, b in zip(output, output[1:]) if a == b)
        self.repetitions += sum(reference_pairs.values())
        self.lost_repetitions += sum((reference_pairs - observed_pairs).values())
        ops = Levenshtein.editops(reference, output)
        for op, source, index in ops:
            if op == "replace":
                self.substitutions += 1
            elif op == "delete":
                self.deleted += 1
                self.observed_deletions += int(reference[int(source)] in available)
            else:
                self.inserted += 1
                index = int(index)
                if output[index] in output[max(0, index - 8) : index]:
                    self.duplicates += 1
        return len(ops)

    def summary(self) -> dict[str, int | float]:
        """:return: Aggregate word rates and denominators."""
        total = max(1, self.words)
        return {
            "n": self.recordings,
            "words": self.words,
            "wer": (self.substitutions + self.deleted + self.inserted) / total,
            "insertions": self.inserted / total,
            "omissions": self.deleted / total,
            "observed_deletions": self.observed_deletions / total,
            "duplicates": self.duplicates / total,
            "substitutions": self.substitutions / total,
            "repeated_pairs": self.repetitions,
            "lost_pairs": self.lost_repetitions,
            "unavailable": self.unavailable / total,
        }
