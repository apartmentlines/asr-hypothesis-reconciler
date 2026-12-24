"""Evaluate streaming contracts, independent overlaps and end-to-end replay latency."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from asr_hypothesis_reconciler import RecognitionEvent, TranscriptAssembler, TreeScorer
from asr_hypothesis_reconciler.alignment import Words

from .corpus import Corpus, unpack
from .metrics import Errors, tokens
from .pairs import Pair, Pairs

LOG = logging.getLogger(__name__)


def percentiles(values: list[float]) -> list[float]:
    """:return: Median, 95th and 99th percentiles or an empty array."""
    return [float(x) for x in np.percentile(values, [50, 95, 99])] if values else []


def rollback(previous: list[str], current: list[str]) -> int:
    """:return: Number of words withdrawn from the prior preview."""
    for index, (old, new) in enumerate(zip(previous, current)):
        if old != new:
            return len(previous) - index
    return max(0, len(previous) - len(current))


@dataclass
class Performance:
    """Per-call wall time with in-memory events, excluding file I/O and scoring."""

    cold: list[float] = field(default_factory=list)
    warm: list[float] = field(default_factory=list)
    final: list[float] = field(default_factory=list)
    flush: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, list[float]]:
        """:return: Session-first, subsequent, provider-final and end-of-stream ms."""
        return {name: percentiles(values) for name, values in vars(self).items()}


class Replay:
    """Check every authoritative scoped result and replay each recording twice."""

    def __init__(self, corpus: Corpus, split: str) -> None:
        """:param split: Development, locked voicemail test or external reference set."""
        self.corpus = corpus
        self.split = split
        self.performance = Performance()
        self.violations = 0
        self.finals = 0
        self.incomplete = 0
        self.divergence = 0
        self.withdrawn = 0
        self.stable_withdrawn = 0
        self.updates = 0
        self.delays: list[float] = []

    def stream(self, events: list[dict[str, Any]], timing: bool, measure: bool) -> str:
        """Measure full normalization and reconstruction, then validate authority."""
        start = time.perf_counter_ns()
        assembler = TranscriptAssembler(timing=timing)
        previous: list[str] = []
        agreed: list[str] = []
        first_seen: list[int] = []
        for index, raw in enumerate(events):
            if index:
                start = time.perf_counter_ns()
            assembler.observe(raw)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if not measure:
                continue
            perf = self.performance
            (perf.warm if index else perf.cold).append(elapsed)
            if raw["type"] != "hypothesis":
                continue
            final = raw["is_final"]
            text = raw["transcript"]
            if final:
                perf.final.append(elapsed)
                if tokens(text):
                    self.finals += 1
                    segments = assembler.segments
                    if (
                        not segments
                        or segments[-1].segment_id != raw["segment_id"]
                        or segments[-1].text != text.strip()
                        or segments[-1].provisional
                    ):
                        self.violations += 1
            current = tokens(text)
            stable = current if final else tokens(assembler.stable_preview())
            withdrawn = rollback(previous, current)
            self.withdrawn += withdrawn
            self.stable_withdrawn += rollback(agreed, stable)
            self.updates += 1
            kept = len(previous) - withdrawn
            first_seen = first_seen[:kept] + [index] * (len(current) - kept)
            for position in range(
                min(kept, len(agreed)), min(len(stable), len(current))
            ):
                self.delays.append(index - first_seen[position])
            previous, agreed = ([], []) if final else (current, stable)
        start = time.perf_counter_ns()
        result = assembler.finish()
        if measure:
            self.performance.flush.append((time.perf_counter_ns() - start) / 1e6)
            self.incomplete += int(result.incomplete)
        return result.text

    def snapshots(self) -> dict[str, Any]:
        """Compare final-only and text and timing variants on the original WS streams."""
        if self.split == "external":
            query = """SELECT transcript,events FROM audio JOIN reference USING(id)
              JOIN ctc USING(id) ORDER BY id"""
            params = ()
        else:
            query = """SELECT transcript,events FROM audio JOIN tdt USING(id)
              JOIN ctc USING(id) JOIN selection USING(id)
              WHERE split=? AND excluded IS NULL ORDER BY id"""
            params = (self.split,)
        errors = {key: Errors() for key in ("final_only", "text", "timed")}
        for reference, blob in self.corpus.db.execute(query, params):
            events = unpack(blob)
            available = set(tokens(" ".join(e.get("transcript", "") for e in events)))
            finals = " ".join(e["transcript"] for e in events if e.get("is_final"))
            timed = self.stream(events, True, True)
            self.divergence += int(timed != self.stream(events, True, False))
            plain = self.stream(events, False, False)
            for key, text in zip(errors, (finals, plain, timed), strict=True):
                errors[key].add(tokens(reference), tokens(text), available)
        if not self.updates:
            raise ValueError("No scoped updates")
        return {
            "metrics": {k: e.summary() for k, e in errors.items()},
            "finals_checked": self.finals,
            "authority_violations": self.violations,
            "incomplete": self.incomplete,
            "divergent_replays": self.divergence,
            "raw_words_withdrawn_per_update": self.withdrawn / self.updates,
            "stable_words_withdrawn_per_update": self.stable_withdrawn / self.updates,
            "agreement_delay_events": percentiles(self.delays),
            "latency_ms": self.performance.summary(),
        }


def bootstrap(groups: dict[str, list[int]]) -> list[float]:
    """Compute a paired 95% interval for WER difference by caller group."""
    values = np.asarray(list(groups.values()), dtype=np.float64)
    generator = np.random.default_rng(42)
    indices = generator.integers(len(values), size=(2000, len(values)))
    totals = values[indices].sum(axis=1)
    return [float(x) for x in np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])]


def view(sequence: int, words: Words) -> RecognitionEvent:
    """:return: A clip-level rolling observation without fabricated authoritative scope."""
    return RecognitionEvent(
        "pair",
        str(sequence),
        sequence,
        " ".join(w.text for w in words),
        "partial" if sequence == 1 else "final",
        "window",
        0,
        "segment",
        words=words,
    )


class Rolling:
    """Compare only complete clip pairs, holding policy and inputs fixed."""

    def __init__(self, models: Path) -> None:
        """:param models: Directory of dev-calibrated JSON scorers."""
        self.models = {
            name: TreeScorer.load(models / f"{name}.json") for name in ("text", "timed")
        }

    def evaluate(self, pairs: list[Pair]) -> dict[str, Any]:
        """Measure baseline and learned reconstruction on each held-out recording."""
        if not pairs:
            raise ValueError("No held-out overlap pairs")
        metrics = {
            name: Errors()
            for name in ("append", "text", "text_tree", "timed", "timed_tree")
        }
        perf = {k: Performance() for k in metrics if k != "append"}
        groups: dict[str, dict[str, list[int]]] = {
            k: defaultdict(lambda: [0, 0]) for k in self.models
        }
        decisions = {k: 0 for k in self.models}
        for pair in pairs:
            combined = tokens(" ".join(w.text for w in pair.left + pair.right))
            available = set(combined)
            metrics["append"].add(pair.reference, combined, available)
            for name, source in (("text", pair.untimed()), ("timed", pair)):
                a, b = view(1, source.left), view(2, source.right)
                losses = []
                for variant, model in (
                    (name, None),
                    (name + "_tree", self.models[name]),
                ):
                    start = time.perf_counter_ns()
                    assembler = TranscriptAssembler(scorer=model)
                    assembler.observe(a)
                    mid = time.perf_counter_ns()
                    assembler.observe(b)
                    result = assembler.finish()
                    end = time.perf_counter_ns()
                    perf[variant].cold.append((mid - start) / 1e6)
                    perf[variant].final.append((end - mid) / 1e6)
                    decisions[name] += result.learned_decisions
                    output = tokens(result.text)
                    if set(output) - available:
                        raise ValueError("Unobserved token")
                    losses.append(
                        metrics[variant].add(pair.reference, output, available)
                    )
                group = groups[name][pair.group]
                group[0] += losses[1] - losses[0]
                group[1] += len(pair.reference)
        return {
            "metrics": {k: e.summary() for k, e in metrics.items()},
            "tree_decisions": decisions,
            "groups": len(groups["text"]),
            "tree_minus_baseline_wer_ci95": {
                k: bootstrap(v) for k, v in groups.items()
            },
            "latency_ms": {k: p.summary() for k, p in perf.items()},
        }


def main() -> int:
    """:return: Nonzero on an integrity failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("split", choices=["dev", "test", "external"])
    parser.add_argument("models", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    corpus = Corpus(args.database)
    db = corpus.db
    total = db.execute("SELECT count(*) FROM audio WHERE samples>0").fetchone()[0]
    if not total or db.execute("SELECT count(*) FROM ctc").fetchone()[0] != total:
        raise ValueError("Incomplete bridge collection")
    report = Replay(corpus, args.split).snapshots()
    LOG.info("Completed %s snapshot replay", args.split)
    pairs = list(Pairs(corpus).rows(args.split))
    results = dict(
        split=args.split, snapshots=report, rolling=Rolling(args.models).evaluate(pairs)
    )
    args.report.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return int(bool(report["authority_violations"] or report["divergent_replays"]))


if __name__ == "__main__":
    raise SystemExit(main())
