"""Fit path rankers on training pairs and calibrate abstention without touching test."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from rapidfuzz.distance import Levenshtein

from asr_hypothesis_reconciler import TreeScorer
from asr_hypothesis_reconciler.alignment import Aligner, Candidate

from .corpus import Corpus
from .metrics import tokens
from .pairs import Pair, Pairs

LOG = logging.getLogger(__name__)
MARGINS = (0.0, 0.05, 0.10, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0)


def compact(node: dict[str, Any]) -> Any:
    """Export only numeric comparisons and leaf score contributions."""
    if "leaf_value" in node:
        return node["leaf_value"]
    if node["decision_type"] != "<=":
        raise ValueError("Only numeric trees are supported")
    return [
        node["split_feature"],
        node["threshold"],
        compact(node["left_child"]),
        compact(node["right_child"]),
    ]


def costs(pair: Pair, paths: list[Candidate]) -> list[int]:
    """:return: Word-edit pseudo-label loss for each feasible reconstruction."""
    return [
        Levenshtein.distance(
            pair.reference,
            tokens(" ".join(w.text for w in path.apply(pair.left, pair.right))),
        )
        for path in paths
    ]


class Training:
    """Learn from unique word-error preferences, giving one vote per recording."""

    def __init__(self, train: list[Pair], dev: list[Pair]) -> None:
        """:raises ValueError: Leakage, duplicate recordings or incomplete splits."""
        if not train or not dev or {p.group for p in train} & {p.group for p in dev}:
            raise ValueError("Expected disjoint nonempty groups")
        if len({p.key for p in train + dev}) != len(train) + len(dev):
            raise ValueError("Repeated examples")
        self.train = train
        self.dev = dev

    def fit(self) -> list[Any]:
        """Ignore equal-loss decisions. Downweight ties between optimal seams."""
        features = []
        labels = []
        weights = []
        informative = 0
        for pair in self.train:
            if Aligner.separate(pair.left, pair.right):
                continue
            paths = Aligner.paths(pair.left, pair.right)
            losses = costs(pair, paths)
            best = min(losses)
            if best == max(losses):
                continue
            informative += 1
            winners = losses.count(best)
            for candidate, loss in zip(paths, losses, strict=True):
                features.append(candidate.features)
                labels.append(int(loss == best))
                weights.append(
                    1.0 / (winners if loss == best else len(paths) - winners)
                )
        if informative < 50:
            raise ValueError("Insufficient non-tied path supervision")
        LOG.info("Training on %d useful pairs, %d paths", informative, len(labels))
        x = np.asarray(features)
        dataset = lgb.Dataset(x, label=np.asarray(labels), weight=np.asarray(weights))
        params = dict(
            objective="binary",
            learning_rate=0.08,
            num_leaves=7,
            min_data_in_leaf=18,
            lambda_l2=1.0,
            num_threads=2,
            deterministic=True,
            force_col_wise=True,
            seed=37,
            verbosity=-1,
        )
        model = lgb.train(params, dataset, num_boost_round=45)
        trees = [compact(t["tree_structure"]) for t in model.dump_model()["tree_info"]]
        exported = TreeScorer(trees, 0)
        scores = [exported.predict(f) for f in features]
        if not np.allclose(scores, model.predict(x), atol=1e-9, rtol=0):
            raise ValueError("Exported scores differ from LightGBM")
        return trees

    def calibrate(self, trees: list[Any]) -> tuple[float, dict[float, int]]:
        """Minimize dev edits. Break ties in favor of higher abstention."""
        totals = {m: 0 for m in MARGINS}
        for pair in self.dev:
            paths = Aligner.paths(pair.left, pair.right)
            baseline, uncertain = Aligner.baseline(paths)
            if Aligner.separate(pair.left, pair.right) or not Aligner.eligible(
                paths, uncertain
            ):
                continue
            losses = costs(pair, paths)
            for margin in MARGINS:
                choice = TreeScorer(trees, margin).select(paths)
                if choice is not None and not Aligner.preserves(
                    pair.left, pair.right, paths[baseline], paths[choice]
                ):
                    choice = None
                totals[margin] += losses[baseline if choice is None else choice]
        return min(MARGINS, key=lambda m: (totals[m], -m)), totals

    def save(self, destination: Path) -> None:
        """Write a reproducible, portable candidate without runtime ML imports."""
        trees = self.fit()
        margin, errors = self.calibrate(trees)
        LOG.info("Calibrated margin %.2f, eligible dev edit totals %s", margin, errors)
        data = dict(
            schema="parakeet-seam-v1",
            margin=margin,
            trees=trees,
            train=len(self.train),
            dev=len(self.dev),
        )
        destination.write_text(
            json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8"
        )


def main() -> int:
    """:return: Zero when both rankers are trained and export-verified."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    args.output.mkdir(exist_ok=True, parents=True)
    pairs = Pairs(Corpus(args.database))
    train = list(pairs.rows("train"))
    dev = list(pairs.rows("dev"))
    LOG.info("Split sizes train=%d dev=%d", len(train), len(dev))
    Training([p.untimed() for p in train], [p.untimed() for p in dev]).save(
        args.output / "text.json"
    )
    Training(train, dev).save(args.output / "timed.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
