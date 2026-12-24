"""Small dependency-free evaluator for exported numeric LightGBM trees."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .alignment import Candidate


class TreeScorer:
    """Calibrated binary ranker over valid monotonic alignment paths only."""

    def __init__(self, trees: list[Any], margin: float) -> None:
        """:param margin: Minimum probability gap, calibrated on development recordings."""
        if not trees or not 0 <= margin <= 1:
            raise ValueError("Invalid ranker")
        self.trees = trees
        self.margin = margin

    @classmethod
    def bundled(cls, *, timing: bool = True) -> TreeScorer:
        """:return: The bundled timed or text-only voicemail ranker."""
        name = "timed.json" if timing else "text.json"
        return cls.load(Path(__file__).with_name(name))

    @classmethod
    def load(cls, path: Path) -> TreeScorer:
        """Load a plain JSON model from the matching feature schema."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "parakeet-seam-v1":
            raise ValueError("Unsupported scorer schema")
        return cls(data["trees"], data["margin"])

    def predict(self, features: tuple[float, ...]) -> float:
        """:return: Probability of being a minimum-edit path."""
        total = 0.0
        for tree in self.trees:
            node = tree
            while isinstance(node, list):
                feature, threshold, left, right = node
                node = left if features[feature] <= threshold else right
            total += node
        return 1.0 / (1.0 + math.exp(-total))

    def select(self, paths: list[Candidate]) -> int | None:
        """Abstain when no path is convincing or the competing scores are close."""
        ranked = sorted(
            ((self.predict(c.features), i) for i, c in enumerate(paths)), reverse=True
        )
        if (
            len(ranked) < 2
            or ranked[0][0] < 0.5
            or ranked[0][0] - ranked[1][0] <= self.margin
        ):
            return None
        return ranked[0][1]
