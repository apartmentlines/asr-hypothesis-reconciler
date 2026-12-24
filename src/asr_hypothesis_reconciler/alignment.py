"""Bounded semi-global alignment with conservative, copy-only seam selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .events import Word, normalize

TAIL = 24
TOLERANCE_MS = 160.0
Words = tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class Candidate:
    """One monotonic path through a suffix and prefix, with a single copy seam."""

    keep: int
    skip: int
    score: float
    anchors: int
    timed: int
    features: tuple[float, ...]

    @property
    def exact(self) -> bool:
        """Identify paths without substitutions or gaps."""
        return self.features[4:6] == (0, 0)

    @property
    def distinct(self) -> int:
        """Count distinct matching words, discounting repeated anchors."""
        return int(self.features[10])

    def apply(self, left: Words, right: Words) -> Words:
        """:return: Unchanged observed tokens in chronological order."""
        return left[: self.keep] + right[self.skip :]


class Scorer(Protocol):
    """A scorer can only select an existing path or abstain."""

    def select(self, paths: list[Candidate]) -> int | None:
        """:return: A candidate index or a deterministic fallback request."""
        ...


@dataclass(frozen=True, slots=True)
class Alignment:
    """Selected output and any unresolved ambiguity."""

    words: Words
    uncertain: bool = False
    learned: bool = False


def distance(a: Word, b: Word) -> float | None:
    """:return: Absolute onset difference, treating absent anchors explicitly."""
    if a.start_ms is None or b.start_ms is None:
        return None
    return abs(a.start_ms - b.start_ms)


def compatible(a: Word, b: Word) -> bool:
    """Reject acoustically distinct words even if their surfaces match."""
    d = distance(a, b)
    if d is None:
        return True
    if a.end_ms is not None and b.end_ms is not None:
        return (
            max(a.start_ms or 0, b.start_ms or 0) < min(a.end_ms, b.end_ms) and d <= 240
        )
    return d <= TOLERANCE_MS


class Aligner:
    """Enumerate bounded overlap paths and select one supported realization."""

    def __init__(self, scorer: Scorer | None = None) -> None:
        """:param scorer: Optional calibrated candidate ranker."""
        self.scorer = scorer

    @staticmethod
    def paths(left: Words, right: Words) -> list[Candidate]:
        """Find the best edit path for every right endpoint with a free left prefix."""
        a, b = left[-TAIL:], right[:TAIL]
        x, y = [normalize(w.text) for w in a], [normalize(w.text) for w in b]
        n, m = len(a), len(b)
        base = len(left) - n
        gap = 1.4
        table = [[0.0] + [-gap * j for j in range(1, m + 1)] for _ in range(n + 1)]
        back = [bytearray(m + 1) for _ in range(n + 1)]
        for i, old in enumerate(a, 1):
            prev, row = table[i - 1], table[i]
            for j, new in enumerate(b, 1):
                match = bool(x[i - 1]) and x[i - 1] == y[j - 1]
                same = compatible(old, new)
                d = distance(old, new)
                neighbor = i > 1 and j > 1 and x[i - 2] == y[j - 2]
                lexical = 2.6 + 0.4 * neighbor if match else -1.6
                if match and old.confidence is not None and new.confidence is not None:
                    lexical += 0.25 * min(old.confidence, new.confidence)
                temporal = (
                    0.0 if d is None else (1.8 - d / TOLERANCE_MS if same else -6.0)
                )
                diagonal = prev[j - 1] + lexical + temporal
                deletion = prev[j] - gap
                insertion = row[j - 1] - gap
                best = max(diagonal, deletion, insertion)
                row[j] = best
                back[i][j] = 1 if best == diagonal else 2 if best == deletion else 3
        candidates: dict[tuple[int, int], Candidate] = {}
        for endpoint in range(1, m + 1):
            i, j = n, endpoint
            anchors: list[tuple[int, int]] = []
            substitutions = gaps = 0
            while i and j:
                op = back[i][j]
                if op == 1:
                    i -= 1
                    j -= 1
                    if x[i] and x[i] == y[j] and compatible(a[i], b[j]):
                        anchors.append((i, j))
                    else:
                        substitutions += 1
                elif op == 2:
                    i -= 1
                    gaps += 1
                else:
                    j -= 1
                    gaps += 1
            if not anchors:
                continue
            anchors.reverse()
            distances = [
                d for u, v in anchors if (d := distance(a[u], b[v])) is not None
            ]
            first, last = anchors[0], anchors[-1]
            score = table[n][endpoint]
            for u, v in dict.fromkeys((first, last)):
                if v + 1 == len(right) and u + 1 < n:
                    continue
                if u + 1 < n and v + 1 < m and x[u + 1] != y[v + 1] and u == last[0]:
                    continue
                if (
                    u
                    and a[u - 1].start_ms is not None
                    and b[v].start_ms is not None
                    and (a[u - 1].start_ms or 0) > (b[v].start_ms or 0)
                ):
                    continue
                conf = a[u].confidence
                other = b[v].confidence
                features = (
                    score,
                    float(len(anchors)),
                    float(len(distances)),
                    max(distances, default=-1.0),
                    float(substitutions),
                    float(gaps + j),
                    float(n - u),
                    float(v),
                    float(n - last[0] - 1),
                    float(first[1]),
                    float(len(set(x[p] for p, _ in anchors))),
                    conf if conf is not None else -1.0,
                    other if other is not None else -1.0,
                    float(u == first[0]),
                    float(endpoint),
                    float(n),
                    float(m),
                )
                candidate = Candidate(
                    base + u, v, score, len(anchors), len(distances), features
                )
                key = (base + u, v)
                if key not in candidates or candidates[key].score < score:
                    candidates[key] = candidate
        ordered = sorted(candidates.values(), key=lambda c: (-c.score, c.keep, c.skip))
        ordered.append(Candidate(len(left), 0, 0.0, 0, 0, (0.0,) * 17))
        return ordered

    @staticmethod
    def baseline(paths: list[Candidate]) -> tuple[int, bool]:
        """Require independent anchors and preserve the full input on weak evidence."""
        best = paths[0]
        if not best.anchors:
            return 0, True
        ambiguous = any(
            other.score >= best.score - 0.6
            and other.keep - other.skip != best.keep - best.skip
            for other in paths[1:]
        )
        if (
            best.score <= 0
            or ambiguous
            or (best.anchors < 2 and not best.timed)
            or (best.distinct < 2 and not best.timed)
        ):
            return len(paths) - 1, True
        return 0, False

    @staticmethod
    def separate(left: Words, right: Words) -> bool:
        """Determine whether two windows lack any shared audio."""
        return (
            not left
            or not right
            or (
                left[-1].end_ms is not None
                and right[0].start_ms is not None
                and left[-1].end_ms <= right[0].start_ms
            )
        )

    @staticmethod
    def eligible(paths: list[Candidate], uncertain: bool) -> bool:
        """Protect unsupported repetitions and bypass confident exact paths."""
        best = paths[0]
        return (
            len(paths) > 1
            and (uncertain or not best.exact)
            and (bool(best.timed) or best.anchors == 1 or best.distinct > 1)
        )

    @staticmethod
    def preserves(
        left: Words, right: Words, original: Candidate, proposed: Candidate
    ) -> bool:
        """Prevent a scorer from erasing a unique supported word at the seam."""
        start = max(0, len(left) - TAIL)

        def evidence(path: Candidate) -> set[str]:
            """Inspect only the local graph, independent of the session length."""
            return {
                normalize(w.text)
                for w in left[start : path.keep] + right[path.skip : TAIL]
            }

        return evidence(original) <= evidence(proposed)

    def merge(self, left: Words, right: Words) -> Alignment:
        """Use the learned path only for uncertain overlapping regions."""
        if self.separate(left, right):
            return Alignment(left + right)
        if (
            len(right) < min(TAIL, len(left))
            and right[0].start_ms is None
            and (
                len(right) > 1
                and all(
                    normalize(a.text) == normalize(b.text) and compatible(a, b)
                    for a, b in zip(left, right)
                )
            )
        ):
            return Alignment(left, True)
        paths = self.paths(left, right)
        index, uncertain = self.baseline(paths)
        learned = False
        if self.scorer and self.eligible(paths, uncertain):
            selected = self.scorer.select(paths)
            if (
                selected is not None
                and 0 <= selected < len(paths)
                and self.preserves(left, right, paths[index], paths[selected])
            ):
                index, uncertain, learned = selected, False, True
        return Alignment(paths[index].apply(left, right), uncertain, learned)
