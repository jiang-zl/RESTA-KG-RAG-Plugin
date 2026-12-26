"""Anchor ranks a fixed candidate set. Adapters constrain eligible neighbors."""

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass

from resta.schema import Pool, parts


@dataclass(frozen=True)
class Ranking:
    indices: tuple[int, ...]
    scores: tuple[float, ...]


@dataclass(frozen=True)
class Anchor:
    anchors: int = 10
    gamma: float = 0.5
    updates: int = 10

    def __post_init__(self):
        if self.anchors < 0 or self.updates < 0 or not math.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("Invalid Anchor configuration")

    def _weights(self, pool, rows):
        rel = pool.relation_scores
        if rel is None:
            rel = {}
            for i in sorted(range(len(rows)), key=lambda j: -pool.scores[j])[: self.anchors]:
                r = rows[i][1]
                rel[r] = max(rel.get(r, -2.0), pool.scores[i] + 1.0)
        if not rel:
            return {}
        lo, hi = min(rel.values()), max(rel.values())
        if hi - lo < 1e-12:
            return dict.fromkeys(rel, 1.0)
        return {r: ((v - lo) / (hi - lo + 1e-8)) ** self.gamma for r, v in rel.items()}

    def rerank(self, pool: Pool, topics=()) -> Ranking:
        """Return a permutation and its aligned scores without touching the input."""
        rows = [parts(s) for s in pool.triples]
        weights = self._weights(pool, rows)
        prob = pool.probabilities
        restricted = prob is not None or pool.paths is not None
        base = (
            pool.scores
            if prob is None
            else [math.log(p + 1e-8) - math.log(1 - p + 1e-8) for p in prob]
        )
        order = sorted(range(len(rows)), key=lambda j: -base[j])
        boosted = list(base)
        links = defaultdict(set)
        entity = defaultdict(list)
        if pool.paths is not None:
            for path in pool.paths:
                for a, b in itertools.pairwise(path):
                    if a != b:
                        links[a].add(b)
                        links[b].add(a)
        else:
            excluded = set(topics) if prob is not None else set()
            for i, (h, _, t) in enumerate(rows):
                for node in (h, t):
                    if node not in excluded:
                        entity[node].append(i)
        for pos, i in enumerate(order[: self.anchors]):
            hi = base[i]
            lo = base[order[min(pos + 1, len(order) - 1)]]
            if hi <= lo:
                continue
            h, r, t = rows[i]
            if pool.paths is not None:
                adjacent = links[i]
            else:
                adjacent = set(entity[h]) | set(entity[t])
                adjacent.discard(i)
            eligible = []
            for j in adjacent:
                rel = rows[j][1]
                if rel not in weights:
                    continue
                if restricted and (weights[rel] <= 0 or base[j] >= lo):
                    continue
                if prob is not None and (rel == r or hi - base[j] > math.log(10.0)):
                    continue
                eligible.append(j)
            if restricted:
                eligible.sort(key=lambda j: (-weights[rows[j][1]], -base[j], j))
                limit = min(1, self.updates)
                bound = math.nextafter(hi, -math.inf)
            else:
                eligible.sort(key=lambda j: (-weights[rows[j][1]], -base[j]))
                limit = self.updates
                bound = hi - 1e-9
            for j in eligible[:limit]:
                proposal = min(lo + weights[rows[j][1]] * (hi - lo), bound)
                boosted[j] = max(boosted[j], proposal)
        ids = tuple(sorted(order, key=lambda i: (-boosted[i], -base[i])))
        return Ranking(ids, tuple(boosted[i] for i in ids))
