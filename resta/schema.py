"""Stable input contract. A pool contains no reference answers or training labels."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

TokenCounter = Callable[[str], int]
MAX_K = 200
KINDS = ("1_LightRAG", "1_GraphRAG", "2_LightRAG", "2_GraphRAG", "edge", "path")
QUANTILES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.80, 0.87, 0.92, 0.95, 0.975, 0.99, 0.995)
SEEDS = (17, 53, 101)


def parts(line: str) -> list[str]:
    if not isinstance(line, str) or not line.startswith("<") or not line.endswith(">"):
        raise ValueError("Expected <head><relation><tail>")
    fields = line[1:-1].split("><")
    if len(fields) != 3 or not all(s.strip() for s in fields) or "\n" in line or "\r" in line:
        raise ValueError("A triple must have three nonempty fields on one line")
    return fields


def triple(head: str, relation: str, tail: str) -> str:
    line = f"<{head}><{relation}><{tail}>"
    if parts(line) != [head, relation, tail]:
        raise ValueError("Ambiguous triple")
    return line


@dataclass(frozen=True)
class Pool:
    """Triples in *host* order. Path indices refer to this order, not Anchor ranks."""

    triples: Sequence[str]
    scores: Sequence[float]
    relation_scores: Mapping[str, float] | None = None
    paths: Sequence[Sequence[int]] | None = None
    probabilities: Sequence[float] | None = None

    def __post_init__(self):
        lines = tuple(self.triples)
        scores = tuple(map(float, self.scores))
        n = len(lines)
        if n != len(scores) or not all(map(math.isfinite, scores)):
            raise ValueError("Provide one finite semantic score per triple")
        for line in lines:
            parts(line)
        if len(set(lines)) != n:
            raise ValueError("Use unique triples. Reuse their indices across paths.")
        object.__setattr__(self, "triples", lines)
        object.__setattr__(self, "scores", scores)
        if self.relation_scores is not None:
            rel = {k: float(v) for k, v in self.relation_scores.items()}
            if not all(map(math.isfinite, rel.values())):
                raise ValueError("Nonfinite relation score")
            object.__setattr__(self, "relation_scores", MappingProxyType(rel))
        if self.paths is not None:
            paths = tuple(tuple(p) for p in self.paths)
            if self.probabilities is not None or any(not path for path in paths):
                raise ValueError("Use nonempty paths without edge probabilities")
            indices = [i for p in paths for i in p]
            if any(type(i) is not int for i in indices) or set(indices) != set(range(n)):
                raise ValueError("Paths must cover the pool with valid zero-based indices")
            object.__setattr__(self, "paths", paths)
        if self.probabilities is not None:
            prob = tuple(map(float, self.probabilities))
            if (
                len(prob) != n
                or not all(0 <= v <= 1 for v in prob)
                or any(a < b for a, b in itertools.pairwise(prob))
            ):
                raise ValueError("Provide aligned, nonincreasing probabilities in [0, 1]")
            object.__setattr__(self, "probabilities", prob)

    @classmethod
    def from_paths(cls, paths: Iterable[Sequence[str]], scores: Mapping[str, float]) -> Pool:
        paths = [tuple(p) for p in paths]
        facts = tuple(dict.fromkeys(t for p in paths for t in p))
        index = {t: i for i, t in enumerate(facts)}
        return cls(facts, [scores[t] for t in facts], paths=[[index[t] for t in p] for p in paths])

    def expand(
        self,
        neighbors: Callable[[str], Iterable[tuple[str, str, str]]],
        score: Callable[[list[str]], Sequence[float]],
        *,
        anchors: int = 10,
        per_relation: int = 5,
    ) -> Pool:
        """Optional upstream expansion for MetaQA two-hop. Freeze once for every comparison."""
        if self.paths is not None or self.probabilities is not None or not self.relation_scores:
            raise ValueError("Expansion requires flat triples and explicit relation scores")
        if anchors < 0 or per_relation < 1:
            raise ValueError("Invalid expansion limits")
        seen = set(self.triples)
        added = []
        for i in sorted(range(len(self.triples)), key=lambda j: -self.scores[j])[:anchors]:
            used = Counter()
            for node in parts(self.triples[i])[::2]:
                for h, r, t in neighbors(node):
                    if r not in self.relation_scores or used[r] >= per_relation:
                        continue
                    fact = triple(h, r, t)
                    if fact not in seen:
                        added.append(fact)
                        seen.add(fact)
                        used[r] += 1
        if not added:
            return self
        return Pool([*self.triples, *added], [*self.scores, *score(added)], self.relation_scores)


@dataclass(frozen=True)
class Profile:
    """Configuration selected before inference. Generic mode has no host fallback."""

    domain: str = "generic"
    kind: str = "edge"
    quantile: float = 0.5
    temperature: float = 1.0

    def __post_init__(self):
        if self.domain not in ("generic", "metaqa", "cwq", "webqsp") or self.kind not in KINDS:
            raise ValueError("Unknown profile")
        if (self.kind in KINDS[:4]) != (self.domain == "metaqa"):
            raise ValueError("Incompatible profile and evidence kind")
        if (
            self.quantile not in QUANTILES
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("Invalid quantile or temperature")


def preset(dataset: str, host: str) -> Profile:
    """Frozen inference hyperparameters. They select a neural output, never a fixed K."""
    configs = {
        ("metaqa_1hop", "LightRAG"): ("metaqa", "1_LightRAG", 0.995, 1.5),
        ("metaqa_1hop", "GraphRAG"): ("metaqa", "1_GraphRAG", 0.995, 2.0),
        ("metaqa_2hop", "LightRAG"): ("metaqa", "2_LightRAG", 0.99, 1.5),
        ("metaqa_2hop", "GraphRAG"): ("metaqa", "2_GraphRAG", 0.995, 2.0),
        ("webqsp", "RoG"): ("webqsp", "path", 0.99, 0.5),
        ("webqsp", "SubgraphRAG"): ("webqsp", "edge", 0.975, 3.0),
        ("cwq", "RoG"): ("cwq", "path", 0.995, 0.5),
        ("cwq", "SubgraphRAG"): ("cwq", "edge", 0.975, 5.0),
    }
    if (dataset, host) not in configs:
        raise ValueError("Unknown dataset and host combination")
    return Profile(*configs[dataset, host])
